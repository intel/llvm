//===----------------------------------------------------------------------===//
/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file asan_interceptor.cpp
 *
 */

#include "asan_interceptor.hpp"
#include "asan_ddi.hpp"
#include "asan_quarantine.hpp"
#include "asan_report.hpp"
#include "asan_shadow.hpp"
#include "asan_validator.hpp"
#include "sanitizer_common/sanitizer_options.hpp"
#include "sanitizer_common/sanitizer_stacktrace.hpp"
#include "sanitizer_common/sanitizer_utils.hpp"
#include <numeric>

namespace ur_sanitizer_layer {
namespace asan {

AsanInterceptor::AsanInterceptor() {}

AsanInterceptor::~AsanInterceptor() {
  // We must release these objects before releasing adapters, since
  // they may use the adapter in their destructor
  for (const auto &[_, DeviceInfo] : m_DeviceMap) {
    DeviceInfo->Shadow = nullptr;
  }

  m_MemBufferMap.clear();
  m_KernelMap.clear();
  m_ContextMap.clear();
  m_ReleasedContexts.clear();
  // AllocationMap need to be cleared after ContextMap because memory leak
  // detection depends on it.
  m_AllocationMap.clear();

  for (auto &[_, ShadowMemory] : m_ShadowMap) {
    ShadowMemory->Destory();
  }
  m_ShadowMap.clear();

  for (auto Adapter : m_Adapters) {
    getContext()->urDdiTable.Adapter.pfnRelease(Adapter);
  }
}

/// The memory chunk allocated from the underlying allocator looks like this:
/// L L L L L L U U U U U U R R
///   L -- left redzone words (0 or more bytes)
///   U -- user memory.
///   R -- right redzone (0 or more bytes)
///
/// ref: "compiler-rt/lib/asan/asan_allocator.cpp" Allocator::Allocate
ur_result_t AsanInterceptor::allocateMemory(ur_context_handle_t Context,
                                            ur_device_handle_t Device,
                                            const AllocMemoryParams &Params,
                                            size_t Size, AllocType Type,
                                            void **ResultPtr) {

  auto ContextInfo = getContextInfo(Context);
  std::shared_ptr<DeviceInfo> DeviceInfo =
      Device ? getDeviceInfo(Device) : nullptr;

  size_t Alignment = Params.USMDesc ? Params.USMDesc->align : Params.Alignment;
  // Alignment must be zero or a power-of-two
  if (0 != (Alignment & (Alignment - 1))) {
    return UR_RESULT_ERROR_INVALID_ARGUMENT;
  }

  const uint32_t MinAlignment = ASAN_SHADOW_GRANULARITY;
  if (Alignment == 0) {
    Alignment = DeviceInfo ? DeviceInfo->Alignment : MinAlignment;
  }
  if (Alignment < MinAlignment) {
    Alignment = MinAlignment;
  }

  uptr RZLog = ComputeRZLog(Size, getContext()->Options.MinRZSize);
  uptr RZSize = RZLog2Size(RZLog);
  uptr RoundedSize = RoundUpTo(Size, Alignment);
  uptr NeededSize = RoundedSize + RZSize * 2;
  if (Alignment > MinAlignment) {
    NeededSize += Alignment;
  }

  void *Allocated = nullptr;

  if (Type != AllocType::EXPORTABLE_MEM) {
    UR_CALL(SafeAllocate(Context, Device, NeededSize, Params.USMDesc,
                         Params.Pool ? Params.Pool : ContextInfo->getUSMPool(),
                         Type, &Allocated));
  } else {
    // Check if the device is not NULL as AllocExportableMemoryExp requires it
    if (!Device) {
      return UR_RESULT_ERROR_INVALID_ARGUMENT;
    }

    UR_CALL(
        getContext()->urDdiTable.MemoryExportExp.pfnAllocExportableMemoryExp(
            Context, Device, Alignment, NeededSize, Params.HandleTypeToExport,
            &Allocated));
  }

  // Update statistics
  ContextInfo->Stats.UpdateUSMMalloced(NeededSize, NeededSize - Size);

  uptr AllocBegin = reinterpret_cast<uptr>(Allocated);
  [[maybe_unused]] uptr AllocEnd = AllocBegin + NeededSize;
  uptr UserBegin = AllocBegin + RZSize;
  if (!IsAligned(UserBegin, Alignment)) {
    UserBegin = RoundUpTo(UserBegin, Alignment);
  }
  uptr UserEnd = UserBegin + Size;
  assert(UserEnd <= AllocEnd);

  *ResultPtr = reinterpret_cast<void *>(UserBegin);

  auto AI = std::make_shared<AllocInfo>(AllocInfo{AllocBegin,
                                                  UserBegin,
                                                  UserEnd,
                                                  NeededSize,
                                                  Type,
                                                  false,
                                                  Context,
                                                  Device,
                                                  GetCurrentBacktrace(),
                                                  {}});

  AI->print();

  // For updating shadow memory
  if (DeviceInfo) { // Device/Shared USM
    DeviceInfo->insertAllocInfo(AI);
  } else { // Host USM
    for (const auto &CtxDevice : ContextInfo->DeviceList)
      getDeviceInfo(CtxDevice)->insertAllocInfo(AI);
  }

  // For memory release
  {
    std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
    m_AllocationMap.emplace(AI->AllocBegin, std::move(AI));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::releaseMemory(ur_context_handle_t Context,
                                           void *Ptr) {
  auto ContextInfo = getContextInfo(Context);

  auto Addr = reinterpret_cast<uptr>(Ptr);
  auto AllocInfoItOp = findAllocInfoByAddress(Addr);

  if (!AllocInfoItOp) {
    // "Addr" might be a host pointer
    ReportBadFree(Addr, GetCurrentBacktrace(), nullptr);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  auto AllocInfoIt = *AllocInfoItOp;
  // NOTE: AllocInfoIt will be erased later, so "AllocInfo" must be a new
  // reference here
  auto AllocInfo = AllocInfoIt->second;

  // Registered memory must be released by unregisterMemory
  if (AllocInfo->isRegistered()) {
    ReportBadFree(Addr, GetCurrentBacktrace(), AllocInfo);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  // Check it before the context: memory of a released context is released
  // together with the context, and may be freed again in another context.
  if (AllocInfo->IsReleased && Addr == AllocInfo->UserBegin) {
    ReportDoubleFree(Addr, GetCurrentBacktrace(), AllocInfo);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  if (AllocInfo->Context != Context) {
    if (AllocInfo->UserBegin == Addr) {
      ReportBadContext(Addr, GetCurrentBacktrace(), AllocInfo);
    } else {
      // "Addr" might be a host pointer
      ReportBadFree(Addr, GetCurrentBacktrace(), nullptr);
    }
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  if (Addr != AllocInfo->UserBegin) {
    ReportBadFree(Addr, GetCurrentBacktrace(), AllocInfo);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  AllocInfo->IsReleased = true;
  AllocInfo->ReleaseStack = GetCurrentBacktrace();

  if (AllocInfo->Type == AllocType::HOST_USM) {
    for (const auto &Device : ContextInfo->DeviceList)
      getDeviceInfo(Device)->insertAllocInfo(AllocInfo);
  } else {
    getDeviceInfo(AllocInfo->Device)->insertAllocInfo(AllocInfo);
  }

  // If quarantine is disabled, USM is freed immediately
  if (!ContextInfo->m_Quarantine) {
    UR_LOG_L(getContext()->logger, DEBUG, "Free: {}",
             (void *)AllocInfo->AllocBegin);

    ContextInfo->Stats.UpdateUSMRealFreed(AllocInfo->AllocSize,
                                          AllocInfo->getRedzoneSize());

    std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
    m_AllocationMap.erase(AllocInfoIt);

    if (AllocInfo->Type != AllocType::EXPORTABLE_MEM) {
      return getContext()->urDdiTable.USM.pfnFree(
          Context, (void *)(AllocInfo->AllocBegin));
    } else {
      return getContext()
          ->urDdiTable.MemoryExportExp.pfnFreeExportableMemoryExp(
              Context, AllocInfo->Device, (void *)(AllocInfo->AllocBegin));
    }
  }

  // If quarantine is enabled, cache it
  auto ReleaseList =
      ContextInfo->m_Quarantine->put(AllocInfo->Device, AllocInfoIt);
  if (ReleaseList.size()) {
    std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
    for (auto &It : ReleaseList) {
      auto ToFreeAllocInfo = It->second;
      UR_LOG_L(getContext()->logger, INFO, "Quarantine Free: {}",
               (void *)ToFreeAllocInfo->AllocBegin);

      ContextInfo->Stats.UpdateUSMRealFreed(ToFreeAllocInfo->AllocSize,
                                            ToFreeAllocInfo->getRedzoneSize());

      if (ToFreeAllocInfo->Type != AllocType::EXPORTABLE_MEM) {
        UR_CALL(getContext()->urDdiTable.USM.pfnFree(
            Context, (void *)(ToFreeAllocInfo->AllocBegin)));
      } else {
        UR_CALL(
            getContext()->urDdiTable.MemoryExportExp.pfnFreeExportableMemoryExp(
                Context, ToFreeAllocInfo->Device,
                (void *)(ToFreeAllocInfo->AllocBegin)));
      }

      // Erase it at last to avoid use-after-free.
      m_AllocationMap.erase(It);
    }
  }
  ContextInfo->Stats.UpdateUSMFreed(AllocInfo->AllocSize);

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::registerMemory(ur_context_handle_t Context,
                                            ur_device_handle_t Device,
                                            uptr Addr, size_t Size,
                                            AllocType Type) {
  // The memory isn't allocated by us, so it has no redzones.
  auto AI = std::make_shared<AllocInfo>(AllocInfo{Addr,
                                                  Addr,
                                                  Addr + Size,
                                                  Size,
                                                  Type,
                                                  false,
                                                  Context,
                                                  Device,
                                                  GetCurrentBacktrace(),
                                                  {}});

  // For updating shadow memory
  if (Device) {
    getDeviceInfo(Device)->insertAllocInfo(AI);
  } else {
    for (const auto &CtxDevice : getContextInfo(Context)->DeviceList)
      getDeviceInfo(CtxDevice)->insertAllocInfo(AI);
  }

  // For memory release
  {
    std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
    m_AllocationMap.emplace(AI->AllocBegin, std::move(AI));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::unregisterMemory(ur_context_handle_t Context,
                                              void *Ptr, AllocType Type) {
  auto ContextInfo = getContextInfo(Context);

  auto Addr = reinterpret_cast<uptr>(Ptr);
  auto AllocInfoItOp = findAllocInfoByAddress(Addr);

  if (!AllocInfoItOp) {
    // "Addr" might be a host pointer
    ReportBadFree(Addr, GetCurrentBacktrace(), nullptr);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  auto AllocInfoIt = *AllocInfoItOp;
  // NOTE: AllocInfoIt will be erased later, so "AllocInfo" must be a new
  // reference here
  auto AllocInfo = AllocInfoIt->second;

  // Like releaseMemory, an invalid pointer isn't forwarded to the driver, since
  // releasing it could free memory we still track.
  if (AllocInfo->Type != Type || Addr != AllocInfo->UserBegin) {
    ReportBadFree(Addr, GetCurrentBacktrace(), AllocInfo);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  if (AllocInfo->Context != Context) {
    ReportBadContext(Addr, GetCurrentBacktrace(), AllocInfo);
    if (getContext()->Options.HaltOnError) {
      exitWithErrors();
    }
    return UR_RESULT_SUCCESS;
  }

  if (Type == AllocType::IPC_MEM) {
    UR_CALL(getContext()->urDdiTable.IPCExp.pfnCloseMemHandleExp(Context, Ptr));
  } else {
    UR_CALL(getContext()->urDdiTable.USMExp.pfnHostAllocUnregisterExp(Context,
                                                                      Ptr));
  }

  AllocInfo->IsReleased = true;
  AllocInfo->ReleaseStack = GetCurrentBacktrace();

  // For updating shadow memory
  if (AllocInfo->Device) {
    getDeviceInfo(AllocInfo->Device)->insertAllocInfo(AllocInfo);
  } else {
    for (const auto &Device : ContextInfo->DeviceList)
      getDeviceInfo(Device)->insertAllocInfo(AllocInfo);
  }

  std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
  m_AllocationMap.erase(AllocInfoIt);

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::preLaunchKernel(ur_kernel_handle_t Kernel,
                                             ur_queue_handle_t Queue,
                                             LaunchInfo &LaunchInfo) {
  auto Context = GetContext(Queue);
  auto Device = GetDevice(Queue);
  auto ContextInfo = getContextInfo(Context);
  auto DeviceInfo = getDeviceInfo(Device);

  ur_queue_handle_t InternalQueue = ContextInfo->getInternalQueue(Device);

  UR_CALL(updateShadowMemory(DeviceInfo, InternalQueue));

  UR_CALL(prepareLaunch(ContextInfo, DeviceInfo, InternalQueue, Kernel,
                        LaunchInfo));

  UR_CALL(getContext()->urDdiTable.Queue.pfnFinish(InternalQueue));

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::postLaunchKernel(ur_kernel_handle_t Kernel,
                                              ur_queue_handle_t Queue,
                                              LaunchInfo &LaunchInfo) {
  if (hasZeroGlobalWorkSize(LaunchInfo.WorkDim, LaunchInfo.GlobalWorkSize)) {
    return UR_RESULT_SUCCESS;
  }

  // FIXME: We must use block operation here, until we support
  // urEventSetCallback
  auto Result = getContext()->urDdiTable.Queue.pfnFinish(Queue);

  UR_CALL(LaunchInfo.Data.syncFromDevice(Queue));

  if (Result == UR_RESULT_SUCCESS) {
    for (const auto &Report : LaunchInfo.Data.Host.Report) {
      if (!Report.Flag) {
        continue;
      }
      switch (Report.ErrorTy) {
      case ErrorType::USE_AFTER_FREE:
        ReportUseAfterFree(Report, Kernel);
        break;
      case ErrorType::OUT_OF_BOUNDS:
      case ErrorType::MISALIGNED:
      case ErrorType::NULL_POINTER:
        ReportGenericError(Report, Kernel);
        break;
      default:
        ReportFatalError(Report);
      }
      if (!Report.IsRecover) {
        exitWithErrors();
      }
    }
  }

  return Result;
}

std::shared_ptr<ShadowMemory>
AsanInterceptor::getOrCreateShadowMemory(ur_device_handle_t Device,
                                         DeviceType Type) {
  std::scoped_lock<ur_shared_mutex> Guard(m_ShadowMapMutex);
  if (m_ShadowMap.find(Type) == m_ShadowMap.end()) {
    m_ShadowMap[Type] = CreateShadowMemory(Device, Type);
    m_ShadowMap[Type]->Setup();
    UR_LOG_L(getContext()->logger, INFO, "ShadowMemory(Global, {} ~ {})",
             (void *)m_ShadowMap[Type]->ShadowBegin,
             (void *)m_ShadowMap[Type]->ShadowEnd);
  }
  return m_ShadowMap[Type];
}

/// Each 8 bytes of application memory are mapped into one byte of shadow memory
/// The meaning of that byte:
///  - Negative: All bytes are not accessible (poisoned)
///  - 0: All bytes are accessible
///  - 1 <= k <= 7: Only the first k bytes is accessible
///
/// ref:
/// https://github.com/google/sanitizers/wiki/AddressSanitizerAlgorithm#mapping
ur_result_t
AsanInterceptor::enqueueAllocInfo(std::shared_ptr<DeviceInfo> &DeviceInfo,
                                  ur_queue_handle_t Queue,
                                  std::shared_ptr<AllocInfo> &AI) {
  if (AI->IsReleased) {
    const int8_t *ShadowByte;
    switch (AI->Type) {
    case AllocType::HOST_USM:
    case AllocType::REGISTERED_HOST_MEM:
      ShadowByte = &kUsmHostDeallocatedMagic;
      break;
    case AllocType::DEVICE_USM:
    case AllocType::IPC_MEM:
      ShadowByte = &kUsmDeviceDeallocatedMagic;
      break;
    case AllocType::SHARED_USM:
      ShadowByte = &kUsmSharedDeallocatedMagic;
      break;
    case AllocType::MEM_BUFFER:
      ShadowByte = &kMemBufferDeallocatedMagic;
      break;
    case AllocType::EXPORTABLE_MEM:
      ShadowByte = &kExportableMemDeallocatedMagic;
      break;
    default:
      ShadowByte = &kUnknownMagic;
      assert(false && "Unknow AllocInfo Type");
    }
    UR_CALL(DeviceInfo->Shadow->EnqueuePoisonShadow(Queue, AI->AllocBegin,
                                                    AI->AllocSize, ShadowByte));
    return UR_RESULT_SUCCESS;
  }

  // Init zero
  UR_CALL(DeviceInfo->Shadow->EnqueuePoisonShadow(Queue, AI->AllocBegin,
                                                  AI->AllocSize, &kZeroMagic));

  // If no redzones to poison, so we're done.
  if (AI->UserEnd == (AI->AllocBegin + AI->AllocSize))
    return UR_RESULT_SUCCESS;

  uptr TailBegin = RoundUpTo(AI->UserEnd, ASAN_SHADOW_GRANULARITY);
  uptr TailEnd = AI->AllocBegin + AI->AllocSize;

  // User tail
  if (TailBegin != AI->UserEnd) {
    static const std::array<int8_t, 16> TailMagic = [] {
      std::array<int8_t, 16> a{};
      std::iota(a.begin(), a.end(), 0);
      return a;
    }();
    auto Value =
        AI->UserEnd - RoundDownTo(AI->UserEnd, ASAN_SHADOW_GRANULARITY);
    UR_CALL(DeviceInfo->Shadow->EnqueuePoisonShadow(Queue, AI->UserEnd, 1,
                                                    &TailMagic[Value]));
  }

  const int8_t *ShadowByte;
  switch (AI->Type) {
  case AllocType::HOST_USM:
    ShadowByte = &kUsmHostRedzoneMagic;
    break;
  case AllocType::DEVICE_USM:
    ShadowByte = &kUsmDeviceRedzoneMagic;
    break;
  case AllocType::SHARED_USM:
    ShadowByte = &kUsmSharedRedzoneMagic;
    break;
  case AllocType::MEM_BUFFER:
    ShadowByte = &kMemBufferRedzoneMagic;
    break;
  case AllocType::DEVICE_GLOBAL:
    ShadowByte = &kDeviceGlobalRedzoneMagic;
    break;
  case AllocType::EXPORTABLE_MEM:
    ShadowByte = &kExportableMemRedzoneMagic;
    break;
  default:
    ShadowByte = &kUnknownMagic;
    assert(false && "Unknow AllocInfo Type");
  }

  // Left red zone
  UR_CALL(DeviceInfo->Shadow->EnqueuePoisonShadow(
      Queue, AI->AllocBegin, AI->UserBegin - AI->AllocBegin, ShadowByte));

  // Right red zone
  UR_CALL(DeviceInfo->Shadow->EnqueuePoisonShadow(
      Queue, TailBegin, TailEnd - TailBegin, ShadowByte));

  return UR_RESULT_SUCCESS;
}

ur_result_t
AsanInterceptor::updateShadowMemory(std::shared_ptr<DeviceInfo> &DeviceInfo,
                                    ur_queue_handle_t Queue) {
  std::scoped_lock<ur_shared_mutex> Guard(DeviceInfo->AllocInfos.Mutex);

  for (auto &AI : DeviceInfo->AllocInfos.List) {
    UR_CALL(enqueueAllocInfo(DeviceInfo, Queue, AI));
  }
  DeviceInfo->AllocInfos.List.clear();

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::registerProgram(ur_program_handle_t Program) {
  ur_result_t Result = UR_RESULT_SUCCESS;

  UR_LOG_L(getContext()->logger, INFO, "registerSpirKernels");
  Result = registerSpirKernels(Program);
  if (Result != UR_RESULT_SUCCESS) {
    return Result;
  }

  UR_LOG_L(getContext()->logger, INFO, "registerDeviceGlobals");
  Result = registerDeviceGlobals(Program);
  if (Result != UR_RESULT_SUCCESS) {
    return Result;
  }

  return Result;
}

ur_result_t AsanInterceptor::unregisterProgram(ur_program_handle_t Program) {
  auto ProgramInfo = getProgramInfo(Program);
  assert(ProgramInfo != nullptr && "unregistered program!");

  std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
  for (auto AI : ProgramInfo->AllocInfoForGlobals) {
    m_AllocationMap.erase(AI->AllocBegin);
  }
  ProgramInfo->AllocInfoForGlobals.clear();

  ProgramInfo->KernelMetadataMap.clear();

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::registerSpirKernels(ur_program_handle_t Program) {
  auto Context = GetContext(Program);
  auto CI = getContextInfo(Context);
  std::vector<ur_device_handle_t> Devices = GetDevices(Program);

  // Query all kernel names from the program and check whether any of them
  // starts with "__sanitizerModule". If none does, the program was not
  // instrumented by ASan and we can skip the rest of this function.
  // The kernel name is "__sanitizerModule_<uniqueId>" and the corresponding
  // metadata global is "__AsanKernelMetadata_<uniqueId>"; we extract the
  // unique-id suffix here so we can look up the right global below.
  std::vector<std::string> AsanKernelMetadataNames;
  UR_CALL(GetProgramMetadataNames(Program, kSPIR_AsanSpirKernelMetadataPrefix,
                                  AsanKernelMetadataNames));
  if (AsanKernelMetadataNames.empty()) {
    UR_LOG_L(getContext()->logger, INFO, "Program is not sanitized");
    return UR_RESULT_SUCCESS;
  }

  auto PI = getProgramInfo(Program);
  assert(PI != nullptr && "unregistered program!");
  for (auto Device : Devices)
    for (const auto &AsanKernelMetadataName : AsanKernelMetadataNames) {
      size_t MetadataSize;
      void *MetadataPtr;
      ur_result_t Result =
          getContext()->urDdiTable.Program.pfnGetGlobalVariablePointer(
              Device, Program, AsanKernelMetadataName.c_str(), &MetadataSize,
              &MetadataPtr);
      if (Result != UR_RESULT_SUCCESS) {
        continue;
      }

      const uint64_t NumOfSpirKernel = MetadataSize / sizeof(SpirKernelInfo);
      assert((MetadataSize % sizeof(SpirKernelInfo) == 0) &&
             "SpirKernelMetadata size is not correct");

      ur_queue_handle_t InternalQueue = CI->getInternalQueue(Device);

      std::vector<SpirKernelInfo> SKInfo(NumOfSpirKernel);
      Result = getContext()->urDdiTable.Enqueue.pfnUSMMemcpy(
          InternalQueue, true, &SKInfo[0], MetadataPtr,
          sizeof(SpirKernelInfo) * NumOfSpirKernel, 0, nullptr, nullptr);
      if (Result != UR_RESULT_SUCCESS) {
        UR_LOG_L(getContext()->logger, ERR, "Can't read the value of <{}>: {}",
                 AsanKernelMetadataName, Result);
        return Result;
      }

      for (const auto &SKI : SKInfo) {
        if (SKI.Size == 0) {
          continue;
        }
        std::vector<char> KernelNameV(SKI.Size);
        Result = getContext()->urDdiTable.Enqueue.pfnUSMMemcpy(
            InternalQueue, true, KernelNameV.data(), (void *)SKI.KernelName,
            sizeof(char) * SKI.Size, 0, nullptr, nullptr);
        if (Result != UR_RESULT_SUCCESS) {
          UR_LOG_L(getContext()->logger, ERR, "Can't read kernel name: {}",
                   Result);
          return Result;
        }

        std::string KernelName =
            std::string(KernelNameV.begin(), KernelNameV.end());
        bool CheckShadowBounds =
            SKI.Flags & SanitizedKernelFlags::ASAN_CHECK_SHADOW_BOUNDS;

        UR_LOG_L(
            getContext()->logger, INFO,
            "SpirKernel(name='{}', isInstrumented={}, checkShadowBounds={})",
            KernelName, true, CheckShadowBounds);

        PI->KernelMetadataMap[KernelName] =
            ProgramInfo::KernelMetadata{CheckShadowBounds};
      }
    }

  UR_LOG_L(getContext()->logger, INFO, "Number of sanitized kernel: {}",
           PI->KernelMetadataMap.size());
  return UR_RESULT_SUCCESS;
}

ur_result_t
AsanInterceptor::registerDeviceGlobals(ur_program_handle_t Program) {
  std::vector<ur_device_handle_t> Devices = GetDevices(Program);
  assert(Devices.size() != 0 && "No devices in registerDeviceGlobals");
  auto Context = GetContext(Program);
  auto ContextInfo = getContextInfo(Context);
  auto ProgramInfo = getProgramInfo(Program);
  assert(ProgramInfo != nullptr && "unregistered program!");

  std::vector<std::string> AsanDeviceGlobalMetadataNames;
  UR_CALL(GetProgramMetadataNames(Program, kSPIR_AsanDeviceGlobalMetadataPrefix,
                                  AsanDeviceGlobalMetadataNames));
  if (AsanDeviceGlobalMetadataNames.empty())
    return UR_RESULT_SUCCESS;

  for (auto Device : Devices) {
    ur_queue_handle_t InternalQueue = ContextInfo->getInternalQueue(Device);
    for (const auto &AsanDeviceGlobalMetadataName :
         AsanDeviceGlobalMetadataNames) {

      size_t MetadataSize;
      void *MetadataPtr;
      auto Result =
          getContext()->urDdiTable.Program.pfnGetGlobalVariablePointer(
              Device, Program, AsanDeviceGlobalMetadataName.c_str(),
              &MetadataSize, &MetadataPtr);
      if (Result != UR_RESULT_SUCCESS)
        continue;

      const uint64_t NumOfDeviceGlobal =
          MetadataSize / sizeof(DeviceGlobalInfo);
      assert((MetadataSize % sizeof(DeviceGlobalInfo) == 0) &&
             "DeviceGlobal metadata size is not correct");
      std::vector<DeviceGlobalInfo> GVInfos(NumOfDeviceGlobal);
      Result = getContext()->urDdiTable.Enqueue.pfnUSMMemcpy(
          InternalQueue, true, &GVInfos[0], MetadataPtr,
          sizeof(DeviceGlobalInfo) * NumOfDeviceGlobal, 0, nullptr, nullptr);
      if (Result != UR_RESULT_SUCCESS) {
        UR_LOG_L(getContext()->logger, ERR, "Device Global[{}] Read Failed: {}",
                 AsanDeviceGlobalMetadataName, Result);
        return Result;
      }

      for (size_t i = 0; i < NumOfDeviceGlobal; i++) {
        auto AI = std::make_shared<AllocInfo>(
            AllocInfo{GVInfos[i].Addr,
                      GVInfos[i].Addr,
                      GVInfos[i].Addr + GVInfos[i].Size,
                      GVInfos[i].SizeWithRedZone,
                      AllocType::DEVICE_GLOBAL,
                      false,
                      Context,
                      Device,
                      GetCurrentBacktrace(),
                      {}});

        getDeviceInfo(Device)->insertAllocInfo(AI);
        ProgramInfo->AllocInfoForGlobals.emplace(AI);

        std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
        m_AllocationMap.emplace(AI->AllocBegin, std::move(AI));
      }
    }
  }

  if (ProgramInfo->AllocInfoForGlobals.empty()) {
    UR_LOG_L(getContext()->logger, INFO, "No device global");
  } else {
    UR_LOG_L(getContext()->logger, INFO, "Number of device globals: {}",
             ProgramInfo->AllocInfoForGlobals.size());
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::insertContext(ur_context_handle_t Context,
                                           std::shared_ptr<ContextInfo> &CI) {
  std::scoped_lock<ur_shared_mutex> Guard(m_ContextMapMutex);

  if (m_ContextMap.find(Context) != m_ContextMap.end()) {
    CI = m_ContextMap.at(Context);
    return UR_RESULT_SUCCESS;
  }

  CI = std::make_shared<ContextInfo>(Context);

  // Don't move CI, since it's a return value as well
  m_ContextMap.emplace(Context, CI);

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::eraseContext(ur_context_handle_t Context) {
  auto CI = getContextInfo(Context);

  // Destroying the context destroys its USM pool, which frees all of its
  // memory. Release the memory that is still allocated as if the program
  // freed it, so that stale pointers to it are reported as use-after-free.
  CI->reportMemoryLeaks();
  std::vector<uptr> LiveAllocs;
  for (const auto &It : findAllocInfoByContext(Context)) {
    const auto &[_, AI] = *It;
    if (!AI->IsReleased && AI->isAllocatedInContext()) {
      LiveAllocs.push_back(AI->UserBegin);
    }
  }
  for (uptr Ptr : LiveAllocs) {
    UR_CALL(releaseMemory(Context, reinterpret_cast<void *>(Ptr)));
  }

  {
    std::scoped_lock<ur_shared_mutex> Guard(m_ContextMapMutex);
    m_ContextMap.erase(Context);
  }
  // TODO: Remove devices in each context

  // Keep the context while its quarantine holds memory, so that the memory
  // isn't given to new allocations. A context whose native context the program
  // owns can't be kept: the program may destroy the native context now.
  // Destroy the oldest released contexts (outside of the lock) when they hold
  // more than the quarantine size.
  if (CI->ProgramOwnsNativeHandle || !CI->m_Quarantine ||
      CI->m_Quarantine->size() == 0) {
    return UR_RESULT_SUCCESS;
  }

  std::vector<std::shared_ptr<ContextInfo>> Evicted;
  {
    std::scoped_lock<ur_mutex> Guard(m_ReleasedContextsMutex);
    m_ReleasedContexts.push_back(std::move(CI));
    uptr Size = 0;
    for (const auto &Released : m_ReleasedContexts) {
      Size += Released->m_Quarantine->size();
    }
    const uptr MaxSize =
        getContext()->Options.MaxQuarantineSizeMB * 1024 * 1024;
    while (Size > MaxSize) {
      Size -= m_ReleasedContexts.front()->m_Quarantine->size();
      Evicted.push_back(std::move(m_ReleasedContexts.front()));
      m_ReleasedContexts.pop_front();
    }
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::insertDevice(ur_device_handle_t Device,
                                          std::shared_ptr<DeviceInfo> &DI) {
  std::scoped_lock<ur_shared_mutex> Guard(m_DeviceMapMutex);

  if (m_DeviceMap.find(Device) != m_DeviceMap.end()) {
    DI = m_DeviceMap.at(Device);
    return UR_RESULT_SUCCESS;
  }

  DI = std::make_shared<DeviceInfo>(Device);

  DI->IsSupportSharedSystemUSM =
      GetDeviceUSMCapability(Device, UR_DEVICE_INFO_USM_SYSTEM_SHARED_SUPPORT);

  // Query alignment
  UR_CALL(getContext()->urDdiTable.Device.pfnGetInfo(
      Device, UR_DEVICE_INFO_MEM_BASE_ADDR_ALIGN, sizeof(DI->Alignment),
      &DI->Alignment, nullptr));

  // Don't move DI, since it's a return value as well
  m_DeviceMap.emplace(Device, DI);

  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::eraseDevice(ur_device_handle_t Device) {
  std::scoped_lock<ur_shared_mutex> Guard(m_DeviceMapMutex);
  assert(m_DeviceMap.find(Device) != m_DeviceMap.end());
  m_DeviceMap.erase(Device);
  // TODO: Remove devices in each context
  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::insertProgram(ur_program_handle_t Program) {
  std::scoped_lock<ur_shared_mutex> Guard(m_ProgramMapMutex);
  if (m_ProgramMap.find(Program) != m_ProgramMap.end()) {
    return UR_RESULT_SUCCESS;
  }
  m_ProgramMap.emplace(Program, std::make_shared<ProgramInfo>(Program));
  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::eraseProgram(ur_program_handle_t Program) {
  std::scoped_lock<ur_shared_mutex> Guard(m_ProgramMapMutex);
  assert(m_ProgramMap.find(Program) != m_ProgramMap.end());
  m_ProgramMap.erase(Program);
  return UR_RESULT_SUCCESS;
}

KernelInfo &AsanInterceptor::getOrCreateKernelInfo(ur_kernel_handle_t Kernel) {
  {
    std::shared_lock<ur_shared_mutex> Guard(m_KernelMapMutex);
    if (m_KernelMap.find(Kernel) != m_KernelMap.end()) {
      return *m_KernelMap[Kernel].get();
    }
  }

  // Create new KernelInfo
  auto Program = GetProgram(Kernel);
  auto PI = getProgramInfo(Program);
  assert(PI != nullptr && "unregistered program!");

  auto KI = std::make_unique<KernelInfo>(Kernel);
  KI->IsInstrumented = PI->isKernelInstrumented(Kernel);
  if (KI->IsInstrumented) {
    auto &KM = PI->getKernelMetadata(Kernel);
    KI->IsCheckShadowBounds = KM.CheckShadowBounds;
  }

  std::scoped_lock<ur_shared_mutex> Guard(m_KernelMapMutex);
  m_KernelMap.emplace(Kernel, std::move(KI));
  return *m_KernelMap[Kernel].get();
}

ur_result_t AsanInterceptor::eraseKernelInfo(ur_kernel_handle_t Kernel) {
  std::scoped_lock<ur_shared_mutex> Guard(m_KernelMapMutex);
  assert(m_KernelMap.find(Kernel) != m_KernelMap.end());
  m_KernelMap.erase(Kernel);
  return UR_RESULT_SUCCESS;
}

ur_result_t
AsanInterceptor::insertMemBuffer(std::shared_ptr<MemBuffer> MemBuffer) {
  std::scoped_lock<ur_shared_mutex> Guard(m_MemBufferMapMutex);
  assert(m_MemBufferMap.find(ur_cast<ur_mem_handle_t>(MemBuffer.get())) ==
         m_MemBufferMap.end());
  m_MemBufferMap.emplace(reinterpret_cast<ur_mem_handle_t>(MemBuffer.get()),
                         MemBuffer);
  return UR_RESULT_SUCCESS;
}

ur_result_t AsanInterceptor::eraseMemBuffer(ur_mem_handle_t MemHandle) {
  std::scoped_lock<ur_shared_mutex> Guard(m_MemBufferMapMutex);
  assert(m_MemBufferMap.find(MemHandle) != m_MemBufferMap.end());
  m_MemBufferMap.erase(MemHandle);
  return UR_RESULT_SUCCESS;
}

std::shared_ptr<MemBuffer>
AsanInterceptor::getMemBuffer(ur_mem_handle_t MemHandle) {
  std::shared_lock<ur_shared_mutex> Guard(m_MemBufferMapMutex);
  if (m_MemBufferMap.find(MemHandle) != m_MemBufferMap.end()) {
    return m_MemBufferMap[MemHandle];
  }
  return nullptr;
}

ur_result_t AsanInterceptor::prepareLaunch(
    std::shared_ptr<ContextInfo> &ContextInfo,
    std::shared_ptr<DeviceInfo> &DeviceInfo, ur_queue_handle_t Queue,
    ur_kernel_handle_t Kernel, LaunchInfo &LaunchInfo) {
  auto &KernelInfo = getOrCreateKernelInfo(Kernel);
  std::shared_lock<ur_shared_mutex> Guard(KernelInfo.Mutex);

  auto ArgNums = GetKernelNumArgs(Kernel);
  auto LocalMemoryUsage = GetKernelLocalMemorySize(Kernel, DeviceInfo->Handle);
  auto PrivateMemoryUsage =
      GetKernelPrivateMemorySize(Kernel, DeviceInfo->Handle);

  UR_LOG_L(getContext()->logger, INFO,
           "KernelInfo {} (Name={}, ArgNums={}, IsInstrumented={}, "
           "LocalMemory={}, PrivateMemory={})",
           (void *)Kernel, GetKernelName(Kernel), ArgNums,
           KernelInfo.IsInstrumented, LocalMemoryUsage, PrivateMemoryUsage);

  // Validate pointer arguments
  if (getContext()->Options.DetectKernelArguments) {
    for (const auto &[ArgIndex, PtrPair] : KernelInfo.PointerArgs) {
      auto Ptr = PtrPair.first;
      if (Ptr == nullptr) {
        continue;
      }
      if (auto ValidateResult = ValidateUSMPointer(
              Kernel, ContextInfo->Handle, DeviceInfo->Handle, (uptr)Ptr)) {
        ReportInvalidKernelArgument(Kernel, ArgIndex, (uptr)Ptr, ValidateResult,
                                    PtrPair.second);
        if (ValidateResult.Type != ValidateUSMResult::MAYBE_HOST_POINTER) {
          exitWithErrors();
        }
      }
    }
  }

  if (!KernelInfo.IsInstrumented) {
    return UR_RESULT_SUCCESS;
  }

  // We must prepare all kernel args before call
  // urKernelGetSuggestedLocalWorkSize, otherwise the call will fail on
  // CPU device.
  {
    assert(ArgNums >= 1 &&
           "Sanitized Kernel should have at least one argument");

    KernelInfo.ArgProps.push_back(ur_exp_kernel_arg_properties_t{
        UR_STRUCTURE_TYPE_EXP_KERNEL_ARG_PROPERTIES,
        nullptr,
        UR_EXP_KERNEL_ARG_TYPE_POINTER,
        ArgNums - 1,
        sizeof(void *),
        {LaunchInfo.Data.getDevicePtr()}});
  }

  if (hasZeroGlobalWorkSize(LaunchInfo.WorkDim, LaunchInfo.GlobalWorkSize)) {
    LaunchInfo.LocalWorkSize.assign(LaunchInfo.WorkDim, 1);
    return UR_RESULT_SUCCESS;
  }

  if (LaunchInfo.LocalWorkSize.empty()) {
    LaunchInfo.LocalWorkSize.resize(LaunchInfo.WorkDim);
    auto URes =
        getContext()->urDdiTable.Kernel.pfnGetSuggestedLocalWorkSizeWithArgs(
            Kernel, Queue, LaunchInfo.WorkDim,
            LaunchInfo.GlobalWorkOffset.data(), LaunchInfo.GlobalWorkSize,
            ArgNums, KernelInfo.ArgProps.data(),
            LaunchInfo.LocalWorkSize.data());
    if (URes != UR_RESULT_SUCCESS) {
      if (URes != UR_RESULT_ERROR_UNSUPPORTED_FEATURE) {
        return URes;
      }
      // If urKernelGetSuggestedLocalWorkSize is not supported by driver, we
      // fallback to inefficient implementation
      for (size_t Dim = 0; Dim < LaunchInfo.WorkDim; ++Dim) {
        LaunchInfo.LocalWorkSize[Dim] = 1;
      }
    }
  }

  const size_t *LocalWorkSize = LaunchInfo.LocalWorkSize.data();
  uint32_t NumWG = 1;
  for (uint32_t Dim = 0; Dim < LaunchInfo.WorkDim; ++Dim) {
    NumWG *= (LaunchInfo.GlobalWorkSize[Dim] + LocalWorkSize[Dim] - 1) /
             LocalWorkSize[Dim];
  }

  uint64_t NumWILocal = 1;
  for (uint32_t Dim = 0; Dim < LaunchInfo.WorkDim; ++Dim) {
    NumWILocal *= LocalWorkSize[Dim];
  }

  size_t SGSize = GetSubGroupSize(Kernel, DeviceInfo->Handle);
  uint32_t NumSG = ((NumWILocal + SGSize - 1) / SGSize) * NumWG;

  // Prepare asan runtime data
  LaunchInfo.Data.Host.GlobalShadowOffset = DeviceInfo->Shadow->ShadowBegin;
  LaunchInfo.Data.Host.GlobalShadowOffsetEnd = DeviceInfo->Shadow->ShadowEnd;
  LaunchInfo.Data.Host.DeviceTy = DeviceInfo->Type;
  LaunchInfo.Data.Host.Debug = getContext()->Options.Debug ? 1 : 0;

  if (KernelInfo.IsCheckShadowBounds) {
    LaunchInfo.Data.Host.GlobalShadowLowerBound =
        DeviceInfo->Shadow->ShadowLowerBound;
    LaunchInfo.Data.Host.GlobalShadowUpperBound =
        DeviceInfo->Shadow->ShadowUpperBound;
  }

  // Write shadow memory offset for local memory
  if (getContext()->Options.DetectLocals) {
    if (DeviceInfo->Shadow->AllocLocalShadow(
            Queue, NumWG, LaunchInfo.Data.Host.LocalShadowOffset,
            LaunchInfo.Data.Host.LocalShadowOffsetEnd) != UR_RESULT_SUCCESS) {
      UR_LOG_L(getContext()->logger, WARN,
               "Failed to allocate shadow memory for local memory");
      UR_LOG_L(getContext()->logger, WARN,
               "Skip checking local memory of kernel <{}>",
               GetKernelName(Kernel));
    } else {
      LaunchInfo.Data.Host.LocalWindowSize =
          DeviceInfo->Shadow->LocalWindowSize;
      UR_LOG_L(getContext()->logger, INFO,
               "ShadowMemory(Local, WorkGroup={}, Window={}, {} - {})", NumWG,
               LaunchInfo.Data.Host.LocalWindowSize,
               (void *)LaunchInfo.Data.Host.LocalShadowOffset,
               (void *)LaunchInfo.Data.Host.LocalShadowOffsetEnd);
    }
  }

  // Write shadow memory offset for private memory
  if (getContext()->Options.DetectPrivates) {
    if (DeviceInfo->Shadow->AllocPrivateShadow(
            Queue, NumSG, LaunchInfo.Data.Host.PrivateBase,
            LaunchInfo.Data.Host.PrivateShadowOffset,
            LaunchInfo.Data.Host.PrivateShadowOffsetEnd) != UR_RESULT_SUCCESS) {
      UR_LOG_L(getContext()->logger, WARN,
               "Failed to allocate shadow memory for private memory, "
               "maybe the number of subgroup ({}) is too large",
               NumSG);
      UR_LOG_L(getContext()->logger, WARN,
               "Skip checking private memory of kernel <{}>",
               GetKernelName(Kernel));
      LaunchInfo.Data.Host.PrivateShadowOffset = 0;
    } else {
      UR_LOG_L(getContext()->logger, INFO,
               "ShadowMemory(Private, SubGroup={}, {} - {})", NumSG,
               (void *)LaunchInfo.Data.Host.PrivateShadowOffset,
               (void *)LaunchInfo.Data.Host.PrivateShadowOffsetEnd);
    }
  }

  // Write local arguments info
  if (!KernelInfo.LocalArgs.empty()) {
    std::vector<LocalArgsInfo> LocalArgsInfo;
    for (auto [ArgIndex, ArgInfo] : KernelInfo.LocalArgs) {
      LocalArgsInfo.push_back(ArgInfo);
      UR_LOG_L(getContext()->logger, DEBUG,
               "local_args (argIndex={}, size={}, sizeWithRZ={})", ArgIndex,
               ArgInfo.Size, ArgInfo.SizeWithRedZone);
    }
    UR_CALL(LaunchInfo.Data.importLocalArgsInfo(Queue, LocalArgsInfo));
  }

  // sync asan runtime data to device side
  UR_CALL(LaunchInfo.Data.syncToDevice(Queue));

  UR_LOG_L(
      getContext()->logger, INFO,
      "LaunchInfo {} (GlobalShadow={}, LocalShadow={}, PrivateBase={}, "
      "PrivateShadow={}, GlobalShadowLowerBound={}, GlobalShadowUpperBound={}, "
      "LocalArgs={}, NumLocalArgs={}, Device={}, Debug={})",
      (void *)LaunchInfo.Data.getDevicePtr(),
      (void *)LaunchInfo.Data.Host.GlobalShadowOffset,
      (void *)LaunchInfo.Data.Host.LocalShadowOffset,
      (void *)LaunchInfo.Data.Host.PrivateBase,
      (void *)LaunchInfo.Data.Host.PrivateShadowOffset,
      (void *)LaunchInfo.Data.Host.GlobalShadowLowerBound,
      (void *)LaunchInfo.Data.Host.GlobalShadowUpperBound,
      (void *)LaunchInfo.Data.Host.LocalArgs, LaunchInfo.Data.Host.NumLocalArgs,
      ToString(LaunchInfo.Data.Host.DeviceTy), LaunchInfo.Data.Host.Debug);

  return UR_RESULT_SUCCESS;
}

std::optional<AllocationIterator>
AsanInterceptor::findAllocInfoByAddress(uptr Address) {
  std::shared_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
  auto It = m_AllocationMap.upper_bound(Address);
  if (It == m_AllocationMap.begin()) {
    return std::nullopt;
  }
  --It;

  // Maybe it's a host pointer
  if (Address < It->second->AllocBegin ||
      Address >= It->second->AllocBegin + It->second->AllocSize) {
    return std::nullopt;
  }
  return It;
}

std::vector<AllocationIterator>
AsanInterceptor::findAllocInfoByContext(ur_context_handle_t Context) {
  std::shared_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
  std::vector<AllocationIterator> AllocInfos;
  for (auto It = m_AllocationMap.begin(); It != m_AllocationMap.end(); It++) {
    const auto &[_, AI] = *It;
    if (AI->Context == Context) {
      AllocInfos.emplace_back(It);
    }
  }
  return AllocInfos;
}

void AsanInterceptor::eraseAllocInfoByContext(ur_context_handle_t Context) {
  std::scoped_lock<ur_shared_mutex> Guard(m_AllocationMapMutex);
  for (auto It = m_AllocationMap.begin(); It != m_AllocationMap.end();) {
    if (It->second->Context == Context) {
      It = m_AllocationMap.erase(It);
    } else {
      ++It;
    }
  }
}

bool ProgramInfo::isKernelInstrumented(ur_kernel_handle_t Kernel) const {
  const auto Name = GetKernelName(Kernel);
  return KernelMetadataMap.find(Name) != KernelMetadataMap.end();
}

const ProgramInfo::KernelMetadata &
ProgramInfo::getKernelMetadata(ur_kernel_handle_t Kernel) const {
  const auto Name = GetKernelName(Kernel);
  assert(KernelMetadataMap.find(Name) != KernelMetadataMap.end());
  return KernelMetadataMap.at(Name);
}

ContextInfo::~ContextInfo() {
  DeferredEvents.releaseAll();

  Stats.Print(Handle);

  InternalQueueMap.clear();

  reportMemoryLeaks();

  // Releasing the USM pool frees all memory of this context, and new
  // allocations may get the same addresses. Erase the allocation records first
  // so that they aren't mistaken for the new allocations.
  getAsanInterceptor()->eraseAllocInfoByContext(Handle);

  [[maybe_unused]] ur_result_t URes;
  if (USMPool) {
    URes = getContext()->urDdiTable.USM.pfnPoolRelease(USMPool);
    assert(URes == UR_RESULT_SUCCESS);
  }

  URes = getContext()->urDdiTable.Context.pfnRelease(Handle);
  assert(URes == UR_RESULT_SUCCESS);
}

void ContextInfo::reportMemoryLeaks() {
  if (!getContext()->Options.DetectLeaks ||
      !getAsanInterceptor()->isNormalExit()) {
    return;
  }
  for (const auto &It : getAsanInterceptor()->findAllocInfoByContext(Handle)) {
    const auto &[_, AI] = *It;
    if (!AI->IsReleased && AI->isAllocatedInContext()) {
      ReportMemoryLeak(AI);
    }
  }
}

ur_usm_pool_handle_t ContextInfo::getUSMPool() {
  std::call_once(PoolInit, [this]() {
    ur_usm_pool_desc_t Desc{UR_STRUCTURE_TYPE_USM_POOL_DESC, nullptr, 0};
    auto URes =
        getContext()->urDdiTable.USM.pfnPoolCreate(Handle, &Desc, &USMPool);
    if (URes != UR_RESULT_SUCCESS &&
        URes != UR_RESULT_ERROR_UNSUPPORTED_FEATURE) {
      UR_LOG_L(getContext()->logger, WARN,
               "Failed to create USM pool, the memory overhead "
               "may increase: {}",
               URes);
    }
  });
  return USMPool;
}

ur_queue_handle_t ContextInfo::getInternalQueue(ur_device_handle_t Device) {
  std::scoped_lock<ur_shared_mutex> Guard(InternalQueueMapMutex);
  if (!InternalQueueMap[Device])
    InternalQueueMap[Device].emplace(Handle, Device);
  return *InternalQueueMap[Device];
}

AsanRuntimeDataWrapper::~AsanRuntimeDataWrapper() {
  [[maybe_unused]] ur_result_t Result;
  if (Host.LocalArgs) {
    Result =
        getContext()->urDdiTable.USM.pfnFree(Context, (void *)Host.LocalArgs);
    assert(Result == UR_RESULT_SUCCESS);
  }
  if (DevicePtr) {
    Result = getContext()->urDdiTable.USM.pfnFree(Context, DevicePtr);
    assert(Result == UR_RESULT_SUCCESS);
  }
}

LaunchInfo::~LaunchInfo() {
  [[maybe_unused]] ur_result_t Result;
  Result = getContext()->urDdiTable.Context.pfnRelease(Context);
  assert(Result == UR_RESULT_SUCCESS);
  Result = getContext()->urDdiTable.Device.pfnRelease(Device);
  assert(Result == UR_RESULT_SUCCESS);
}

} // namespace asan

using namespace asan;

static AsanInterceptor *interceptor;

AsanInterceptor *getAsanInterceptor() { return interceptor; }

void initAsanInterceptor() {
  if (interceptor) {
    return;
  }
  interceptor = new AsanInterceptor();
}

void destroyAsanInterceptor() {
  delete interceptor;
  interceptor = nullptr;
}

} // namespace ur_sanitizer_layer
