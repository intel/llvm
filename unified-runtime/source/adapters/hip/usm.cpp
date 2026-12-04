//===--------- usm.cpp - HIP Adapter --------------------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cassert>
#include <cstring>

#include <unified-runtime/ur_api.h>

// Per-adapter translator for umf2urResult's provider-specific error path.
namespace umf {
namespace {
[[maybe_unused]] inline ur_result_t
hipGetProviderNativeError(const char *providerName, int32_t nativeError) {
  if (strcmp(providerName, "HIP") == 0) {
    // HIP provider stores native errors of ur_result_t type
    return static_cast<ur_result_t>(nativeError);
  }
  return UR_RESULT_ERROR_UNKNOWN;
}
} // namespace
} // namespace umf

#define UMF_GET_PROVIDER_NATIVE_ERROR ::umf::hipGetProviderNativeError

#include "adapter.hpp"
#include "common.hpp"
#include "context.hpp"
#include "device.hpp"
#include "platform.hpp"
#include "ur_util.hpp"
#include "usm.hpp"

/// USM: Implements USM Host allocations using HIP Pinned Memory
UR_APIEXPORT ur_result_t UR_APICALL
urUSMHostAlloc(ur_context_handle_t hContext, const ur_usm_desc_t *pUSMDesc,
               ur_usm_pool_handle_t hPool, size_t size, void **ppMem) {
  uint32_t alignment;
  UR_ASSERT(checkUSMAlignment(alignment, pUSMDesc),
            UR_RESULT_ERROR_INVALID_VALUE);

  if (!hPool) {
    return USMHostAllocImpl(ppMem, hContext, /* flags */ 0, size, alignment);
  }

  auto UMFPool = hPool->HostMemPool.get();
  *ppMem = umfPoolAlignedMalloc(UMFPool, size, alignment);
  if (*ppMem == nullptr) {
    auto umfErr = umfPoolGetLastAllocationError(UMFPool);
    return umf::umf2urResult(umfErr);
  }
  return UR_RESULT_SUCCESS;
}

/// USM: Implements USM device allocations using a normal HIP device pointer
UR_APIEXPORT ur_result_t UR_APICALL
urUSMDeviceAlloc(ur_context_handle_t hContext, ur_device_handle_t hDevice,
                 const ur_usm_desc_t *pUSMDesc, ur_usm_pool_handle_t hPool,
                 size_t size, void **ppMem) {
  uint32_t alignment;
  UR_ASSERT(checkUSMAlignment(alignment, pUSMDesc),
            UR_RESULT_ERROR_INVALID_VALUE);

  if (!hPool) {
    return USMDeviceAllocImpl(ppMem, hContext, hDevice, /* flags */ 0, size,
                              alignment);
  }

  auto UMFPool = hPool->DeviceMemPool.get();
  *ppMem = umfPoolAlignedMalloc(UMFPool, size, alignment);
  if (*ppMem == nullptr) {
    auto umfErr = umfPoolGetLastAllocationError(UMFPool);
    return umf::umf2urResult(umfErr);
  }
  return UR_RESULT_SUCCESS;
}

/// USM: Implements USM Shared allocations using HIP Managed Memory
UR_APIEXPORT ur_result_t UR_APICALL
urUSMSharedAlloc(ur_context_handle_t hContext, ur_device_handle_t hDevice,
                 const ur_usm_desc_t *pUSMDesc, ur_usm_pool_handle_t hPool,
                 size_t size, void **ppMem) {
  uint32_t alignment;
  UR_ASSERT(checkUSMAlignment(alignment, pUSMDesc),
            UR_RESULT_ERROR_INVALID_VALUE);

  if (!hPool) {
    return USMSharedAllocImpl(ppMem, hContext, hDevice, /*host flags*/ 0,
                              /*device flags*/ 0, size, alignment);
  }

  auto UMFPool = hPool->SharedMemPool.get();
  *ppMem = umfPoolAlignedMalloc(UMFPool, size, alignment);
  if (*ppMem == nullptr) {
    auto umfErr = umfPoolGetLastAllocationError(UMFPool);
    return umf::umf2urResult(umfErr);
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
USMFreeImpl([[maybe_unused]] ur_context_handle_t hContext, void *pMem) {
  ur_result_t Result = UR_RESULT_SUCCESS;
  try {
    hipPointerAttribute_t hipPointerAttributeType;
    UR_CHECK_ERROR(hipPointerGetAttributes(&hipPointerAttributeType, pMem));
#if HIP_VERSION >= 50600000
    const auto Type = hipPointerAttributeType.type;
#else
    const auto Type = hipPointerAttributeType.memoryType;
#endif
    UR_ASSERT(Type == hipMemoryTypeDevice || Type == hipMemoryTypeHost ||
                  Type == hipMemoryTypeManaged,
              UR_RESULT_ERROR_INVALID_MEM_OBJECT);
    if (Type == hipMemoryTypeDevice || Type == hipMemoryTypeManaged) {
      UR_CHECK_ERROR(hipFree(pMem));
    }
    if (Type == hipMemoryTypeHost) {
      UR_CHECK_ERROR(hipHostFree(pMem));
    }
  } catch (ur_result_t Error) {
    Result = Error;
  }
  return Result;
}

/// USM: Frees the given USM pointer associated with the context.
UR_APIEXPORT ur_result_t UR_APICALL urUSMFree(ur_context_handle_t hContext,
                                              void *pMem) {
  umf_memory_pool_handle_t Pool = nullptr;
  if (umfPoolByPtr(pMem, &Pool) == UMF_RESULT_SUCCESS && Pool) {
    return umf::umf2urResult(umfPoolFree(Pool, pMem));
  } else {
    return USMFreeImpl(hContext, pMem);
  }
}

ur_result_t USMDeviceAllocImpl(void **ResultPtr, ur_context_handle_t,
                               ur_device_handle_t Device,
                               ur_usm_device_mem_flags_t, size_t Size,
                               [[maybe_unused]] uint32_t Alignment) {
  try {
    ScopedDevice Active(Device);
    UR_CHECK_ERROR(hipMalloc(ResultPtr, Size));
  } catch (ur_result_t Err) {
    return Err;
  }

  assert(isPointerAlignedTo(Alignment, *ResultPtr));
  return UR_RESULT_SUCCESS;
}

ur_result_t USMSharedAllocImpl(void **ResultPtr, ur_context_handle_t,
                               ur_device_handle_t Device,
                               ur_usm_host_mem_flags_t,
                               ur_usm_device_mem_flags_t, size_t Size,
                               [[maybe_unused]] uint32_t Alignment) {
  try {
    ScopedDevice Active(Device);
    UR_CHECK_ERROR(hipMallocManaged(ResultPtr, Size, hipMemAttachGlobal));
  } catch (ur_result_t Err) {
    return Err;
  }

  assert(isPointerAlignedTo(Alignment, *ResultPtr));
  return UR_RESULT_SUCCESS;
}

ur_result_t USMHostAllocImpl(void **ResultPtr,
                             [[maybe_unused]] ur_context_handle_t Context,
                             ur_usm_host_mem_flags_t, size_t Size,
                             [[maybe_unused]] uint32_t Alignment) {
  try {
    UR_CHECK_ERROR(hipHostMalloc(ResultPtr, Size));
  } catch (ur_result_t Err) {
    return Err;
  }

  assert(isPointerAlignedTo(Alignment, *ResultPtr));
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
urUSMGetMemAllocInfo(ur_context_handle_t hContext, const void *pMem,
                     ur_usm_alloc_info_t propName, size_t propValueSize,
                     void *pPropValue, size_t *pPropValueSizeRet) {
  UrReturnHelper ReturnValue(propValueSize, pPropValue, pPropValueSizeRet);

  try {
    switch (propName) {
    case UR_USM_ALLOC_INFO_TYPE: {
      auto MaybePointerAttrs = getPointerAttributes(pMem);
      if (!MaybePointerAttrs.has_value()) {
        // pointer not known to the HIP subsystem
        return ReturnValue(UR_USM_TYPE_UNKNOWN);
      }
      auto Value = getMemoryType(*MaybePointerAttrs);
      UR_ASSERT(Value == hipMemoryTypeDevice || Value == hipMemoryTypeHost ||
                    Value == hipMemoryTypeManaged,
                UR_RESULT_ERROR_INVALID_MEM_OBJECT);
      if (MaybePointerAttrs->isManaged || Value == hipMemoryTypeManaged) {
        // pointer to managed memory
        return ReturnValue(UR_USM_TYPE_SHARED);
      }
      if (Value == hipMemoryTypeDevice) {
        // pointer to device memory
        return ReturnValue(UR_USM_TYPE_DEVICE);
      }
      if (Value == hipMemoryTypeHost) {
        // pointer to host memory
        return ReturnValue(UR_USM_TYPE_HOST);
      }
      // should never get here
      ur::unreachable();
    }
    case UR_USM_ALLOC_INFO_DEVICE: {
      auto MaybePointerAttrs = getPointerAttributes(pMem);
      if (!MaybePointerAttrs.has_value()) {
        // pointer not known to the HIP subsystem
        return ReturnValue(UR_USM_TYPE_UNKNOWN);
      }

      int DeviceIdx = MaybePointerAttrs->device;

      // hip backend has only one platform containing all devices
      ur_platform_handle_t platform;
      ur_adapter_handle_t AdapterHandle = ur::hip::adapter;
      UR_CHECK_ERROR(urPlatformGet(AdapterHandle, 1, &platform, nullptr));

      // get the device from the platform
      ur_device_handle_t Device = platform->Devices[DeviceIdx].get();
      return ReturnValue(Device);
    }
    case UR_USM_ALLOC_INFO_POOL: {
      umf_memory_pool_handle_t UMFPool = nullptr;
      auto UMFResult = umfPoolByPtr(pMem, &UMFPool);
      if (UMFResult != UMF_RESULT_SUCCESS || !UMFPool) {
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
      ur_usm_pool_handle_t Pool = hContext->getOwningURPool(UMFPool);
      if (!Pool) {
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
      return ReturnValue(Pool);
    }
    case UR_USM_ALLOC_INFO_BASE_PTR:
      // HIP gives us the ability to query the base pointer for a device
      // pointer, so check whether we've got one of those.
      if (auto MaybePointerAttrs = getPointerAttributes(pMem)) {
        if (getMemoryType(*MaybePointerAttrs) == hipMemoryTypeDevice) {
          void *Base = nullptr;
          UR_CHECK_ERROR(hipPointerGetAttribute(
              &Base, HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
              reinterpret_cast<hipDeviceptr_t>(const_cast<void *>(pMem))));
          return ReturnValue(Base);
        }
      }
      // If not, we can't be sure.
      return UR_RESULT_ERROR_INVALID_VALUE;
    case UR_USM_ALLOC_INFO_SIZE: {
      size_t RangeSize = 0;
      UR_CHECK_ERROR(hipMemPtrGetInfo(const_cast<void *>(pMem), &RangeSize));
      return ReturnValue(RangeSize);
    }
    default:
      return UR_RESULT_ERROR_INVALID_ENUMERATION;
    }
  } catch (ur_result_t Error) {
    return Error;
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMImportExp(ur_context_handle_t, void *,
                                                   size_t Size) {
  UR_ASSERT(Size > 0, UR_RESULT_ERROR_INVALID_VALUE);
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMReleaseExp(ur_context_handle_t,
                                                    void *) {
  return UR_RESULT_SUCCESS;
}

umf_result_t USMMemoryProvider::initialize(ur_context_handle_t Ctx,
                                           ur_device_handle_t Dev) {
  Context = Ctx;
  Device = Dev;
  // There isn't a way to query this in cuda, and there isn't much info on
  // cuda's approach to alignment or transfer granularity between host and
  // device. Within UMF this is only used to influence alignment, and since we
  // discard that in our alloc implementations it seems we can safely ignore
  // this as well, for now.
  MinPageSize = 0;

  return UMF_RESULT_SUCCESS;
}

enum umf_result_t USMMemoryProvider::alloc(size_t Size, size_t Align,
                                           void **Ptr) {
  auto Res = allocateImpl(Ptr, Size, Align);
  if (Res != UR_RESULT_SUCCESS) {
    getLastStatusRef() = Res;
    return UMF_RESULT_ERROR_MEMORY_PROVIDER_SPECIFIC;
  }

  return UMF_RESULT_SUCCESS;
}

enum umf_result_t USMMemoryProvider::free(void *Ptr, size_t Size) {
  (void)Size;

  auto Res = USMFreeImpl(Context, Ptr);
  if (Res != UR_RESULT_SUCCESS) {
    getLastStatusRef() = Res;
    return UMF_RESULT_ERROR_MEMORY_PROVIDER_SPECIFIC;
  }

  return UMF_RESULT_SUCCESS;
}

enum umf_result_t USMMemoryProvider::get_last_native_error(const char **ErrMsg,
                                                           int32_t *ErrCode) {
  (void)ErrMsg;
  *ErrCode = static_cast<int32_t>(getLastStatusRef());
  return UMF_RESULT_SUCCESS;
}

umf_result_t USMMemoryProvider::get_min_page_size(const void *Ptr,
                                                  size_t *PageSize) {
  (void)Ptr;
  *PageSize = MinPageSize;

  return UMF_RESULT_SUCCESS;
}

ur_result_t USMSharedMemoryProvider::allocateImpl(void **ResultPtr, size_t Size,
                                                  uint32_t Alignment) {
  return USMSharedAllocImpl(ResultPtr, Context, Device, /*host flags*/ 0,
                            /*device flags*/ 0, Size, Alignment);
}

ur_result_t USMDeviceMemoryProvider::allocateImpl(void **ResultPtr, size_t Size,
                                                  uint32_t Alignment) {
  return USMDeviceAllocImpl(ResultPtr, Context, Device, /* flags */ 0, Size,
                            Alignment);
}

ur_result_t USMHostMemoryProvider::allocateImpl(void **ResultPtr, size_t Size,
                                                uint32_t Alignment) {
  return USMHostAllocImpl(ResultPtr, Context, /* flags */ 0, Size, Alignment);
}

ur_usm_pool_handle_t_::ur_usm_pool_handle_t_(ur_context_handle_t Context,
                                             ur_usm_pool_desc_t *PoolDesc)
    : handle_base(), Context(Context) {

  const void *pNext = PoolDesc->pNext;
  while (pNext != nullptr) {
    const ur_base_desc_t *BaseDesc = static_cast<const ur_base_desc_t *>(pNext);
    switch (BaseDesc->stype) {
    case UR_STRUCTURE_TYPE_USM_POOL_LIMITS_DESC: {
      const ur_usm_pool_limits_desc_t *Limits =
          reinterpret_cast<const ur_usm_pool_limits_desc_t *>(BaseDesc);
      for (auto &config : DisjointPoolConfigs.Configs) {
        config.MaxPoolableSize = Limits->maxPoolableSize;
        config.SlabMinSize = Limits->minDriverAllocSize;
      }
      break;
    }
    default: {
      throw UR_RESULT_ERROR_INVALID_ARGUMENT;
    }
    }
    pNext = BaseDesc->pNext;
  }

  auto MemProvider =
      umf::memoryProviderMakeUnique<USMHostMemoryProvider>(Context, nullptr)
          .second;

  auto UmfHostParamsHandle = getUmfParamsHandle(
      DisjointPoolConfigs.Configs[usm::DisjointPoolMemType::Host]);
  HostMemPool =
      umf::poolMakeUniqueFromOps(umfDisjointPoolOps(), std::move(MemProvider),
                                 UmfHostParamsHandle.get())
          .second;

  for (const auto &Device : Context->getDevices()) {
    MemProvider =
        umf::memoryProviderMakeUnique<USMDeviceMemoryProvider>(Context, Device)
            .second;
    auto UmfDeviceParamsHandle = getUmfParamsHandle(
        DisjointPoolConfigs.Configs[usm::DisjointPoolMemType::Device]);
    DeviceMemPool =
        umf::poolMakeUniqueFromOps(umfDisjointPoolOps(), std::move(MemProvider),
                                   UmfDeviceParamsHandle.get())
            .second;

    MemProvider =
        umf::memoryProviderMakeUnique<USMSharedMemoryProvider>(Context, Device)
            .second;
    auto UmfSharedParamsHandle = getUmfParamsHandle(
        DisjointPoolConfigs.Configs[usm::DisjointPoolMemType::Shared]);
    SharedMemPool =
        umf::poolMakeUniqueFromOps(umfDisjointPoolOps(), std::move(MemProvider),
                                   UmfSharedParamsHandle.get())
            .second;
    Context->addPool(this);
  }
}

bool ur_usm_pool_handle_t_::hasUMFPool(umf_memory_pool_t *umf_pool) {
  return DeviceMemPool.get() == umf_pool || SharedMemPool.get() == umf_pool ||
         HostMemPool.get() == umf_pool;
}

#ifdef UR_HIP_MEMPOOL_SUPPORTED
ur_usm_pool_handle_t_::ur_usm_pool_handle_t_(ur_context_handle_t Context,
                                             ur_device_handle_t Device,
                                             ur_usm_pool_desc_t *PoolDesc)
    : handle_base(), Context{Context}, Device{Device} {
  if (!(PoolDesc->flags & UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP))
    throw UR_RESULT_ERROR_INVALID_ARGUMENT;

  hipMemPoolProps MemPoolProps{};
  size_t threshold = 0;

  const void *pNext = PoolDesc->pNext;
  while (pNext != nullptr) {
    const ur_base_desc_t *BaseDesc = static_cast<const ur_base_desc_t *>(pNext);
    switch (BaseDesc->stype) {
    case UR_STRUCTURE_TYPE_USM_POOL_LIMITS_DESC: {
      const ur_usm_pool_limits_desc_t *Limits =
          reinterpret_cast<const ur_usm_pool_limits_desc_t *>(BaseDesc);
#if HIP_VERSION >= 60200000
      // hipMemPoolProps::maxSize was introduced in ROCm 6.2.
      MemPoolProps.maxSize = Limits->maxPoolableSize;
#endif
      maxSize = Limits->maxPoolableSize;
      threshold = Limits->minDriverAllocSize;
      break;
    }
    default: {
      throw UR_RESULT_ERROR_INVALID_ARGUMENT;
    }
    }
    pNext = BaseDesc->pNext;
  }

  MemPoolProps.allocType = hipMemAllocationTypePinned;
  MemPoolProps.location.id = Device->getIndex();
  MemPoolProps.location.type = hipMemLocationTypeDevice;
  UR_CHECK_ERROR(hipMemPoolCreate(&HIPMemPool, &MemPoolProps));

  // Release threshold is not a property when creating a pool.
  // It must be set separately.
  UR_CHECK_ERROR(urUSMPoolSetInfoExp(this,
                                     UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP,
                                     &threshold, 8 /*uint64_t*/));
}

ur_usm_pool_handle_t_::ur_usm_pool_handle_t_(ur_context_handle_t Context,
                                             ur_device_handle_t Device,
                                             hipMemPool_t HIPMemPool)
    : handle_base(), Context{Context}, Device{Device}, HIPMemPool(HIPMemPool),
      IsDefaultPool(true) {}
#endif // UR_HIP_MEMPOOL_SUPPORTED

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolCreate(
    /// [in] handle of the context object
    ur_context_handle_t Context,
    /// [in] pointer to USM pool descriptor. Can be chained with
    /// ::ur_usm_pool_limits_desc_t
    ur_usm_pool_desc_t *PoolDesc,
    /// [out] pointer to USM memory pool
    ur_usm_pool_handle_t *Pool) {
  // Without pool tracking we can't free pool allocations.
  if (PoolDesc->flags & UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  try {
    *Pool = reinterpret_cast<ur_usm_pool_handle_t>(
        new ur_usm_pool_handle_t_(Context, PoolDesc));
  } catch (ur_result_t e) {
    return e;
  } catch (umf_result_t e) {
    return umf::umf2urResult(e);
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolRetain(
    /// [in] pointer to USM memory pool
    ur_usm_pool_handle_t Pool) {
  Pool->RefCount.retain();
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolRelease(
    /// [in] pointer to USM memory pool
    ur_usm_pool_handle_t Pool) {
  // Wrappers of default native pools are owned by the context.
  if (Pool->IsDefaultPool)
    return UR_RESULT_SUCCESS;
  if (!Pool->RefCount.release()) {
    return UR_RESULT_SUCCESS;
  }
  Pool->Context->removePool(Pool);
  delete Pool;
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolGetInfo(
    /// [in] handle of the USM memory pool
    ur_usm_pool_handle_t hPool,
    /// [in] name of the pool property to query
    ur_usm_pool_info_t propName,
    /// [in] size in bytes of the pool property value provided
    size_t propSize,
    /// [out][optional][typename(propName, propSize)] value of the pool property
    void *pPropValue,
    /// [out][optional] size in bytes returned in pool property value
    size_t *pPropSizeRet) {
  UrReturnHelper ReturnValue(propSize, pPropValue, pPropSizeRet);

  switch (propName) {
  case UR_USM_POOL_INFO_REFERENCE_COUNT: {
    return ReturnValue(hPool->RefCount.getCount());
  }
  case UR_USM_POOL_INFO_CONTEXT: {
    return ReturnValue(hPool->Context);
  }
  default: {
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }
  }
}

bool checkUSMAlignment(uint32_t &alignment, const ur_usm_desc_t *pUSMDesc) {
  alignment = pUSMDesc ? pUSMDesc->align : 0u;
  return (!pUSMDesc ||
          (alignment == 0 || ((alignment & (alignment - 1)) == 0)));
}

#ifdef UR_HIP_MEMPOOL_SUPPORTED
UR_APIEXPORT ur_result_t UR_APICALL
urUSMPoolCreateExp(ur_context_handle_t Context, ur_device_handle_t Device,
                   ur_usm_pool_desc_t *pPoolDesc, ur_usm_pool_handle_t *pPool) {
  // This entry point only supports native mem pools.
  if (!(pPoolDesc->flags & UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP))
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  try {
    *pPool = reinterpret_cast<ur_usm_pool_handle_t>(
        new ur_usm_pool_handle_t_(Context, Device, pPoolDesc));
  } catch (ur_result_t e) {
    return e;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
urUSMPoolDestroyExp(ur_context_handle_t hContext, ur_device_handle_t hDevice,
                    ur_usm_pool_handle_t hPool) {
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);
  // Default pools are owned by the context and must not be destroyed.
  UR_ASSERT(hPool->usesHipPool() && !hPool->IsDefaultPool,
            UR_RESULT_ERROR_INVALID_VALUE);
  ScopedDevice Active(hDevice);

  try {
    UR_CHECK_ERROR(hipMemPoolDestroy(hPool->getHipPool()));
    // Native pools are not tracked by the context and the SYCL runtime does
    // not call urUSMPoolRelease on them, so release the wrapper here.
    delete hPool;
  } catch (ur_result_t Err) {
    return Err;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
urUSMPoolSetInfoExp(ur_usm_pool_handle_t hPool, ur_usm_pool_info_t propName,
                    void *pPropValue, size_t propSize) {
  hipMemPoolAttr attr;

  // All current values are expected to be of size uint64_t, which is what
  // hipMemPoolSetAttribute reads from pPropValue.
  if (propSize < sizeof(uint64_t))
    return UR_RESULT_ERROR_INVALID_SIZE;
  switch (propName) {
  case UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP:
    attr = hipMemPoolAttrReleaseThreshold;
    break;
  case UR_USM_POOL_INFO_RESERVED_HIGH_EXP:
    attr = hipMemPoolAttrReservedMemHigh;
    break;
  case UR_USM_POOL_INFO_USED_HIGH_EXP:
    attr = hipMemPoolAttrUsedMemHigh;
    break;
  default:
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }
  try {
    UR_CHECK_ERROR(
        hipMemPoolSetAttribute(hPool->getHipPool(), attr, pPropValue));
  } catch (ur_result_t Err) {
    return Err;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolGetDefaultDevicePoolExp(
    ur_context_handle_t hContext, ur_device_handle_t hDevice,
    ur_usm_pool_handle_t *pPool) {
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);
  ScopedDevice Active(hDevice);

  try {
    // The wrapper is cached in, and owned by, the context so that repeated
    // queries do not leak and the borrowed native pool is never destroyed.
    *pPool = hContext->getOrCreateDefaultDevicePool(hDevice);
  } catch (ur_result_t Err) {
    return Err;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
urUSMPoolGetInfoExp(ur_usm_pool_handle_t hPool, ur_usm_pool_info_t propName,
                    void *pPropValue, size_t *pPropSizeRet) {
  hipMemPoolAttr attr;

  switch (propName) {
  case UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP:
    attr = hipMemPoolAttrReleaseThreshold;
    break;
  case UR_USM_POOL_INFO_RESERVED_CURRENT_EXP:
    attr = hipMemPoolAttrReservedMemCurrent;
    break;
  case UR_USM_POOL_INFO_RESERVED_HIGH_EXP:
    attr = hipMemPoolAttrReservedMemHigh;
    break;
  case UR_USM_POOL_INFO_USED_CURRENT_EXP:
    attr = hipMemPoolAttrUsedMemCurrent;
    break;
  case UR_USM_POOL_INFO_USED_HIGH_EXP:
    attr = hipMemPoolAttrUsedMemHigh;
    break;
  default:
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }

  uint64_t value = 0;
  UR_CHECK_ERROR(
      hipMemPoolGetAttribute(hPool->getHipPool(), attr, (void *)&value));

  if (pPropValue) {
    *(size_t *)pPropValue = value;
  }
  if (pPropSizeRet) {
    *(size_t *)pPropSizeRet = sizeof(size_t);
  }

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL
urUSMPoolTrimToExp(ur_context_handle_t hContext, ur_device_handle_t hDevice,
                   ur_usm_pool_handle_t hPool, size_t minBytesToKeep) {
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);
  ScopedDevice Active(hDevice);

  try {
    UR_CHECK_ERROR(hipMemPoolTrimTo(hPool->getHipPool(), minBytesToKeep));
  } catch (ur_result_t Err) {
    return Err;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }

  return UR_RESULT_SUCCESS;
}

#else  // UR_HIP_MEMPOOL_SUPPORTED
// Native memory pools require the HIP stream-ordered memory allocator.
UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolCreateExp(ur_context_handle_t,
                                                       ur_device_handle_t,
                                                       ur_usm_pool_desc_t *,
                                                       ur_usm_pool_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolDestroyExp(ur_context_handle_t,
                                                        ur_device_handle_t,
                                                        ur_usm_pool_handle_t) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolSetInfoExp(ur_usm_pool_handle_t,
                                                        ur_usm_pool_info_t,
                                                        void *, size_t) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolGetDefaultDevicePoolExp(
    ur_context_handle_t, ur_device_handle_t, ur_usm_pool_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolGetInfoExp(ur_usm_pool_handle_t,
                                                        ur_usm_pool_info_t,
                                                        void *, size_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolTrimToExp(ur_context_handle_t,
                                                       ur_device_handle_t,
                                                       ur_usm_pool_handle_t,
                                                       size_t) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
#endif // UR_HIP_MEMPOOL_SUPPORTED

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolGetDevicePoolExp(
    ur_context_handle_t, ur_device_handle_t, ur_usm_pool_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMPoolSetDevicePoolExp(
    ur_context_handle_t, ur_device_handle_t, ur_usm_pool_handle_t) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMContextMemcpyExp(ur_context_handle_t,
                                                          void *, const void *,
                                                          size_t) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMHostAllocRegisterExp(
    ur_context_handle_t /*hContext*/, void * /*pHostMem*/, size_t /*size*/,
    const ur_exp_usm_host_alloc_register_properties_t * /*pProperties*/) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMHostAllocUnregisterExp(
    ur_context_handle_t /*hContext*/, void * /*pHostMem*/) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urUSMGetHandleForAddressRangeExp(
    ur_context_handle_t, const void *, size_t,
    ur_exp_address_range_export_type_t,
    const ur_exp_address_range_handle_properties_t *,
    ur_exp_address_range_export_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
