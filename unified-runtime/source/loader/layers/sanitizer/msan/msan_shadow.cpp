/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file msan_shadow.cpp
 *
 */

#include "msan_shadow.hpp"
#include "msan_interceptor.hpp"
#include "sanitizer_common/sanitizer_utils.hpp"
#include "unified-runtime/ur_api.h"
#include "ur_sanitizer_layer.hpp"

namespace ur_sanitizer_layer {
namespace msan {

namespace {

//
// The CPU part of shadow mapping is based on llvm/compiler-rt/lib/msan/msan.h
//
struct MappingDesc {
  uptr start;
  uptr end;
  enum Type {
    INVALID = 1,
    ALLOCATOR = 2,
    APP = 4,
    SHADOW = 8,
    ORIGIN = 16,
  } type;
  const char *name;
};

const MappingDesc kMemoryLayout[] = {
    {0x000000000000ULL, 0x010000000000ULL, MappingDesc::APP, "app-1"},
    {0x010000000000ULL, 0x100000000000ULL, MappingDesc::SHADOW, "shadow-2"},
    {0x100000000000ULL, 0x110000000000ULL, MappingDesc::INVALID, "invalid"},
    {0x110000000000ULL, 0x200000000000ULL, MappingDesc::ORIGIN, "origin-2"},
    {0x200000000000ULL, 0x300000000000ULL, MappingDesc::SHADOW, "shadow-3"},
    {0x300000000000ULL, 0x400000000000ULL, MappingDesc::ORIGIN, "origin-3"},
    {0x400000000000ULL, 0x500000000000ULL, MappingDesc::INVALID, "invalid"},
    {0x500000000000ULL, 0x510000000000ULL, MappingDesc::SHADOW, "shadow-1"},
    {0x510000000000ULL, 0x600000000000ULL, MappingDesc::APP, "app-2"},
    {0x600000000000ULL, 0x610000000000ULL, MappingDesc::ORIGIN, "origin-1"},
    {0x610000000000ULL, 0x700000000000ULL, MappingDesc::INVALID, "invalid"},
    {0x700000000000ULL, 0x740000000000ULL, MappingDesc::ALLOCATOR, "allocator"},
    {0x740000000000ULL, 0x800000000000ULL, MappingDesc::APP, "app-3"}};

const uptr kMemoryLayoutSize = sizeof(kMemoryLayout) / sizeof(kMemoryLayout[0]);

#define MEM_TO_SHADOW(mem) (((uptr)(mem)) ^ 0x500000000000ULL)
#define SHADOW_TO_ORIGIN(mem) (((uptr)(mem)) + 0x100000000000ULL)

} // namespace

std::shared_ptr<MsanShadowMemory>
GetMsanShadowMemory(ur_context_handle_t Context, ur_device_handle_t Device,
                    DeviceType Type) {
  if (Type == DeviceType::CPU) {
    static std::shared_ptr<MsanShadowMemory> ShadowCPU =
        std::make_shared<MsanShadowMemoryCPU>(Context, Device);
    return ShadowCPU;
  } else if (Type == DeviceType::GPU_PVC) {
    static std::shared_ptr<MsanShadowMemory> ShadowPVC =
        std::make_shared<MsanShadowMemoryPVC>(Context, Device);
    return ShadowPVC;
  } else if (Type == DeviceType::GPU_DG2) {
    static std::shared_ptr<MsanShadowMemory> ShadowDG2 =
        std::make_shared<MsanShadowMemoryDG2>(Context, Device);
    return ShadowDG2;
  }

  die("GetMsanShadowMemory: Unsupport device type");
  return nullptr;
}

ur_result_t MsanShadowMemoryCPU::Setup() {
  if (ShadowBegin != 0)
    return UR_RESULT_SUCCESS;

  bool Initialized = true;
  for (unsigned i = 0; i < kMemoryLayoutSize; ++i) {
    uptr Start = kMemoryLayout[i].start;
    uptr End = kMemoryLayout[i].end;
    uptr Size = End - Start;
    MappingDesc::Type Type = kMemoryLayout[i].type;

    bool IsMap = Type == MappingDesc::SHADOW || Type == MappingDesc::ORIGIN;
    bool IsProtect = Type == MappingDesc::INVALID;

    if (IsMap) {
      if (!MmapFixedNoReserve(Start, Size)) {
        UR_LOG_L(getContext()->logger, DEBUG,
                 "Failed to mmap shadow memory: {} - {}", (void *)Start,
                 (void *)End);
        Initialized = false;
        break;
      }
      DontCoredumpRange(Start, Size);
    }
    if (IsProtect) {
      if (!ProtectMemoryRange(Start, Size)) {
        UR_LOG_L(getContext()->logger, DEBUG,
                 "Failed to protect memory range: {} - {}", (void *)Start,
                 (void *)End);
        Initialized = false;
        break;
      }
    }
  }

  if (!Initialized) {
    TryReExecWithoutASLR();
    die("Device MemorySanitizer failed to reserve shadow memory since shadow "
        "memory interleaves with an existing mapping.");
  }

  ShadowBegin = kMemoryLayout[1].start;
  ShadowEnd = kMemoryLayout[9].end;
  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryCPU::Destory() {
  if (ShadowBegin == 0 && ShadowEnd == 0) {
    return UR_RESULT_SUCCESS;
  }

  for (unsigned i = 0; i < kMemoryLayoutSize; ++i) {
    uptr Start = kMemoryLayout[i].start;
    uptr End = kMemoryLayout[i].end;
    uptr Size = End - Start;
    MappingDesc::Type Type = kMemoryLayout[i].type;
    bool IsMap = Type == MappingDesc::SHADOW || Type == MappingDesc::ORIGIN;
    if (IsMap) {
      if (!Munmap(Start, Size)) {
        return UR_RESULT_ERROR_UNKNOWN;
      }
    }
  }
  ShadowBegin = ShadowEnd = 0;
  return UR_RESULT_SUCCESS;
}

uptr MsanShadowMemoryCPU::MemToShadow(uptr Ptr) { return MEM_TO_SHADOW(Ptr); }

uptr MsanShadowMemoryCPU::MemToOrigin(uptr Ptr) {
  uptr AlignedPtr = RoundDownTo(Ptr, MSAN_ORIGIN_GRANULARITY);
  return SHADOW_TO_ORIGIN(MEM_TO_SHADOW(AlignedPtr));
}

ur_result_t MsanShadowMemoryCPU::EnqueuePoisonShadow(
    ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
    uint32_t NumEvents, const ur_event_handle_t *EventWaitList,
    ur_event_handle_t *OutEvent) {
  return EnqueuePoisonShadowWithOrigin(Queue, Ptr, Size, Value, nullptr,
                                       NumEvents, EventWaitList, OutEvent);
}

ur_result_t MsanShadowMemoryCPU::EnqueuePoisonShadowWithOrigin(
    ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
    const uint32_t *Origin, uint32_t NumEvents,
    const ur_event_handle_t *EventWaitList, ur_event_handle_t *OutEvent) {
  if (Size) {
    {
      const uptr ShadowBegin = MemToShadow(Ptr);
      const uptr ShadowEnd = MemToShadow(Ptr + Size - 1);
      assert(ShadowBegin <= ShadowEnd);
      UR_LOG_L(getContext()->logger, DEBUG,
               "EnqueuePoisonShadow(addr={}, count={}, value={})",
               (void *)ShadowBegin, ShadowEnd - ShadowBegin + 1,
               (void *)(uptr)*Value);
      memset((void *)ShadowBegin, *Value, ShadowEnd - ShadowBegin + 1);
    }
    if (Origin && *Origin != 0) {
      const uptr OriginBegin = MemToOrigin(Ptr);
      const uptr OriginEnd =
          MemToOrigin(Ptr + Size - 1) + MSAN_ORIGIN_GRANULARITY;
      assert(OriginBegin <= OriginEnd);
      UR_LOG_L(getContext()->logger, DEBUG,
               "EnqueuePoisonOrigin(addr={}, count={}, value={})",
               (void *)OriginBegin, OriginEnd - OriginBegin + 1,
               (void *)(uptr)*Origin);
      // memset((void *)OriginBegin, Value, OriginEnd - OriginBegin + 1);
      std::fill((uint32_t *)OriginBegin, (uint32_t *)OriginEnd, *Origin);
    }
  }

  if (OutEvent) {
    UR_CALL(getContext()->urDdiTable.Enqueue.pfnEventsWait(
        Queue, NumEvents, EventWaitList, OutEvent));
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::Setup() {
  LocalWindowSize = RoundUpToPowerOfTwo(GetDeviceLocalMemorySize(Device));

  // Currently, Level-Zero doesn't create independent VAs for each contexts, if
  // we reserve shadow memory for each contexts, this will cause out-of-resource
  // error when user uses multiple contexts. Therefore, we just create one
  // shadow memory here.
  static ur_result_t Result = [this]() {
    auto Result = ReserveShadow();
    if (Result != UR_RESULT_SUCCESS) {
      FreeShadow();
      return Result;
    }
    // Retain the context which reserves shadow memory
    getContext()->urDdiTable.Context.pfnRetain(Context);
    return UR_RESULT_SUCCESS;
  }();
  return Result;
}

ur_result_t MsanShadowMemoryGPU::ReserveShadow() {
  const size_t ShadowSize = GetShadowSize();
  // To reserve very large amount of GPU virtual memroy, the pStart param
  // should be beyond the SVM range, so that GFX driver will automatically
  // switch to reservation on the GPU heap.
  const void *StartAddress = (void *)GetStartAddress();
  // TODO: Protect Bad Zone
  UR_CALL(Reserve(ShadowSize, StartAddress, ShadowBegin));
  ShadowEnd = ShadowBegin + ShadowSize;
  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::Reserve(size_t Size, const void *StartAddress,
                                         uptr &Begin, bool MayFail) {
  // See CheckHostRange()
  assert(Size % MSAN_HOST_WINDOW_SIZE == 0);
  // The reservation may only be aligned to 64 KiB, but shadow pages have to
  // lie inside it, so reserve one more page and align the start up.
  const size_t PageSize = GetShadowPageSize(Context, Device);
  const size_t ReservedSize = Size + PageSize;
  uptr ReservedBegin = 0;
  auto Result = getContext()->urDdiTable.VirtualMem.pfnReserve(
      Context, StartAddress, ReservedSize, (void **)&ReservedBegin);
  if (Result != UR_RESULT_SUCCESS) {
    if (MayFail) {
      UR_LOG_L(getContext()->logger, DEBUG,
               "Shadow memory reserved failed with size {}: {}",
               (void *)ReservedSize, Result);
    } else {
      UR_LOG_L(getContext()->logger, ERR,
               "Shadow memory reserved failed with size {}: {}",
               (void *)ReservedSize, Result);
    }
    Begin = 0;
    return Result;
  }
  VirtualMemReservations.emplace_back(ReservedBegin, ReservedSize);
  Begin = RoundUpTo(ReservedBegin, PageSize);
  Reservations.emplace_back(Begin, Begin + Size);
  UR_LOG_L(getContext()->logger, INFO, "ShadowMemory(Reserved): {} - {}",
           (void *)Begin, (void *)(Begin + Size));
  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::SetupHostWindows(uptr Shadow, uptr Origin) {
  auto Result = getContext()->urDdiTable.USM.pfnHostAlloc(
      Context, nullptr, nullptr, MSAN_ORIGIN_GRANULARITY, (void **)&Anchor);
  if (Result != UR_RESULT_SUCCESS) {
    UR_LOG_L(getContext()->logger, ERR,
             "Failed to allocate the anchor of shadow memory: {}", Result);
    Anchor = 0;
    return Result;
  }
  GlobalShadow.HostShadow = Shadow;
  GlobalShadow.HostOrigin = Origin;
  GlobalShadow.HostBias = MSAN_HOST_WINDOW_SIZE / 2 - Anchor;
  UR_LOG_L(getContext()->logger, INFO, "ShadowMemory(Anchor): {}",
           (void *)Anchor);
  return UR_RESULT_SUCCESS;
}

const char *MsanShadowMemoryGPU::CheckHostRange(uptr Ptr, uptr Size) const {
  constexpr int64_t HalfH = MSAN_HOST_WINDOW_SIZE / 2;
  if (Size > (uptr)HalfH) {
    return "range is larger than 1TB";
  }
  // Distance of Ptr from the anchor, not counting the reservations in between.
  // Skipping a reservation doesn't change where Ptr folds to, as its size is a
  // whole multiple of MSAN_HOST_WINDOW_SIZE
  int64_t Distance = (int64_t)(Ptr - Anchor);
  for (const auto &[Begin, End] : Reservations) {
    if (Begin >= Anchor && End <= Ptr) {
      Distance -= (int64_t)(End - Begin);
    } else if (Begin >= Ptr + Size && End <= Anchor) {
      Distance += (int64_t)(End - Begin);
    }
  }
  if (Distance < -HalfH || Distance > HalfH - (int64_t)Size) {
    return "host/shared USM is more than 1TB away from the anchor";
  }
  return nullptr;
}

ur_result_t MsanShadowMemoryGPU::FreeShadow() {
  ur_result_t Result = UR_RESULT_SUCCESS;
  if (Anchor != 0) {
    Result = getContext()->urDdiTable.USM.pfnFree(Context, (void *)Anchor);
    Anchor = 0;
  }
  for (const auto &[Begin, Size] : VirtualMemReservations) {
    auto URes = getContext()->urDdiTable.VirtualMem.pfnFree(
        Context, (const void *)Begin, Size);
    if (Result == UR_RESULT_SUCCESS) {
      Result = URes;
    }
  }
  VirtualMemReservations.clear();
  Reservations.clear();
  ShadowBegin = ShadowEnd = 0;
  GlobalShadow = {};
  return Result;
}

ur_result_t MsanShadowMemoryGPU::Destory() {
  if (ShadowBegin == 0) {
    return UR_RESULT_SUCCESS;
  }
  static ur_result_t Result = [this]() {
    auto Result = FreeShadow();

    if (PrivateShadowOffset != 0) {
      UR_CALL(getContext()->urDdiTable.USM.pfnFree(
          Context, (void *)PrivateShadowOffset));
      PrivateShadowOffset = 0;
    }

    if (PrivateBasePtr != 0) {
      UR_CALL(getContext()->urDdiTable.USM.pfnFree(Context,
                                                   (void *)PrivateBasePtr));
      PrivateBasePtr = 0;
    }

    if (LocalShadowOffset != 0) {
      UR_CALL(getContext()->urDdiTable.USM.pfnFree(Context,
                                                   (void *)LocalShadowOffset));
      LocalShadowOffset = 0;
    }
    getContext()->urDdiTable.Context.pfnRelease(Context);
    return Result;
  }();
  return Result;
}

ur_result_t MsanShadowMemoryGPU::EnqueueVirtualMemMap(
    uptr VirtualBegin, uptr VirtualEnd,
    std::vector<ur_event_handle_t> &EventWaitList,
    ur_event_handle_t *OutEvent) {
  const size_t PageSize = GetShadowPageSize(Context, Device);
  // Make sure [Ptr, Ptr + Size] is mapped to physical memory
  for (auto MappedPtr = RoundDownTo(VirtualBegin, PageSize);
       MappedPtr <= VirtualEnd; MappedPtr += PageSize) {
    std::scoped_lock<ur_mutex> Guard(VirtualMemMapsMutex);
    if (VirtualMemMaps.find(MappedPtr) == VirtualMemMaps.end()) {
      ur_physical_mem_handle_t PhysicalMem{};
      auto URes = getContext()->urDdiTable.PhysicalMem.pfnCreate(
          Context, Device, PageSize, nullptr, &PhysicalMem);
      if (URes != UR_RESULT_SUCCESS) {
        UR_LOG_L(getContext()->logger, ERR, "urPhysicalMemCreate(): {}", URes);
        return URes;
      }

      URes = getContext()->urDdiTable.VirtualMem.pfnMap(
          Context, (void *)MappedPtr, PageSize, PhysicalMem, 0,
          UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE);
      if (URes != UR_RESULT_SUCCESS) {
        UR_LOG_L(getContext()->logger, ERR, "urVirtualMemMap({}, {}): {}",
                 (void *)MappedPtr, PageSize, URes);
        return URes;
      }

      UR_LOG_L(getContext()->logger, DEBUG, "urVirtualMemMap: {} ~ {}",
               (void *)MappedPtr, (void *)(MappedPtr + PageSize - 1));

      EventWaitList.clear();
      if (OutEvent) {
        EventWaitList.push_back(*OutEvent);
      }

      VirtualMemMaps[MappedPtr].first = PhysicalMem;
    }
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::EnqueuePoisonShadow(
    ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
    uint32_t NumEvents, const ur_event_handle_t *EventWaitList,
    ur_event_handle_t *OutEvent) {
  return EnqueuePoisonShadowWithOrigin(Queue, Ptr, Size, Value, nullptr,
                                       NumEvents, EventWaitList, OutEvent);
}

ur_result_t MsanShadowMemoryGPU::EnqueuePoisonShadowWithOrigin(
    ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
    const uint32_t *Origin, uint32_t NumEvents,
    const ur_event_handle_t *EventWaitList, ur_event_handle_t *OutEvent) {
  if (Size == 0) {
    if (OutEvent) {
      UR_CALL(getContext()->urDdiTable.Enqueue.pfnEventsWait(
          Queue, NumEvents, EventWaitList, OutEvent));
    }
    return UR_RESULT_SUCCESS;
  }

  UR_CALL(CheckShadowRange(Ptr, Size));

  std::vector<ur_event_handle_t> Events(EventWaitList,
                                        EventWaitList + NumEvents);
  {
    uptr ShadowBegin = MemToShadow(Ptr);
    uptr ShadowEnd = MemToShadow(Ptr + Size - 1);
    assert(ShadowBegin <= ShadowEnd);

    UR_CALL(EnqueueVirtualMemMap(ShadowBegin, ShadowEnd, Events, OutEvent));

    UR_LOG_L(getContext()->logger, DEBUG,
             "EnqueuePoisonShadow(addr={}, size={}, value={})",
             (void *)ShadowBegin, ShadowEnd - ShadowBegin + 1,
             (void *)(size_t)*Value);

    UR_CALL(EnqueueUSMSet(Queue, (void *)ShadowBegin, Value,
                          ShadowEnd - ShadowBegin + 1, Events.size(),
                          Events.data(), OutEvent));
  }

  {
    uptr OriginBegin = MemToOrigin(Ptr);
    uptr OriginEnd = MemToOrigin(Ptr + Size - 1) + sizeof(*Origin) - 1;
    UR_CALL(EnqueueVirtualMemMap(OriginBegin, OriginEnd, Events, OutEvent));

    if (Origin && *Origin != 0) {
      UR_LOG_L(getContext()->logger, DEBUG,
               "EnqueuePoisonOrigin(addr={}, size={}, value={})",
               (void *)OriginBegin, OriginEnd - OriginBegin + 1,
               (void *)(uptr)*Origin);

      UR_CALL(getContext()->urDdiTable.Enqueue.pfnUSMFill(
          Queue, (void *)OriginBegin, sizeof(*Origin), Origin,
          OriginEnd - OriginBegin + 1, NumEvents, EventWaitList, OutEvent));
    }
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t
MsanShadowMemoryGPU::ReleaseShadow(std::shared_ptr<MsanAllocInfo> AI) {
  if (AI->AllocSize == 0) {
    return UR_RESULT_SUCCESS;
  }
  // The end of the memory may fold to the start of a shadow window
  uptr ShadowBegin = MemToShadow(AI->AllocBegin);
  uptr ShadowEnd = MemToShadow(AI->AllocBegin + AI->AllocSize - 1);
  assert(ShadowBegin <= ShadowEnd);

  static const size_t PageSize = GetShadowPageSize(Context, Device);

  for (auto MappedPtr = RoundDownTo(ShadowBegin, PageSize);
       MappedPtr <= ShadowEnd; MappedPtr += PageSize) {
    std::scoped_lock<ur_mutex> Guard(VirtualMemMapsMutex);
    if (VirtualMemMaps.find(MappedPtr) == VirtualMemMaps.end()) {
      continue;
    }
    VirtualMemMaps[MappedPtr].second.erase(AI);
    if (VirtualMemMaps[MappedPtr].second.empty()) {
      UR_CALL(getContext()->urDdiTable.VirtualMem.pfnUnmap(
          Context, (void *)MappedPtr, PageSize));
      UR_CALL(getContext()->urDdiTable.PhysicalMem.pfnRelease(
          VirtualMemMaps[MappedPtr].first));
      UR_LOG_L(getContext()->logger, DEBUG, "urVirtualMemUnmap: {} ~ {}",
               (void *)MappedPtr, (void *)(MappedPtr + PageSize - 1));
    }
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::AllocLocalShadow(ur_queue_handle_t Queue,
                                                  uint32_t NumWG, uptr &Begin,
                                                  uptr &End) {
  // The device indexes the local shadow with a stride of the local window (see
  // MsanRuntimeData::LocalWindowSize), so allocate with the same stride.
  const size_t RequiredShadowSize =
      std::min(NumWG, MSAN_MAX_WG_LOCAL) * (size_t)LocalWindowSize;
  static size_t LastAllocedSize = 0;
  if (RequiredShadowSize > LastAllocedSize) {
    auto ContextInfo = getMsanInterceptor()->getContextInfo(Context);
    if (LocalShadowOffset) {
      UR_CALL(getContext()->urDdiTable.USM.pfnFree(Context,
                                                   (void *)LocalShadowOffset));
      LocalShadowOffset = 0;
      LastAllocedSize = 0;
    }

    UR_CALL(SafeAllocate(Context, Device, RequiredShadowSize, nullptr, nullptr,
                         AllocType::DEVICE_USM, (void **)&LocalShadowOffset));

    // Initialize shadow memory
    ur_result_t URes =
        EnqueueUSMSetZero(Queue, (void *)LocalShadowOffset, RequiredShadowSize);
    if (URes != UR_RESULT_SUCCESS) {
      UR_CALL(getContext()->urDdiTable.USM.pfnFree(Context,
                                                   (void *)LocalShadowOffset));
      LocalShadowOffset = 0;
      LastAllocedSize = 0;

      return URes;
    }

    LastAllocedSize = RequiredShadowSize;
  }

  Begin = LocalShadowOffset;
  End = LocalShadowOffset + RequiredShadowSize - 1;
  return UR_RESULT_SUCCESS;
}

ur_result_t MsanShadowMemoryGPU::AllocPrivateShadow(ur_queue_handle_t Queue,
                                                    uint32_t NumSG, uptr *&Base,
                                                    uptr &Begin, uptr &End) {
  // Trying to allocate private base array and private shadow, and any one of
  // them fail to allocate would be a failure
  static size_t LastPrivateBaseAllocedSize = 0;
  static size_t LastPrivateShadowAllocedSize = 0;

  NumSG = std::min(NumSG, MSAN_MAX_SG_PRIVATE);

  try {
    const size_t NewPrivateBaseSize = NumSG * sizeof(uptr);
    if (NewPrivateBaseSize > LastPrivateBaseAllocedSize) {
      if (PrivateBasePtr) {
        UR_CALL_THROWS(getContext()->urDdiTable.USM.pfnFree(
            Context, (void *)PrivateBasePtr));
        PrivateBasePtr = 0;
        LastPrivateBaseAllocedSize = 0;
      }

      ur_usm_desc_t PrivateBaseProps{UR_STRUCTURE_TYPE_USM_DESC, nullptr,
                                     UR_USM_ADVICE_FLAG_DEFAULT, sizeof(uptr)};
      UR_CALL_THROWS(SafeAllocate(
          Context, Device, NewPrivateBaseSize, &PrivateBaseProps, nullptr,
          AllocType::DEVICE_USM, (void **)&PrivateBasePtr));

      // No need to clean the shadow base, their should be set by work item on
      // launch

      // FIXME: we should add private base to statistic
      LastPrivateBaseAllocedSize = NewPrivateBaseSize;
    }

    const size_t NewPrivateShadowSize = NumSG * MSAN_PRIVATE_SIZE;
    if (NewPrivateShadowSize > LastPrivateShadowAllocedSize) {

      if (PrivateShadowOffset) {
        UR_CALL_THROWS(getContext()->urDdiTable.USM.pfnFree(
            Context, (void *)PrivateShadowOffset));
        PrivateShadowOffset = 0;
        LastPrivateShadowAllocedSize = 0;
      }

      UR_CALL_THROWS(SafeAllocate(Context, Device, NewPrivateShadowSize,
                                  nullptr, nullptr, AllocType::DEVICE_USM,
                                  (void **)&PrivateShadowOffset));
      LastPrivateShadowAllocedSize = NewPrivateShadowSize;
      UR_CALL_THROWS(EnqueueUSMSetZero(Queue, (void *)PrivateShadowOffset,
                                       NewPrivateShadowSize));
    }

    Base = (uptr *)PrivateBasePtr;
    Begin = PrivateShadowOffset;
    End = PrivateShadowOffset + NewPrivateShadowSize - 1;

  } catch (ur_result_t &UrRes) {
    assert(UrRes != UR_RESULT_SUCCESS);

    if (PrivateBasePtr) {
      UR_CALL_NOCHECK(getContext()->urDdiTable.USM.pfnFree(
          Context, (void *)PrivateBasePtr));
      PrivateBasePtr = 0;
      LastPrivateBaseAllocedSize = 0;
    }

    if (PrivateShadowOffset) {
      UR_CALL_NOCHECK(getContext()->urDdiTable.USM.pfnFree(
          Context, (void *)PrivateShadowOffset));
      PrivateShadowOffset = 0;
      LastPrivateShadowAllocedSize = 0;
    }

    return UrRes;
  }

  return UR_RESULT_SUCCESS;
}

uptr MsanShadowMemoryPVC::MemToShadow(uptr Ptr) {
  if (MsanShadowMemoryPVC::IsDeviceUSM(Ptr)) {
    return Ptr - 0x5000'0000'0000ULL;
  }
  // host/shared USM
  return (Ptr & 0xfff'ffff'ffffULL) + ((Ptr & 0x8000'0000'0000ULL) >> 3) +
         ShadowBegin;
}

uptr MsanShadowMemoryPVC::MemToOrigin(uptr Ptr) {
  uptr AlignedPtr = RoundDownTo(Ptr, MSAN_ORIGIN_GRANULARITY);
  if (MsanShadowMemoryPVC::IsDeviceUSM(AlignedPtr)) {
    return AlignedPtr - 0xA000'0000'0000ULL;
  }
  // host/shared USM
  return (AlignedPtr & 0xfff'ffff'ffffULL) +
         ((AlignedPtr & 0x8000'0000'0000ULL) >> 3) + ShadowBegin +
         0x2000'0000'0000ULL;
}

uptr MsanShadowMemoryDG2::MemToShadow(uptr Ptr) {
  return MsanDG2MemToShadow(GlobalShadow.HostShadow, GlobalShadow.DeviceShadow,
                            GlobalShadow.HostBias, Ptr);
}

uptr MsanShadowMemoryDG2::MemToOrigin(uptr Ptr) {
  return MsanDG2MemToOrigin(GlobalShadow.HostOrigin, GlobalShadow.DeviceOrigin,
                            GlobalShadow.HostBias, Ptr);
}

ur_result_t MsanShadowMemoryDG2::ReserveShadow() {
  constexpr uptr D = MSAN_DG2_DEVICE_WINDOW_SIZE;
  uptr Begin = 0;
  if (Reserve(2 * D, nullptr, Begin, /*MayFail=*/true) == UR_RESULT_SUCCESS) {
    GlobalShadow.DeviceShadow = Begin;
    GlobalShadow.DeviceOrigin = Begin + D;
  } else {
    UR_CALL(Reserve(D, nullptr, GlobalShadow.DeviceShadow));
    UR_CALL(Reserve(D, nullptr, GlobalShadow.DeviceOrigin));
  }
  UR_CALL(MsanShadowMemoryGPU::ReserveShadow());
  return SetupHostWindows(ShadowBegin, ShadowBegin + MSAN_HOST_WINDOW_SIZE);
}

ur_result_t MsanShadowMemoryDG2::CheckShadowRange(uptr Ptr, uptr Size) {
  // Only the range itself is checked: it must be in the VA range of its kind,
  // and its shadow must be contiguous and not shared with other memory, see
  // MsanDG2MemToShadow()
  constexpr uptr D = MSAN_DG2_DEVICE_WINDOW_SIZE;
  constexpr uptr DeviceUSMBegin = 0xffff'8000'0000'0000ULL;
  constexpr uptr HostUSMEnd = 0x8000'0000'0000ULL;

  if (Size == 0) {
    return UR_RESULT_SUCCESS;
  }

  const char *Reason = nullptr;
  if (MsanDG2IsDeviceUSM(Ptr)) {
    if (Ptr < DeviceUSMBegin) {
      Reason = "device USM is below 0xffff800000000000";
    } else if (Size > D) {
      Reason = "range is larger than 16TB";
    } else if ((Ptr & (D - 1)) > D - Size) {
      Reason = "range crosses a 16TB fold boundary";
    }
  } else if (Size > HostUSMEnd || Ptr > HostUSMEnd - Size) {
    Reason = "host/shared USM is beyond 47 bits";
  } else {
    Reason = CheckHostRange(Ptr, Size);
  }

  if (Reason) {
    UR_LOG_L(getContext()->logger, ERR,
             "Memory {} - {} is not covered by the shadow memory layout: {}",
             (void *)Ptr, (void *)(Ptr + Size), Reason);
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  return UR_RESULT_SUCCESS;
}

} // namespace msan
} // namespace ur_sanitizer_layer
