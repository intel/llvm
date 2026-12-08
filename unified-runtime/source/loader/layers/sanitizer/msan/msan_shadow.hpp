/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file msan_shadow.hpp
 *
 */

#pragma once

#include "msan_allocator.hpp"
#include "msan_libdevice.hpp"
#include "sanitizer_common/sanitizer_libdevice.hpp"

#include <unordered_set>
#include <utility>
#include <vector>

namespace ur_sanitizer_layer {
namespace msan {

struct MsanShadowMemory {
  MsanShadowMemory(ur_context_handle_t Context, ur_device_handle_t Device)
      : Context(Context), Device(Device) {}

  virtual ~MsanShadowMemory() {}

  virtual ur_result_t Setup() = 0;

  virtual ur_result_t Destory() = 0;

  virtual uptr MemToShadow(uptr Ptr) = 0;
  virtual uptr MemToOrigin(uptr Ptr) = 0;

  virtual ur_result_t
  EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr, uptr Size,
                      const u8 *Value, uint32_t NumEvents = 0,
                      const ur_event_handle_t *EventWaitList = nullptr,
                      ur_event_handle_t *OutEvent = nullptr) = 0;

  virtual ur_result_t EnqueuePoisonShadowWithOrigin(
      ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
      const uint32_t *Origin, uint32_t NumEvents = 0,
      const ur_event_handle_t *EventWaitList = nullptr,
      ur_event_handle_t *OutEvent = nullptr) = 0;

  virtual ur_result_t ReleaseShadow(std::shared_ptr<MsanAllocInfo>) {
    return UR_RESULT_SUCCESS;
  }

  virtual ur_result_t AllocLocalShadow(ur_queue_handle_t Queue, uint32_t NumWG,
                                       uptr &Begin, uptr &End) = 0;

  virtual ur_result_t AllocPrivateShadow(ur_queue_handle_t Queue,
                                         uint32_t NumSG, uptr *&Base,
                                         uptr &Begin, uptr &End) = 0;

  ur_context_handle_t Context{};

  ur_device_handle_t Device{};

  uptr ShadowBegin = 0;

  uptr ShadowEnd = 0;

  // See MsanRuntimeData::LocalWindowSize. Unused on CPU, where local memory
  // is shadowed like global memory.
  uint32_t LocalWindowSize = 0;

  // See MsanRuntimeData::GlobalShadow. Unused on CPU and PVC.
  MsanGlobalShadow GlobalShadow;
};

// clang-format off
/// Shadow Memory layout of CPU device
///
/// 0x000000000000 ~ 0x010000000000 "app-1"
/// 0x010000000000 ~ 0x100000000000 "shadow-2"
/// 0x100000000000 ~ 0x110000000000 "invalid"
/// 0x110000000000 ~ 0x200000000000 "origin-2"
/// 0x200000000000 ~ 0x300000000000 "shadow-3"
/// 0x300000000000 ~ 0x400000000000 "origin-3"
/// 0x400000000000 ~ 0x500000000000 "invalid"
/// 0x500000000000 ~ 0x510000000000 "shadow-1"
/// 0x510000000000 ~ 0x600000000000 "app-2"
/// 0x600000000000 ~ 0x610000000000 "origin-1"
/// 0x610000000000 ~ 0x700000000000 "invalid"
/// 0x700000000000 ~ 0x740000000000 "allocator"
/// 0x740000000000 ~ 0x800000000000 "app-3"
///
// clang-format on
struct MsanShadowMemoryCPU final : public MsanShadowMemory {
  MsanShadowMemoryCPU(ur_context_handle_t Context, ur_device_handle_t Device)
      : MsanShadowMemory(Context, Device) {}

  ur_result_t Setup() override;

  ur_result_t Destory() override;

  uptr MemToShadow(uptr Ptr) override;
  uptr MemToOrigin(uptr Ptr) override;

  ur_result_t
  EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr, uptr Size,
                      const u8 *Value, uint32_t NumEvents = 0,
                      const ur_event_handle_t *EventWaitList = nullptr,
                      ur_event_handle_t *OutEvent = nullptr) override;

  ur_result_t EnqueuePoisonShadowWithOrigin(
      ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
      const uint32_t *Origin, uint32_t NumEvents = 0,
      const ur_event_handle_t *EventWaitList = nullptr,
      ur_event_handle_t *OutEvent = nullptr) override;

  ur_result_t AllocLocalShadow(ur_queue_handle_t, uint32_t, uptr &Begin,
                               uptr &End) override {
    Begin = ShadowBegin;
    End = ShadowEnd;
    return UR_RESULT_SUCCESS;
  }

  ur_result_t AllocPrivateShadow(ur_queue_handle_t, uint32_t, uptr *&,
                                 uptr &Begin, uptr &End) override {
    // This is necessary as msan_rtl use it to check whether detecting private
    // is enabled
    Begin = ShadowBegin;
    End = ShadowEnd;
    return UR_RESULT_SUCCESS;
  }
};

// clang-format off
/// Shadow Memory of host/shared USM on GPUs (DG2-type GPUs for now)
///
/// Shadow Memory Mapping (H = MSAN_HOST_WINDOW_SIZE = 2TB)
///   HostShadow + ((Ptr - Anchor + H / 2) & (H - 1)), origin at HostOrigin + ...
///
///  here,
///    - The anchor is a small host USM allocated right after the reservations of the shadow memory.
///      ASLR moves it together with host/shared USM: the kernel goes on allocating memory from the
///      anchor, mostly downwards, besides filling the holes above it
///    - Each reservation is a whole multiple of H, so that memory beyond a reservation in host VA
///      folds as if the reservation weren't there
///    - Host/shared USM within H / 2 of the anchor, not counting the reservations in between, maps
///      one to one: memory above the anchor to the upper half of the window, memory below it to the
///      lower half. Other memory is rejected, see CheckHostRange()
// clang-format on
struct MsanShadowMemoryGPU : public MsanShadowMemory {
  MsanShadowMemoryGPU(ur_context_handle_t Context, ur_device_handle_t Device)
      : MsanShadowMemory(Context, Device) {}

  ur_result_t Setup() override;

  ur_result_t Destory() override;

  ur_result_t
  EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr, uptr Size,
                      const u8 *Value, uint32_t NumEvents = 0,
                      const ur_event_handle_t *EventWaitList = nullptr,
                      ur_event_handle_t *OutEvent = nullptr) override final;

  ur_result_t EnqueuePoisonShadowWithOrigin(
      ur_queue_handle_t Queue, uptr Ptr, uptr Size, const u8 *Value,
      const uint32_t *Origin, uint32_t NumEvents = 0,
      const ur_event_handle_t *EventWaitList = nullptr,
      ur_event_handle_t *OutEvent = nullptr) override;

  ur_result_t ReleaseShadow(std::shared_ptr<MsanAllocInfo> AI) override final;

  ur_result_t AllocLocalShadow(ur_queue_handle_t Queue, uint32_t NumWG,
                               uptr &Begin, uptr &End) override final;

  ur_result_t AllocPrivateShadow(ur_queue_handle_t Queue, uint32_t NumWG,
                                 uptr *&Base, uptr &Begin,
                                 uptr &End) override final;

  virtual size_t GetShadowSize() = 0;

  virtual uptr GetStartAddress() { return 0; }

  // Checks that [Ptr, Ptr + Size) can be covered by the shadow memory layout
  virtual ur_result_t CheckShadowRange(uptr, uptr) { return UR_RESULT_SUCCESS; }

protected:
  // Reserves the shadow memory, once for all the contexts. By default, it
  // reserves [ShadowBegin, ShadowEnd) of GetShadowSize() at GetStartAddress()
  virtual ur_result_t ReserveShadow();

  ur_result_t Reserve(size_t Size, const void *StartAddress, uptr &Begin,
                      bool MayFail = false);

  // Sets up the windows of host/shared USM, after all the reservations
  ur_result_t SetupHostWindows(uptr Shadow, uptr Origin);

  // Returns why host/shared USM [Ptr, Ptr + Size) can't be covered by the
  // windows of host/shared USM, or nullptr
  const char *CheckHostRange(uptr Ptr, uptr Size) const;

private:
  ur_result_t FreeShadow();

  ur_result_t
  EnqueueVirtualMemMap(uptr VirtualBegin, uptr VirtualEnd,
                       std::vector<ur_event_handle_t> &EventWaitList,
                       ur_event_handle_t *OutEvent);

  std::unordered_map<
      uptr, std::pair<ur_physical_mem_handle_t,
                      std::unordered_set<std::shared_ptr<MsanAllocInfo>>>>
      VirtualMemMaps;
  ur_mutex VirtualMemMapsMutex;

  uptr LocalShadowOffset = 0;
  uptr PrivateShadowOffset = 0;
  uptr PrivateBasePtr = 0;

  // [Begin, End) of the reservations of the shadow memory
  std::vector<std::pair<uptr, uptr>> Reservations;

  uptr Anchor = 0;
};

// clang-format off
/// Shadow Memory layout of GPU PVC device
///
/// USM Allocation Range (56 bits)
///   Host   USM : 0x00ff_f000_0000_0000 ~ 0x00ff_ffff_ffff_ffff
///   Shared USM : 0x0000_7000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Device USM : 0xff00_0000_0000_0000 ~ 0xff00_ffff_ffff_ffff
///
/// Shadow Memory Mapping
///     0xff00_0000_0000_0000 - MSAN_SHADOW_BASE       : "invalid"
///     MSAN_SHADOW_BASE      - MSAN_SHADOW_END1       : "shadow-1" (MSAN_SHADOW_END1 - MSAN_SHADOW_BASE = 0x2000_0000_0000)
///     MSAN_SHADOW_END1      - MSAN_SHADOW_END2       : "origin-1" (MSAN_SHADOW_END1 - MSAN_SHADOW_END2 = 0x2000_0000_0000)
///     (gap)                                          :                                                  (0x1000_0000_0000)
///     MSAN_SHADOW_END3      - MSAN_SHADOW_END4       : "origin-2" (MSAN_SHADOW_END4 - MSAN_SHADOW_END3 = 0x5000_0000_0000)
///     MSAN_SHADOW_END4      - MSAN_SHADOW_END5       : "shadow-2" (MSAN_SHADOW_END5 - MSAN_SHADOW_END4 = 0x5000_0000_0000)
///     MSAN_SHADOW_END5      - 0xff00_ffff_ffff_ffff  : "app"      (MSAN_SHADOW_END5 - MSAN_SHADOW_BASE = 0xF000_0000_0000)
///
///  here,
///    - We assume "invalid" is not usable for user application (by observation)    
///    - "shadow-1" and "origin-1" is use for host/shared USM
///    - "shadow-2" and "origin-2" is used for device USM
///    - "app" is device USM, the size of "app" is less than 0x5000_0000_0000_0000, so that it can be fully mapped to its shadow
///    - "gap" is necessary, so that "app" can be mapped to its shadow
// clang-format on
struct MsanShadowMemoryPVC final : public MsanShadowMemoryGPU {
  MsanShadowMemoryPVC(ur_context_handle_t Context, ur_device_handle_t Device)
      : MsanShadowMemoryGPU(Context, Device) {}

  static bool IsDeviceUSM(uptr Ptr) { return Ptr >> 52 == 0xff0; }

  uptr MemToShadow(uptr Ptr) override;
  uptr MemToOrigin(uptr Ptr) override;

  size_t GetShadowSize() override { return 0xf000'0000'0000ULL; }

  uptr GetStartAddress() override { return 0x100'0000'0000'0000ULL; }
};

// clang-format off
/// Shadow Memory layout of GPU DG2-type devices (DG2, BMG)
///
/// USM Allocation Range (48 bits)
///   Host/Shared USM : 0x0000_0000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Device      USM : 0xffff_8000_0000_0000 ~ 0xffff_ffff_ffff_ffff
///
/// Shadow Memory Mapping (D = MSAN_DG2_DEVICE_WINDOW_SIZE = 16TB, H = MSAN_HOST_WINDOW_SIZE = 2TB)
///   Device      USM : DeviceShadow + (Ptr & (D - 1)), origin at DeviceOrigin + ...
///   Host/Shared USM : the windows of host/shared USM, see MsanShadowMemoryGPU
///
///  here,
///    - The windows are reserved in host VA, as the device heap of a 48-bit GPU is only about 1TB
///      per device on 5-level paging hosts. They are reserved separately, as 64TB in one piece
///      doesn't fit in the host VA of a PIE executable with an unlimited stack:
///        1. the windows of device USM, 2D in one piece if that fits, or D and D
///        2. the windows of host/shared USM, 2H in one piece, [ShadowBegin, ShadowEnd)
///    - 2D in one piece doesn't fit below the mmap base of an unlimited stack, which keeps the
///      windows of device USM out of the VA where host/shared USM is allocated
///    - The host and the device share the mapping, see MsanDG2MemToShadow() in msan_libdevice.hpp
///    - Device USM is folded by its low 44 bits, as the device heap doesn't move: it spans about
///      1TB on 5-level paging hosts and about 42TB at the top of the 48-bit VA on 4-level paging
///      hosts, with allocations at both of its ends
///    - Only one device is supported: on 4-level paging hosts the device heaps of several devices
///      can fold onto the same shadow memory
// clang-format on
struct MsanShadowMemoryDG2 final : public MsanShadowMemoryGPU {
  MsanShadowMemoryDG2(ur_context_handle_t Context, ur_device_handle_t Device)
      : MsanShadowMemoryGPU(Context, Device) {}

  uptr MemToShadow(uptr Ptr) override;
  uptr MemToOrigin(uptr Ptr) override;

  size_t GetShadowSize() override { return 2 * MSAN_HOST_WINDOW_SIZE; }

  ur_result_t CheckShadowRange(uptr Ptr, uptr Size) override;

protected:
  ur_result_t ReserveShadow() override;
};

std::shared_ptr<MsanShadowMemory>
GetMsanShadowMemory(ur_context_handle_t Context, ur_device_handle_t Device,
                    DeviceType Type);

} // namespace msan
} // namespace ur_sanitizer_layer
