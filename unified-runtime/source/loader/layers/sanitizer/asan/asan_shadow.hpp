/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file asan_shadow.hpp
 *
 */

#pragma once

#include "sanitizer_common/sanitizer_common.hpp"
#include "sanitizer_common/sanitizer_libdevice.hpp"
#include "ur_sanitizer_layer.hpp"

namespace ur_sanitizer_layer {
namespace asan {

struct ShadowMemory {
  ShadowMemory(ur_device_handle_t Device) : Device(Device) {
    [[maybe_unused]] ur_result_t URes =
        getContext()->urDdiTable.Device.pfnRetain(Device);
    assert(URes == UR_RESULT_SUCCESS);

    // Create the internal context used for managing the shadow memory
    URes = getContext()->urDdiTable.Context.pfnCreate(1, &Device, nullptr,
                                                      &Context);
    assert(URes == UR_RESULT_SUCCESS);
  }

  virtual ~ShadowMemory() {
    [[maybe_unused]] ur_result_t URes =
        getContext()->urDdiTable.Context.pfnRelease(Context);
    assert(URes == UR_RESULT_SUCCESS);

    URes = getContext()->urDdiTable.Device.pfnRelease(Device);
    assert(URes == UR_RESULT_SUCCESS);
  }

  virtual ur_result_t Setup() = 0;

  virtual ur_result_t Destory() = 0;

  virtual uptr MemToShadow(uptr Ptr) = 0;

  virtual ur_result_t EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr,
                                          uptr Size, const int8_t *Value) = 0;

  virtual size_t GetShadowSize() = 0;

  virtual ur_result_t AllocLocalShadow(ur_queue_handle_t Queue, uint32_t NumWG,
                                       uptr &Begin, uptr &End) = 0;

  virtual ur_result_t AllocPrivateShadow(ur_queue_handle_t Queue,
                                         uint32_t NumSG, uptr *&Base,
                                         uptr &Begin, uptr &End) = 0;

  ur_context_handle_t Context{};

  ur_device_handle_t Device{};

  uptr ShadowBegin = 0;
  uptr ShadowEnd = 0;

  uptr ShadowLowerBound = 0xffff'ffff'ffff'ffff;
  uptr ShadowUpperBound = 0;

  // See AsanRuntimeData::LocalWindowSize. Unused on CPU, where local memory
  // is shadowed like global memory.
  uint32_t LocalWindowSize = 0;
};

struct ShadowMemoryCPU final : public ShadowMemory {
  ShadowMemoryCPU(ur_device_handle_t Device) : ShadowMemory(Device) {}

  ur_result_t Setup() override;

  ur_result_t Destory() override;

  uptr MemToShadow(uptr Ptr) override;

  ur_result_t EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr, uptr Size,
                                  const int8_t *Value) override;

  size_t GetShadowSize() override { return 0x80000000000ULL; }

  ur_result_t AllocLocalShadow(ur_queue_handle_t, uint32_t, uptr &Begin,
                               uptr &End) override {
    Begin = ShadowBegin;
    End = ShadowEnd;
    return UR_RESULT_SUCCESS;
  }

  ur_result_t AllocPrivateShadow(ur_queue_handle_t, uint32_t, uptr *&,
                                 uptr &Begin, uptr &End) override {
    Begin = ShadowBegin;
    End = ShadowEnd;
    return UR_RESULT_SUCCESS;
  }
};

struct ShadowMemoryGPU : public ShadowMemory {
  ShadowMemoryGPU(ur_device_handle_t Device) : ShadowMemory(Device) {}

  ur_result_t Setup() override;

  ur_result_t Destory() override;
  ur_result_t EnqueuePoisonShadow(ur_queue_handle_t Queue, uptr Ptr, uptr Size,
                                  const int8_t *Value) override final;

  ur_result_t AllocLocalShadow(ur_queue_handle_t Queue, uint32_t NumWG,
                               uptr &Begin, uptr &End) override final;

  ur_result_t AllocPrivateShadow(ur_queue_handle_t Queue, uint32_t NumSG,
                                 uptr *&Base, uptr &Begin,
                                 uptr &End) override final;

  // The pStart hint passed to urVirtualMemReserve when reserving shadow
  // memory. 0 means no hint, and the driver picks the address.
  virtual uptr GetStartAddress() { return 0; }

  ur_mutex VirtualMemMapsMutex;

  std::unordered_map<uptr, ur_physical_mem_handle_t> VirtualMemMaps;

  // Granularity of VirtualMemMaps. Queried in Setup(), as it can't be queried
  // on teardown if the Level Zero loader is already torn down.
  size_t PageSize = 0;

  uptr LocalShadowOffset = 0;

  uptr PrivateShadowOffset = 0;
  uptr PrivateBasePtr = 0;
};

/// Shadow Memory layout of GPU PVC device
///
/// USM Allocation Range (56 bits)
///   Host   USM : 0x0000_0000_0000_0000 ~ 0x00ff_ffff_ffff_ffff
///   Shared USM : 0x0000_0000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Device USM : 0xff00_0000_0000_0000 ~ 0xff00_ffff_ffff_ffff
///
/// USM Allocation Range (AllocateHostAllocationsInHeapExtendedHost=0)
///   Host   USM : 0x0000_0000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Shared USM : 0x0000_0000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Device USM : 0xff00_0000_0000_0000 ~ 0xff00_ffff_ffff_ffff
///
/// Shadow Memory Mapping (SHADOW_SCALE=4,
/// AllocateHostAllocationsInHeapExtendedHost=0)
///   Host/Shared USM : 0x0              ~ 0x07ff_ffff_ffff
///   Device USM      : 0x0800_0000_0000 ~ 0x17ff_ffff_ffff
///
struct ShadowMemoryPVC final : public ShadowMemoryGPU {
  ShadowMemoryPVC(ur_device_handle_t Device) : ShadowMemoryGPU(Device) {}

  uptr MemToShadow(uptr Ptr) override;

  size_t GetShadowSize() override { return 0x180000000000ULL; }

  // To reserve very large amount of GPU virtual memory, the pStart param
  // should be beyond the SVM range, so that GFX driver will automatically
  // switch to reservation on the GPU heap.
  uptr GetStartAddress() override { return 0x100'0000'0000'0000ULL; }
};

/// Shadow Memory layout of GPU DG2 device
///
/// USM Allocation Range (48 bits)
///   Host/Shared USM : 0x0000_0000_0000_0000 ~ 0x0000_7fff_ffff_ffff
///   Device      USM : 0xffff_8000_0000_0000 ~ 0xffff_ffff_ffff_ffff
///
/// Shadow Memory Mapping (SHADOW_SCALE=4)
///   Host/Shared USM : 0x0              ~ 0x07ff_ffff_ffff
///   Device      USM : 0x0800_0000_0000 ~ 0x0fff_ffff_ffff
///
struct ShadowMemoryDG2 final : public ShadowMemoryGPU {
  ShadowMemoryDG2(ur_device_handle_t Device) : ShadowMemoryGPU(Device) {}

  uptr MemToShadow(uptr Ptr) override;

  size_t GetShadowSize() override { return 0x100000000000ULL; }
};

std::shared_ptr<ShadowMemory> CreateShadowMemory(ur_device_handle_t Device,
                                                 DeviceType Type);

} // namespace asan
} // namespace ur_sanitizer_layer
