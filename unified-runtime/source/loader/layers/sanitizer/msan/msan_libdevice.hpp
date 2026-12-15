/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file msan_libdevice.hpp
 *
 */

#pragma once

#include "sanitizer_common/sanitizer_libdevice.hpp"
#include <cstddef>

#if !defined(__SPIR__) && !defined(__SPIRV__)
namespace ur_sanitizer_layer {
#endif // !__SPIR__ && !__SPIRV__

constexpr unsigned MSAN_ORIGIN_GRANULARITY = 4U;

constexpr uint32_t MSAN_MAX_WG_LOCAL = 1024;

constexpr uint32_t MSAN_MAX_SG_PRIVATE = 32;

struct MsanErrorReport {
  int Flag = 0;

  char File[256 + 1] = {};
  char Func[256 + 1] = {};

  int32_t Line = 0;

  uint64_t GID0 = 0;
  uint64_t GID1 = 0;
  uint64_t GID2 = 0;

  uint64_t LID0 = 0;
  uint64_t LID1 = 0;
  uint64_t LID2 = 0;

  uint32_t AccessSize = 0;
  ErrorType ErrorTy = ErrorType::UNKNOWN;
  uint32_t Origin;
};

struct MsanLocalArgsInfo {
  uint64_t Size = 0;
};

// Global shadow memory mapping of GPUs, shared by the host and the device. See
// MsanShadowMemoryGPU in msan_shadow.hpp for the layout.
struct MsanGlobalShadow {
  // Windows of host/shared USM, see MsanHostMemToShadow()
  uintptr_t HostShadow = 0;
  uintptr_t HostOrigin = 0;
  uintptr_t HostBias = 0;

  // Windows of device USM on DG2-type GPUs, see MsanDG2MemToShadow()
  uintptr_t DeviceShadow = 0;
  uintptr_t DeviceOrigin = 0;
};

struct MsanRuntimeData {
  uintptr_t GlobalShadowOffset = 0;
  uintptr_t GlobalShadowOffsetEnd = 0;
  MsanGlobalShadow GlobalShadow;

  uintptr_t LocalShadowOffset = 0;
  uintptr_t LocalShadowOffsetEnd = 0;
  // Size of the local memory window shadowed for each work-group: the device's
  // local memory size rounded up to a power of two.
  uint32_t LocalWindowSize = 0;

  uintptr_t *PrivateBase = nullptr;
  uintptr_t PrivateShadowOffset = 0;
  uintptr_t PrivateShadowOffsetEnd = 0;

  uintptr_t CleanShadow = 0;

  DeviceType DeviceTy = DeviceType::UNKNOWN;
  uint32_t Debug = 0;
  uint32_t IsRecover = 0;

  MsanLocalArgsInfo *LocalArgs = nullptr; // Ordered by ArgIndex
  uint32_t NumLocalArgs = 0;

  MsanErrorReport Report;
};

// Based on the observation, only the last 24 bits of the address of the private
// variable have changed
constexpr std::size_t MSAN_PRIVATE_SIZE = 0xffffffULL + 1;

// Host/shared USM is folded relative to an anchor, which maps to the middle of
// its window: HostBias = MSAN_HOST_WINDOW_SIZE / 2 - Anchor
constexpr uintptr_t MSAN_HOST_WINDOW_SIZE = 1ULL << 41;

inline uintptr_t MsanHostMemToShadow(uintptr_t Base, uintptr_t Bias,
                                     uintptr_t Addr) {
  return Base + ((Addr + Bias) & (MSAN_HOST_WINDOW_SIZE - 1));
}

// Device USM on DG2-type GPUs is folded by its low bits
constexpr uintptr_t MSAN_DG2_DEVICE_WINDOW_SIZE = 1ULL << 44;

inline bool MsanDG2IsDeviceUSM(uintptr_t Addr) { return (Addr >> 48) != 0; }

// Maps Addr into the window at DeviceBase if it is device USM, or into the
// window at HostBase if it is host/shared USM
inline uintptr_t MsanDG2MemToShadow(uintptr_t HostBase, uintptr_t DeviceBase,
                                    uintptr_t HostBias, uintptr_t Addr) {
  return MsanDG2IsDeviceUSM(Addr)
             ? DeviceBase + (Addr & (MSAN_DG2_DEVICE_WINDOW_SIZE - 1))
             : MsanHostMemToShadow(HostBase, HostBias, Addr);
}

inline uintptr_t MsanDG2MemToOrigin(uintptr_t HostBase, uintptr_t DeviceBase,
                                    uintptr_t HostBias, uintptr_t Addr) {
  const uintptr_t AlignedAddr =
      Addr & ~(uintptr_t)(MSAN_ORIGIN_GRANULARITY - 1);
  return MsanDG2MemToShadow(HostBase, DeviceBase, HostBias, AlignedAddr);
}

constexpr uint8_t kMemInitializedMagic = 0;
constexpr uint8_t kMemUninitializedMagic = 0xff;

constexpr auto kSPIR_MsanDeviceGlobalMetadataPrefix =
    "__MsanDeviceGlobalMetadata_";
constexpr auto kSPIR_MsanSpirKernelMetadataPrefix = "__MsanKernelMetadata_";

#if !defined(__SPIR__) && !defined(__SPIRV__)
} // namespace ur_sanitizer_layer
#endif // !__SPIR__ && !__SPIRV__
