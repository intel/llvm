//===-- SYCLBackendOptions.h - SYCL backend option mapping -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_FRONTEND_OFFLOADING_SYCLBACKENDOPTIONS_H
#define LLVM_FRONTEND_OFFLOADING_SYCLBACKENDOPTIONS_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/TargetParser/Triple.h"

namespace llvm::offloading {

inline bool supportsBFloat16(StringRef Arch) {
  Arch.consume_front("intel_gpu_");
  return Arch == "cri" || Arch == "35_11_0";
}

/// Option namespace shared by the driver and linker wrapper for SYCL SPIR
/// backends. AOT tools have one namespace for compile and link options; JIT
/// uses separate namespaces. Other targets use clang and need no prefix.
/// \p UseOcloc selects the ocloc namespace for an IGCA target with Intel GPUs,
/// whose triple (spir64) is otherwise a JIT triple. With \p UseOcloc,
/// \p TargetTriple and \p IsLink are not used.
inline StringRef getSYCLBackendOptionPrefix(const Triple &TargetTriple,
                                            bool IsLink,
                                            bool UseOcloc = false) {
  if (UseOcloc)
    return "--ocloc-options=";
  if (TargetTriple.isSPIRAOT())
    return TargetTriple.getSubArch() == Triple::SPIRSubArch_gen
               ? "--ocloc-options="
               : "--opencl-aot-options=";
  if (TargetTriple.isSPIROrSPIRV())
    return IsLink ? "--jit-linker-options=" : "--jit-compiler-options=";
  return {};
}

/// Returns the name that ocloc takes in "-device" for the Intel GPU \p IntelGPU
/// from --offload-arch, e.g. "mtl-u" for "xe-mtl-u" and "12.70.4" for
/// "xe_12.70.4". The driver and the linker wrapper must use the same name,
/// because ocloc matches "-device_options <name>" to a "-device" entry.
/// TODO: Pass the names as given once ocloc accepts "xe-" and "xe_".
inline StringRef getSYCLOclocDeviceName(StringRef IntelGPU) {
  if (!IntelGPU.consume_front("xe-"))
    IntelGPU.consume_front("xe_");
  return IntelGPU;
}

/// Returns true if \p Arg is ocloc's -device option, given as "-device" or
/// "-device=pvc". Other options that start with -device, e.g. -device_options,
/// are not matched.
inline bool isOclocDeviceOption(StringRef Arg) {
  return Arg == "-device" || Arg.starts_with("-device=");
}

// Intel GPU device names with native bfloat16 hardware support.
inline constexpr StringLiteral SYCLGPUArchsWithNativeBF16[] = {
    "pvc",   "acm_g10", "acm_g11", "acm_g12", "bmg_g21", "lnl_m", "ptl_h",
    "ptl_u", "wcl",     "cri",     "nvl_s",   "nvl_u",   "nvl_p"};

/// Whether \p Device, a device name resolved from -fsycl-targets=intel_gpu_*,
/// has native bfloat16 support.
inline bool isSYCLGenDeviceWithNativeBF16(StringRef Device) {
  return is_contained(SYCLGPUArchsWithNativeBF16, Device);
}

/// Whether \p Device, one entry of an ocloc "-device" list, has native
/// bfloat16 support.
inline bool isSYCLOclocDeviceWithNativeBF16(StringRef Device) {
  return Device.starts_with("pvc") || Device.starts_with("ats") ||
         Device.starts_with("acm") || Device.starts_with("dg2") ||
         Device.starts_with("bmg") || Device.starts_with("lnl") ||
         Device.starts_with("ptl") || Device.starts_with("wcl") ||
         Device.starts_with("cri") || Device.starts_with("nvl");
}

/// Whether \p Device, one entry of an ocloc "-device" list, is a PVC device.
/// It can be a device name, a version or a device ID; \p MatchedByDeviceID
/// reports the last form. Ranges and wildcards are not matched. Sources:
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/devices_base.inl
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/devices_additional.inl
inline bool isSYCLPVCDevice(StringRef Device,
                            bool *MatchedByDeviceID = nullptr) {
  static constexpr StringLiteral Names[] = {"pvc-sdv", "pvc"};
  static constexpr StringLiteral Versions[] = {"12.60.1", "12.60.7"};
  static constexpr int DeviceIDs[] = {0x0BD0, 0x0BD5, 0x0BD6, 0x0BD7,
                                      0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB};
  if (MatchedByDeviceID)
    *MatchedByDeviceID = false;
  auto Matches = [&](StringRef S) { return Device.equals_insensitive(S); };
  if (any_of(Names, Matches) || any_of(Versions, Matches))
    return true;
  int ID = 0;
  if (!Device.getAsInteger(0, ID) && is_contained(DeviceIDs, ID)) {
    if (MatchedByDeviceID)
      *MatchedByDeviceID = true;
    return true;
  }
  // Shortened versions, e.g. 12.60.
  return all_of(Device, [](char C) { return isDigit(C) || C == '.'; }) &&
         any_of(Versions, [&](StringRef V) { return V.starts_with(Device); });
}

/// AOT device family that selects a device sanitizer library variant.
enum class SYCLSanitizerAOTFamily { JIT, AOT_CPU, AOT_DG2, AOT_PVC, AOT_CRI };

/// Sanitizer family for \p Device, a device name resolved from
/// -fsycl-targets=intel_gpu_*.
inline SYCLSanitizerAOTFamily
getSYCLSanitizerAOTFamilyForGenDevice(StringRef Device) {
  if (Device == "pvc")
    return SYCLSanitizerAOTFamily::AOT_PVC;
  if (Device == "dg2" || Device.starts_with("acm_g"))
    return SYCLSanitizerAOTFamily::AOT_DG2;
  if (Device == "cri")
    return SYCLSanitizerAOTFamily::AOT_CRI;
  return SYCLSanitizerAOTFamily::JIT;
}

/// Sanitizer family for \p Devices, the value of an ocloc "-device" option.
/// Only a single device selects a device specific library.
inline SYCLSanitizerAOTFamily
getSYCLSanitizerAOTFamilyForOclocDevices(StringRef Devices) {
  if (Devices.empty() || Devices.contains(','))
    return SYCLSanitizerAOTFamily::JIT;
  if (isSYCLPVCDevice(Devices))
    return SYCLSanitizerAOTFamily::AOT_PVC;
  if (Devices == "dg2")
    return SYCLSanitizerAOTFamily::AOT_DG2;
  if (Devices == "cri")
    return SYCLSanitizerAOTFamily::AOT_CRI;
  return SYCLSanitizerAOTFamily::JIT;
}

/// Device sanitizer library for the sanitizer \p Kind ("address", "memory" or
/// "thread"), or an empty string for any other kind.
inline StringRef getSYCLDeviceSanitizerLib(StringRef Kind,
                                           SYCLSanitizerAOTFamily Family) {
  // Only PVC and CPU have AOT msan and tsan libraries; DG2 uses the JIT one.
  // TODO: Use libsycl-tsan-dg2.bc when DG2 AOT support is added.
  struct Libs {
    StringLiteral JIT, CPU, DG2, PVC;
  };
  static constexpr Libs Asan = {"libsycl-asan.bc", "libsycl-asan-cpu.bc",
                                "libsycl-asan-dg2.bc", "libsycl-asan-pvc.bc"};
  static constexpr Libs Msan = {"libsycl-msan.bc", "libsycl-msan-cpu.bc",
                                "libsycl-msan.bc", "libsycl-msan-pvc.bc"};
  static constexpr Libs Tsan = {"libsycl-tsan.bc", "libsycl-tsan-cpu.bc",
                                "libsycl-tsan.bc", "libsycl-tsan-pvc.bc"};
  const Libs *L = Kind == "address"  ? &Asan
                  : Kind == "memory" ? &Msan
                  : Kind == "thread" ? &Tsan
                                     : nullptr;
  if (!L)
    return {};
  switch (Family) {
  case SYCLSanitizerAOTFamily::JIT:
    return L->JIT;
  case SYCLSanitizerAOTFamily::AOT_CPU:
    return L->CPU;
  case SYCLSanitizerAOTFamily::AOT_DG2:
    return L->DG2;
  case SYCLSanitizerAOTFamily::AOT_PVC:
    return L->PVC;
  case SYCLSanitizerAOTFamily::AOT_CRI:
    // CRI has the same shadow memory layout as PVC, so it shares the PVC asan
    // library.
    return Kind == "address" ? L->PVC : L->JIT;
  }
  llvm_unreachable("unhandled SYCLSanitizerAOTFamily");
}

/// Selects the SYCL device libraries of a SPIR/SPIR-V target.
struct SYCLSPIRDeviceLibOptions {
  bool OffloadLib = true;
  bool InstrumentDeviceCode = true;
  bool IsWindowsMSVC = false;
  bool NativeBFloat16 = false;
};

/// SYCL device libraries for the SPIR/SPIR-V \p TargetTriple, other than the
/// device sanitizer, libc and compiler-rt builtins libraries.
inline SmallVector<StringRef, 8>
getSYCLSPIRDeviceLibs(const Triple &TargetTriple,
                      const SYCLSPIRDeviceLibOptions &Opts) {
  SmallVector<StringRef, 8> Libs;
  if (Opts.OffloadLib) {
    Libs.append({"libsycl-crt.bc", "libsycl-cmath.bc"});
    if (Opts.IsWindowsMSVC)
      Libs.push_back("libsycl-msvc-math.bc");
    Libs.push_back("libsycl-imf.bc");
  }
  // ITT annotation libraries are linked whenever device code is instrumented.
  if (Opts.InstrumentDeviceCode)
    Libs.append({"libsycl-itt-user-wrappers.bc",
                 "libsycl-itt-compiler-wrappers.bc", "libsycl-itt-stubs.bc"});
  // JIT targets (no subarch) select the bfloat16 library at runtime.
  if (Opts.OffloadLib && TargetTriple.getSubArch() != Triple::NoSubArch)
    Libs.push_back(Opts.NativeBFloat16 ? "libsycl-native-bfloat16.bc"
                                       : "libsycl-fallback-bfloat16.bc");
  return Libs;
}

} // namespace llvm::offloading

#endif // LLVM_FRONTEND_OFFLOADING_SYCLBACKENDOPTIONS_H
