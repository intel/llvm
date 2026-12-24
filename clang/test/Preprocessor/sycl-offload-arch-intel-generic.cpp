/// Check that __OFFLOAD_ARCH_INTEL_GENERIC__ is predefined during device
/// compilation when no IGCA target was passed.

/// Defined for SYCL device compilation without -target-cpu:
// RUN: %clang_cc1 %s -fsycl-is-device -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spir-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spir64-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv32-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-intel -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spir64_gen-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=GENERIC --implicit-check-not=__OFFLOAD_ARCH_
// GENERIC: #define __OFFLOAD_ARCH_INTEL_GENERIC__ 1

/// If an IGCA target is selected, don't define generic macros:
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-unknown-unknown \
// RUN:   -target-cpu igca_20 -E -dM \
// RUN:   | FileCheck %s --check-prefix=IGCA --implicit-check-not=__OFFLOAD_ARCH_INTEL_GENERIC__
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-intel \
// RUN:   -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=IGCA --implicit-check-not=__OFFLOAD_ARCH_INTEL_GENERIC__
// RUN: %clang_cc1 %s -fsycl-is-device -triple spir64-unknown-unknown \
// RUN:   -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=IGCA --implicit-check-not=__OFFLOAD_ARCH_INTEL_GENERIC__
// IGCA: #define __OFFLOAD_ARCH_IGCA__ 20

/// Not defined for SPIR-V triples that can't select an offload arch:
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-unknown-chipstar -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-unknown-vulkan1.3 -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple spirv64-amd-amdhsa -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_

/// Not defined for SYCL with non-SPIR/SPIR-V device targets:
// RUN: %clang_cc1 %s -fsycl-is-device -triple amdgcn-amd-amdhsa \
// RUN:   -target-cpu gfx90a -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple nvptx64-nvidia-cuda \
// RUN:   -target-cpu sm_80 -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_

/// Not defined for SYCL host, plain C++, or normal CUDA/HIP device compilation:
// RUN: %clang_cc1 %s -fsycl-is-host -triple x86_64-unknown-linux-gnu -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -triple spirv64-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fcuda-is-device -triple nvptx64-nvidia-cuda -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -x hip -fcuda-is-device -triple amdgcn-amd-amdhsa \
// RUN:   -target-cpu gfx90a -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_

/// IGCA does not account for CPU offload:
// RUN: %clang_cc1 %s -fsycl-is-device -triple spir64_x86_64-unknown-unknown -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_
// RUN: %clang_cc1 %s -fsycl-is-device -triple native_cpu -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_

// NONE: #define __STDC__ 1
