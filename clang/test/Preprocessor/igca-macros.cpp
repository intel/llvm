/// Check that IGCA target macros are predefined correctly during device
/// compilation if an IGCA target was provided through -target-cpu.

/// Core feature set:
// RUN: %clang_cc1 %s -fsycl-is-device -target-cpu igca_20 -E -dM \
// RUN:   | FileCheck %s --check-prefix=CORE --implicit-check-not=__OFFLOAD_ARCH_IGCA
// CORE: #define __OFFLOAD_ARCH_IGCA__ 20

/// Compute / render feature sets:
// RUN: %clang_cc1 %s -fsycl-is-device -target-cpu igca_20c -E -dM \
// RUN:   | FileCheck %s --check-prefix=COMPUTE --implicit-check-not=__OFFLOAD_ARCH_IGCA
// COMPUTE-DAG: #define __OFFLOAD_ARCH_IGCA__ 20
// COMPUTE-DAG: #define __OFFLOAD_ARCH_IGCA_COMPUTE__ 20

// RUN: %clang_cc1 %s -fsycl-is-device -target-cpu igca_15r -E -dM \
// RUN:   | FileCheck %s --check-prefix=RENDER --implicit-check-not=__OFFLOAD_ARCH_IGCA
// RENDER-DAG: #define __OFFLOAD_ARCH_IGCA__ 15
// RENDER-DAG: #define __OFFLOAD_ARCH_IGCA_RENDER__ 15

/// Compute-exact / render-exact:
// RUN: %clang_cc1 %s -fsycl-is-device -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=COMPUTE-EXACT --implicit-check-not=__OFFLOAD_ARCH_IGCA
// COMPUTE-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA__ 20
// COMPUTE-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA_COMPUTE__ 20
// COMPUTE-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA_COMPUTE_EXACT__ 20

// RUN: %clang_cc1 %s -fsycl-is-device -target-cpu igca_15ra -E -dM \
// RUN:   | FileCheck %s --check-prefix=RENDER-EXACT --implicit-check-not=__OFFLOAD_ARCH_IGCA
// RENDER-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA__ 15
// RENDER-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA_RENDER__ 15
// RENDER-EXACT-DAG: #define __OFFLOAD_ARCH_IGCA_RENDER_EXACT__ 15

/// Check Intel triples:
// RUN: %clang_cc1 %s -triple spirv64-intel -fsycl-is-device -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=COMPUTE-EXACT --implicit-check-not=__OFFLOAD_ARCH_IGCA

/// Check spir64:
// RUN: %clang_cc1 %s -triple spir64-unknown-unknown -fsycl-is-device -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=COMPUTE-EXACT --implicit-check-not=__OFFLOAD_ARCH_IGCA

/// The driver passes --offload-arch on to the SYCL device compilation as the
/// target CPU, so the macros are defined there too:
// RUN: %clang --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:   -fsycl-device-only -fno-sycl-use-header --no-offloadlib \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_20c \
// RUN:   -E -dM %s \
// RUN:   | FileCheck %s --check-prefix=COMPUTE --implicit-check-not=__OFFLOAD_ARCH_IGCA

/// No IGCA macros should be defined without an IGCA target:
// RUN: %clang_cc1 %s -fsycl-is-device -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_IGCA
/// IGCA macros should only be defined during device compilation:
// RUN: %clang_cc1 %s -triple spirv64-unknown-unknown -target-cpu igca_20ca -E -dM \
// RUN:   | FileCheck %s --check-prefix=NONE --implicit-check-not=__OFFLOAD_ARCH_IGCA
// NONE: #define __STDC__ 1

/// Reject unknown IGCA targets:
// RUN: not %clang_cc1 %s -fsycl-is-device -target-cpu igca_42 -E -dM 2>&1 \
// RUN:   | FileCheck %s --check-prefix=INVALID
// INVALID: error: unknown target CPU 'igca_42'

/// IGCA does not account for CPU offload:
// RUN: not %clang_cc1 %s -fsycl-is-device -triple spir64_x86_64-unknown-unknown \
// RUN:   -target-cpu igca_20 -E -dM 2>&1 | FileCheck %s --check-prefix=REJECT-CPU
// RUN: not %clang_cc1 %s -fsycl-is-device -triple native_cpu \
// RUN:   -target-cpu igca_20 -E -dM 2>&1 | FileCheck %s --check-prefix=REJECT-CPU
/// spir64_gen is compiled for a specific GPU, not for an IGCA target:
// RUN: not %clang_cc1 %s -fsycl-is-device -triple spir64_gen-unknown-unknown \
// RUN:   -target-cpu igca_20 -E -dM 2>&1 | FileCheck %s --check-prefix=REJECT-CPU
// REJECT-CPU: error: unknown target CPU 'igca_20'
