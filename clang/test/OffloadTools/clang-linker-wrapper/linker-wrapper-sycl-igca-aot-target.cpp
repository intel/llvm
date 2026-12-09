/// SYCL device code for an IGCA target that is compiled ahead of time for the
/// Intel GPUs in its code list is a native Intel GPU binary, so it is
/// registered with the runtime target of spir64_gen rather than spir64.

// REQUIRES: x86-registered-target
// UNSUPPORTED: system-windows

// RUN: mkdir -p %t-ocloc
// RUN: cp %S/Inputs/fake-ocloc/ocloc %t-ocloc/ocloc
// RUN: chmod +x %t-ocloc/ocloc

// RUN: %clang %s -fno-sycl-use-header -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe-mtl-u --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-aot.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --ocloc-path=%t-ocloc --emit-fatbin-only --linker-path=/usr/bin/ld \
// RUN:   -o %t-aot.fatbin %t-aot.o
// RUN: llvm-strings %t-aot.fatbin | FileCheck %s --check-prefix=AOT
// AOT: igca_30r
// AOT: spir64_gen

/// Without an Intel GPU, the IGCA target is kept as SPIR-V for spir64.
// RUN: %clang %s -fno-sycl-use-header -fsycl --offload-new-driver \
// RUN:   --offload-arch=igca_30r --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-jit.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --ocloc-path=%t-ocloc --emit-fatbin-only --linker-path=/usr/bin/ld \
// RUN:   -o %t-jit.fatbin %t-jit.o
// RUN: llvm-strings %t-jit.fatbin | FileCheck %s --check-prefix=JIT
// JIT-NOT: spir64_gen

template <typename KernelName, typename KernelType>
__attribute__((sycl_kernel)) void kernel(const KernelType &F) {
  F();
}

void f() {
  kernel<class TestKernel>([]() {});
}
