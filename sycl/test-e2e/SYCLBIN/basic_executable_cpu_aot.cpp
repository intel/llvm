// REQUIRES: aspect-usm_device_allocations, opencl-aot, cpu, opencl-cpu-rt, target-spir

// The CPU AOT image is stored as a SPIR-V IR module when no --offload-arch is
// given, so loading it fails with UR_RESULT_ERROR_INVALID_BINARY.
// XFAIL: run-mode
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/24239

// -- Basic test for compiling and loading a SYCLBIN kernel_bundle in executable
// -- state using only the AOT target for the CPU (spir64_x86_64).

// RUN: %clangxx --offload-new-driver -fsyclbin=executable -fsycl-targets=spir64_x86_64 %S/Inputs/basic_kernel.cpp -o %t.syclbin
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out %t.syclbin

#define SYCLBIN_EXECUTABLE_STATE

#include "Inputs/basic.hpp"
