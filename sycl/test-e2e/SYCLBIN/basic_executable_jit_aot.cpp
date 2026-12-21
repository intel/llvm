// REQUIRES: aspect-usm_device_allocations, ocloc, gpu, target-spir

// -- Basic test for compiling and loading a SYCLBIN kernel_bundle in executable
// -- state with both a JIT (spir64) image and AOT image(s) for the Intel GPU(s)
// -- under test.

// RUN: %clangxx --offload-new-driver -fsyclbin=executable -fsycl-targets=spir64,%{gpu_aot_target} %S/Inputs/basic_kernel.cpp -o %t.syclbin
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out %t.syclbin

#define SYCLBIN_EXECUTABLE_STATE

#include "Inputs/basic.hpp"
