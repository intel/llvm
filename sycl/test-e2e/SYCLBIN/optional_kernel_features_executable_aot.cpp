// REQUIRES: aspect-usm_device_allocations, ocloc, gpu, target-spir

// -- Test for compiling and loading a kernel bundle with a SYCLBIN containing
//    the use of optional kernel features using only the AOT target(s) for the
//    Intel GPU(s) under test.

// RUN: %clangxx --offload-new-driver -fsyclbin=executable -fsycl-targets=%{gpu_aot_target} %S/Inputs/optional_kernel_features.cpp -o %t.syclbin
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out %t.syclbin

#define SYCLBIN_EXECUTABLE_STATE

#include "Inputs/optional_kernel_features.hpp"
