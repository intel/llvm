// REQUIRES: aspect-usm_device_allocations, ocloc, gpu, target-spir

// -- Test for using a kernel from a SYCLBIN with a dead argument using only the
// -- AOT target(s) for the Intel GPU(s) under test.

// RUN: %clangxx --offload-new-driver -fsyclbin=executable -fsycl-targets=%{gpu_aot_target} %S/Inputs/dae_kernel.cpp -o %t.syclbin
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out %t.syclbin

#define SYCLBIN_EXECUTABLE_STATE

#include "Inputs/dae.hpp"
