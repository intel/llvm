// REQUIRES: aspect-usm_device_allocations, ocloc, gpu, target-spir

// -- Test for using device globals in SYCLBIN with both a JIT (spir64) image
// -- and AOT image(s) for the Intel GPU(s) under test. The device global
// -- address returned must belong to the image whose kernels run.

// UNSUPPORTED: opencl && gpu
// UNSUPPORTED-TRACKER: GSD-4287

// RUN: %clangxx --offload-new-driver -fsyclbin=executable -fsycl-targets=spir64,%{gpu_aot_target} %S/Inputs/dg_kernel.cpp -o %t.syclbin
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out %t.syclbin

#define SYCLBIN_EXECUTABLE_STATE

#include "Inputs/dg.hpp"
