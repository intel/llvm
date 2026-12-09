// IGCA targets compiled ahead of time for Intel GPUs can be mixed with IGCA
// targets kept as SPIR-V. The device images for all targets are combined into
// one module with ocloc concat, and Level Zero selects the sub-module for the
// device: the binary for PVC if there is one, otherwise the SPIR-V for the
// highest IGCA target PVC supports. Every sub-module defines the same kernels,
// including the bfloat16 conversions.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target
// REQUIRES: ocloc-concat-spirv

// RUN: %{igca} --offload-arch=xe-pvc,igca_10 %s -o %t-mixed.out
// RUN: %{run} %t-mixed.out
// RUN: %{igca} --offload-arch=igca_20ca,igca_10 %s -o %t-spirv.out
// RUN: %{run} %t-spirv.out

#include "Inputs/link_common.hpp"

#include <sycl/ext/oneapi/bfloat16.hpp>

using bfloat16 = sycl::ext::oneapi::bfloat16;

int main() {
  sycl::queue Q;
  bool OK =
      igca_link_test::run_and_check<class plain_kernel>(Q, [] { return 1; }, 1);

  // 8.5 is exact in bfloat16.
  float Input = 8.5f;
  OK &= igca_link_test::run_and_check<class bfloat16_kernel>(
      Q, [=] { return int(float(bfloat16{Input}) * 2); }, 17);
  return OK ? 0 : 1;
}
