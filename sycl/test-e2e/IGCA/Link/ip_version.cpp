// An Intel GPU can be given by its IP version, e.g. xe_12.60.7 for PVC. The
// device code is compiled ahead of time for that GPU and must run on it.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe_12.60.7 %s -o %t-ip.out
// RUN: %{run} %t-ip.out
// RUN: %{igca} --offload-arch=xe_12.60.7,xe-mtl-u %s -o %t-multi.out
// RUN: %{run} %t-multi.out

#include "Inputs/link_common.hpp"

int main() {
  sycl::queue Q;
  return igca_link_test::run_and_check<class ip_kernel>(Q, [] { return 7; }, 7)
             ? 0
             : 1;
}
