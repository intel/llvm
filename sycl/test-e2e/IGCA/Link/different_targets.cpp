// Objects compiled for different lists of Intel GPUs are linked into one
// binary. Each kernel is compiled for the GPUs of its own object, and the
// device images for each GPU are combined, so both kernels run on PVC.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE2 -c %s -o %t2.o
// RUN: %{igca} %t1.o %t2.o -o %t.out
// RUN: %{run} %t.out

#include "Inputs/link_common.hpp"

bool run_second(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  bool OK =
      igca_link_test::run_and_check<class first_kernel>(Q, [] { return 1; }, 1);
  return OK && run_second(Q) ? 0 : 1;
}
#endif

#ifdef SOURCE2
bool run_second(sycl::queue &Q) {
  return igca_link_test::run_and_check<class second_kernel>(
      Q, [] { return 2; }, 2);
}
#endif
