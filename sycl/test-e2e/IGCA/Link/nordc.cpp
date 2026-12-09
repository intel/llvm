// With -fno-sycl-rdc, the device code of each object is linked on its own.
// The kernels of all objects must still be found.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -fno-sycl-rdc -DSOURCE1 -c %s -o %t-aot1.o
// RUN: %{igca} --offload-arch=xe-pvc -fno-sycl-rdc -DSOURCE2 -c %s -o %t-aot2.o
// RUN: %{igca} -fno-sycl-rdc %t-aot1.o %t-aot2.o -o %t-aot.out
// RUN: %{run} %t-aot.out

// RUN: %{igca} --offload-arch=igca_20ca -fno-sycl-rdc -DSOURCE1 -c %s -o %t-spirv1.o
// RUN: %{igca} --offload-arch=igca_20ca -fno-sycl-rdc -DSOURCE2 -c %s -o %t-spirv2.o
// RUN: %{igca} -fno-sycl-rdc %t-spirv1.o %t-spirv2.o -o %t-spirv.out
// RUN: %{run} %t-spirv.out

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
