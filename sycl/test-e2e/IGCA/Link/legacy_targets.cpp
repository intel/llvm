// Objects compiled with --offload-arch can be linked with objects compiled
// with -fsycl-targets and with objects without device code. The kernels of
// every object must be found.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t-igca-aot.o
// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE1 -c %s -o %t-igca-spirv.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE1 -c %s -o %t-igca-multi.o
// RUN: %{igca} -DSOURCE2 -c %s -o %t-spir64.o
// RUN: %{igca} -fsycl-targets=intel_gpu_pvc -DSOURCE2 -c %s -o %t-pvc.o
// RUN: %clangxx -DSOURCE3 -c %s -o %t-host.o

// RUN: %{igca} %t-igca-aot.o %t-spir64.o %t-host.o -o %t-aot-spir64.out
// RUN: %{run} %t-aot-spir64.out
// RUN: %{igca} %t-igca-spirv.o %t-spir64.o %t-host.o -o %t-spirv-spir64.out
// RUN: %{run} %t-spirv-spir64.out
// RUN: %{igca} %t-igca-multi.o %t-spir64.o %t-host.o -o %t-multi-spir64.out
// RUN: %{run} %t-multi-spir64.out
// RUN: %{igca} %t-igca-aot.o %t-pvc.o %t-host.o -o %t-aot-pvc.out
// RUN: %{run} %t-aot-pvc.out
// RUN: %{igca} %t-igca-multi.o %t-pvc.o %t-host.o -o %t-multi-pvc.out
// RUN: %{run} %t-multi-pvc.out

#ifndef SOURCE3
#include "Inputs/link_common.hpp"

bool run_second(sycl::queue &Q);
#endif
int host_value();

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  bool OK =
      igca_link_test::run_and_check<class first_kernel>(Q, [] { return 1; }, 1);
  return OK && run_second(Q) && host_value() == 3 ? 0 : 1;
}
#endif

#ifdef SOURCE2
bool run_second(sycl::queue &Q) {
  return igca_link_test::run_and_check<class second_kernel>(
      Q, [] { return 2; }, 2);
}
#endif

#ifdef SOURCE3
int host_value() { return 3; }
#endif
