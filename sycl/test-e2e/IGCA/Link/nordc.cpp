// With -fno-sycl-rdc, the device code of each object is linked on its own.
// The kernels of all objects must still be found, also when each object is
// compiled for several IGCA targets and its device images are combined into an
// uber-module.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -fno-sycl-rdc -DSOURCE1 -c %s -o %t-aot1.o
// RUN: %{igca} --offload-arch=xe-pvc -fno-sycl-rdc -DSOURCE2 -c %s -o %t-aot2.o
// RUN: %{igca} -fno-sycl-rdc %t-aot1.o %t-aot2.o -o %t-aot.out
// RUN: %{run} %t-aot.out

// RUN: %{igca} --offload-arch=igca_20ca -fno-sycl-rdc -DSOURCE1 -c %s -o %t-spirv1.o
// RUN: %{igca} --offload-arch=igca_20ca -fno-sycl-rdc -DSOURCE2 -c %s -o %t-spirv2.o
// RUN: %{igca} -fno-sycl-rdc %t-spirv1.o %t-spirv2.o -o %t-spirv.out
// RUN: %{run} %t-spirv.out

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -fno-sycl-rdc -DSOURCE1 -c %s -o %t-multi1.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -fno-sycl-rdc -DSOURCE2 -c %s -o %t-multi2.o
// RUN: %{igca} -fno-sycl-rdc %t-multi1.o %t-multi2.o -o %t-multi.out
// RUN: %{run} %t-multi.out

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -fno-sycl-rdc -DSOURCE1 -c %s -o %t-multi-spirv1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -fno-sycl-rdc -DSOURCE2 -c %s -o %t-multi-spirv2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} -fno-sycl-rdc %t-multi-spirv1.o %t-multi-spirv2.o -o %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-multi-spirv.out %}

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -fno-sycl-rdc -DSOURCE1 -c %s -o %t-mixed1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -fno-sycl-rdc -DSOURCE2 -c %s -o %t-mixed2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} -fno-sycl-rdc %t-mixed1.o %t-mixed2.o -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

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
