// Objects compiled for different lists of Intel GPUs are linked into one
// binary. Each kernel is compiled for the GPUs of its own object, and the
// device images for each GPU are combined, so both kernels run on PVC. The same
// holds for IGCA targets kept as SPIR-V, for lists that mix both, and when the
// device code of each object is linked on its own.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE2 -c %s -o %t2.o
// RUN: %{igca} %t1.o %t2.o -o %t.out
// RUN: %{run} %t.out

// RUN: %{igca} %t1.o %t2.o -fno-sycl-rdc -o %t-nordc.out
// RUN: %{run} %t-nordc.out

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca -DSOURCE1 -c %s -o %t-spirv1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -DSOURCE2 -c %s -o %t-spirv2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} %t-spirv1.o %t-spirv2.o -o %t-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-spirv.out %}

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t-mixed1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE2 -c %s -o %t-mixed2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} %t-mixed1.o %t-mixed2.o -o %t-mixed.out %}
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
