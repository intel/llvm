// Device code compiled for IGCA targets can be put in a static archive. The
// archive members that the host code or the device code of the other objects
// needs are linked in: a kernel that the host calls, and a SYCL_EXTERNAL
// function that only a kernel calls.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t-aot1.o
// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE2 -c %s -o %t-aot2.o
// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE3 -c %s -o %t-aot3.o
// RUN: rm -f %t-aot.a && llvm-ar rcs %t-aot.a %t-aot2.o %t-aot3.o
// RUN: %{igca} %t-aot1.o %t-aot.a -o %t-aot.out
// RUN: %{run} %t-aot.out

// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE1 -c %s -o %t-spirv1.o
// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE2 -c %s -o %t-spirv2.o
// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE3 -c %s -o %t-spirv3.o
// RUN: rm -f %t-spirv.a && llvm-ar rcs %t-spirv.a %t-spirv2.o %t-spirv3.o
// RUN: %{igca} %t-spirv1.o %t-spirv.a -o %t-spirv.out
// RUN: %{run} %t-spirv.out

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE1 -c %s -o %t-multi1.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE2 -c %s -o %t-multi2.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE3 -c %s -o %t-multi3.o
// RUN: rm -f %t-multi.a && llvm-ar rcs %t-multi.a %t-multi2.o %t-multi3.o
// RUN: %{igca} %t-multi1.o %t-multi.a -o %t-multi.out
// RUN: %{run} %t-multi.out

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE1 -c %s -o %t-mixed1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE2 -c %s -o %t-mixed2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE3 -c %s -o %t-mixed3.o %}
// RUN: %if ocloc-concat-spirv %{ rm -f %t-mixed.a && llvm-ar rcs %t-mixed.a %t-mixed2.o %t-mixed3.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} %t-mixed1.o %t-mixed.a -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

#include "Inputs/link_common.hpp"

SYCL_EXTERNAL int external_value();
bool run_second(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  bool OK = igca_link_test::run_and_check<class first_kernel>(
      Q, [] { return external_value(); }, 42);
  return OK && run_second(Q) ? 0 : 1;
}
#endif

#ifdef SOURCE2
bool run_second(sycl::queue &Q) {
  return igca_link_test::run_and_check<class second_kernel>(
      Q, [] { return 2; }, 2);
}
#endif

#ifdef SOURCE3
SYCL_EXTERNAL int external_value() { return 42; }
#endif
