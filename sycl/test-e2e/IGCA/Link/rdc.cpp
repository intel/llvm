// With -fsycl-rdc (the default), the device code of all objects is linked
// together, so a kernel can call a SYCL_EXTERNAL function defined in another
// object. With several IGCA targets, the objects are linked for each target and
// the results are combined into an uber-module.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t-aot1.o
// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE2 -c %s -o %t-aot2.o
// RUN: %{igca} %t-aot1.o %t-aot2.o -o %t-aot.out
// RUN: %{run} %t-aot.out

// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE1 -c %s -o %t-spirv1.o
// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE2 -c %s -o %t-spirv2.o
// RUN: %{igca} %t-spirv1.o %t-spirv2.o -o %t-spirv.out
// RUN: %{run} %t-spirv.out

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE1 -c %s -o %t-multi1.o
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSOURCE2 -c %s -o %t-multi2.o
// RUN: %{igca} %t-multi1.o %t-multi2.o -o %t-multi.out
// RUN: %{run} %t-multi.out

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -DSOURCE1 -c %s -o %t-multi-spirv1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -DSOURCE2 -c %s -o %t-multi-spirv2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} %t-multi-spirv1.o %t-multi-spirv2.o -o %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-multi-spirv.out %}

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE1 -c %s -o %t-mixed1.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DSOURCE2 -c %s -o %t-mixed2.o %}
// RUN: %if ocloc-concat-spirv %{ %{igca} %t-mixed1.o %t-mixed2.o -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

#include "Inputs/link_common.hpp"

SYCL_EXTERNAL int external_value();

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  return igca_link_test::run_and_check<class rdc_kernel>(
             Q, [] { return external_value(); }, 42)
             ? 0
             : 1;
}
#endif

#ifdef SOURCE2
SYCL_EXTERNAL int external_value() { return 42; }
#endif
