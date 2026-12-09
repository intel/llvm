// With -fsycl-rdc (the default), the device code of all objects is linked
// together, so a kernel can call a SYCL_EXTERNAL function defined in another
// object.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE1 -c %s -o %t-aot1.o
// RUN: %{igca} --offload-arch=xe-pvc -DSOURCE2 -c %s -o %t-aot2.o
// RUN: %{igca} %t-aot1.o %t-aot2.o -o %t-aot.out
// RUN: %{run} %t-aot.out

// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE1 -c %s -o %t-spirv1.o
// RUN: %{igca} --offload-arch=igca_20ca -DSOURCE2 -c %s -o %t-spirv2.o
// RUN: %{igca} %t-spirv1.o %t-spirv2.o -o %t-spirv.out
// RUN: %{run} %t-spirv.out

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
