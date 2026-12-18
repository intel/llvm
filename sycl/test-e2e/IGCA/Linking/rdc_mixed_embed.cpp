// rdc objects that disagree on --[no-]offload-embed-virtual-arch: the link
// keeps the IR, warns that it could not drop it, and the kernels run.
// -Wno-error keeps the warning a warning despite %clangxx's -Werror.

// REQUIRES: level_zero, ocloc
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=xe-pvc -fsycl-rdc --no-offload-embed-virtual-arch -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} --offload-arch=xe-pvc -fsycl-rdc -DSOURCE2 -c %s -o %t2.o
// RUN: %{igca} -Wno-error %t1.o %t2.o -o %t.out 2>&1 | FileCheck %s
// RUN: %if arch-intel_gpu_pvc %{ %{run} %t.out %}

// CHECK: warning:

#include "../Inputs/linking.hpp"

int launch_k2(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  return launch_value_kernel<1>(Q) == 1 && launch_k2(Q) == 2 ? 0 : 1;
}
#endif

#ifdef SOURCE2
int launch_k2(sycl::queue &Q) { return launch_value_kernel<2>(Q); }
#endif
