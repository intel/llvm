// REQUIRES: linux, level_zero, level_zero_dev_kit
// REQUIRES: arch-intel_gpu_{{pvc|bmg_g(21|31)|lnl_m|cri}}
//
// RUN: %{build} %level_zero_options -o %t.out
// RUN: env UR_L0_DEBUG=1 %{run} %t.out 2>&1 | FileCheck %s
//
// CHECK-NOT: zeCommandListCreate(
// CHECK: zeCommandListCreateImmediate(

// This test checks that immediate commandlists are used and not regular ones on
// Linux on PVC, BMG, LNL and CRI. The Level Zero v1 adapter uses them by
// default on these devices and the Level Zero v2 adapter always uses them for
// queues.

#include <sycl/detail/core.hpp>

int main(int argc, char **argv) {
  sycl::queue Q;
  const unsigned n_chunk = 1000;
  for (int i = 0; i < n_chunk; i++)
    Q.single_task([=]() {});
  Q.wait();
  return 0;
}
