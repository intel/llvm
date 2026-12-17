// No kernel is left out of the device images of an IGCA target, so a kernel
// that one of the Intel GPUs in --offload-arch does not support, here a
// sub-group size of 8 on PVC, is compiled ahead of time for that GPU too, and
// ocloc reports the error.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: not %{igca} --offload-arch=xe-pvc,xe-mtl-u %s -o %t.out 2>&1 \
// RUN:   | FileCheck %s
// CHECK: required subgroup size 8, which is unsupported on this platform
// CHECK: 'ocloc' failed

#include "Inputs/link_common.hpp"

int main() {
  sycl::queue Q;
  if (!igca_link_test::run_and_check<class common_kernel>(
          Q, [] { return 3; }, 3))
    return 1;

  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.parallel_for<class sg8_kernel>(sycl::nd_range<1>(8, 8),
                                         [=](sycl::nd_item<1> It)
                                             [[sycl::reqd_sub_group_size(8)]] {
                                               if (It.get_global_id(0) == 0)
                                                 Acc[0] = 8;
                                             });
    });
  }
  return Result == 8 ? 0 : 1;
}
