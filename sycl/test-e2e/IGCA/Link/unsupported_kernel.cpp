// A kernel that one of the Intel GPUs in --offload-arch does not support,
// here a sub-group size of 8 on PVC, is only compiled for the GPUs that support
// it. The build must succeed, and the other kernels must run on every GPU.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u %s -o %t.out
// RUN: %{run} %t.out

#include "Inputs/link_common.hpp"

#include <sycl/info/info_desc.hpp>

#include <algorithm>

int main() {
  sycl::queue Q;
  if (!igca_link_test::run_and_check<class common_kernel>(Q, [] { return 3; },
                                                          3))
    return 1;

  auto SGSizes = Q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  if (std::find(SGSizes.begin(), SGSizes.end(), 8) == SGSizes.end())
    return 0;
  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.parallel_for<class sg8_kernel>(
          sycl::nd_range<1>(8, 8),
          [=](sycl::nd_item<1> It) [[sycl::reqd_sub_group_size(8)]] {
            if (It.get_global_id(0) == 0)
              Acc[0] = 8;
          });
    });
  }
  return Result == 8 ? 0 : 1;
}
