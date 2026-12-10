// Every mode of -fsycl-device-code-split gives device images that define the
// same kernels for every IGCA target, so they are combined into uber-modules.
// A kernel that one of the Intel GPUs does not support is left out of the
// images for that GPU in every mode.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -fsycl-device-code-split=per_kernel %s -o %t-multi-kernel.out
// RUN: %{run} %t-multi-kernel.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -fsycl-device-code-split=per_source %s -o %t-multi-source.out
// RUN: %{run} %t-multi-source.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -fsycl-device-code-split=off %s -o %t-multi-off.out
// RUN: %{run} %t-multi-off.out

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -fsycl-device-code-split=per_kernel %s -o %t-spirv-kernel.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-spirv-kernel.out %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r -fsycl-device-code-split=off %s -o %t-spirv-off.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-spirv-off.out %}

// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -fsycl-device-code-split=per_kernel %s -o %t-mixed-kernel.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed-kernel.out %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -fsycl-device-code-split=off %s -o %t-mixed-off.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed-off.out %}

// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSG8 -fsycl-device-code-split=per_kernel %s -o %t-sg8-kernel.out
// RUN: %{run} %t-sg8-kernel.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DSG8 -fsycl-device-code-split=off %s -o %t-sg8-off.out
// RUN: %{run} %t-sg8-off.out

#include "Inputs/link_common.hpp"

#include <sycl/info/info_desc.hpp>

#include <algorithm>

int main() {
  sycl::queue Q;
  bool OK = igca_link_test::run_and_check<class first_kernel>(
                Q, [] { return 1; }, 1) &&
            igca_link_test::run_and_check<class second_kernel>(
                Q, [] { return 2; }, 2);
  if (!OK)
    return 1;
#ifdef SG8
  auto SGSizes = Q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  if (std::find(SGSizes.begin(), SGSizes.end(), 8) == SGSizes.end())
    return 0;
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
#else
  return 0;
#endif
}
