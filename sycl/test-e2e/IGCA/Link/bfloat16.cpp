// The bfloat16 device library is linked in as device images without kernels.
// They must be linked for every IGCA target, including several Intel GPUs at
// once, without being mistaken for images that define the same kernels. When
// several IGCA targets are combined into one uber-module, the library is linked
// in statically for each of them, since Level Zero cannot link one uber-module
// against another.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=igca_20ca %s -o %t-spirv.out
// RUN: %{run} %t-spirv.out
// RUN: %{igca} --offload-arch=xe-pvc %s -o %t-pvc.out
// RUN: %{run} %t-pvc.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u %s -o %t-multi.out
// RUN: %{run} %t-multi.out
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r %s -o %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-multi-spirv.out %}

#include "Inputs/link_common.hpp"

#include <sycl/ext/oneapi/bfloat16.hpp>

using bfloat16 = sycl::ext::oneapi::bfloat16;

int main() {
  sycl::queue Q;
  float Input = 8.5f;
  float Result = 0;
  {
    sycl::buffer<float> InBuf(&Input, 1);
    sycl::buffer<float> OutBuf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor In(InBuf, CGH, sycl::read_only);
      sycl::accessor Out(OutBuf, CGH, sycl::write_only);
      CGH.single_task([=] { Out[0] = float(bfloat16{In[0]}); });
    });
  }
  // 8.5 is exact in bfloat16.
  return Result == 8.5f ? 0 : 1;
}
