// The device libraries are linked for every IGCA target: cmath, complex, imf
// and assert, whose failure must also be reported from the kernel.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=igca_20ca %s -o %t-spirv.out
// RUN: %{run} %t-spirv.out
// RUN: %{igca} --offload-arch=xe-pvc %s -o %t-aot.out
// RUN: %{run} %t-aot.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u %s -o %t-multi.out
// RUN: %{run} %t-multi.out
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r %s -o %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 %s -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

// RUN: %{igca} --offload-arch=igca_20ca -DFAIL_ASSERT %s -o %t-assert-spirv.out
// RUN: %{run} %t-assert-spirv.out &> %t-assert-spirv.txt ; FileCheck %s --input-file %t-assert-spirv.txt
// RUN: %{igca} --offload-arch=xe-pvc -DFAIL_ASSERT %s -o %t-assert-aot.out
// RUN: %{run} %t-assert-aot.out &> %t-assert-aot.txt ; FileCheck %s --input-file %t-assert-aot.txt
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u -DFAIL_ASSERT %s -o %t-assert-multi.out
// RUN: %{run} %t-assert-multi.out &> %t-assert-multi.txt ; FileCheck %s --input-file %t-assert-multi.txt
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 -DFAIL_ASSERT %s -o %t-assert-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-assert-mixed.out &> %t-assert-mixed.txt ; FileCheck %s --input-file %t-assert-mixed.txt %}

// CHECK: Assertion `In[0] != 2 && "from assert statement"` failed
// CHECK-NOT: The test ended.

#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/math.hpp>

#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>

int main() {
  sycl::queue Q;
  float In[2] = {2.0f, 0.5f};
  float Out[5] = {};
  {
    sycl::buffer<float> InBuf(In, 2);
    sycl::buffer<float> OutBuf(Out, 5);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor I(InBuf, CGH, sycl::read_only);
      sycl::accessor O(OutBuf, CGH, sycl::write_only);
      CGH.single_task([=] {
        std::complex<float> C(I[0], I[1]);
        std::complex<float> Prod = C * C;
        O[0] = std::erf(I[1]);
        O[1] = Prod.real();
        O[2] = Prod.imag();
        O[3] = sycl::ext::intel::math::fdiv_rn(I[0], I[1]);
        O[4] = sycl::ext::intel::math::popc(static_cast<unsigned>(I[0]) * 7u);
#ifdef FAIL_ASSERT
        float In[1] = {I[0]};
        assert(In[0] != 2 && "from assert statement");
#else
        assert(I[0] == 2);
#endif
      });
    });
    Q.wait();
  }
  std::puts("The test ended.");
  bool OK = std::fabs(Out[0] - std::erf(0.5f)) < 1e-5f && Out[1] == 3.75f &&
            Out[2] == 2.0f && Out[3] == 4.0f && Out[4] == 3.0f;
  return OK ? 0 : 1;
}
