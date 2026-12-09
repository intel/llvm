// REQUIRES: arch-intel_gpu_cri, ocloc, target-spir, linux
// RUN: rm -rf %t.dir && mkdir -p %t.dir/device
// RUN: %clangxx -fsycl \
// RUN:   -fsycl-targets=intel_gpu_cri,intel_gpu_bmg_g31,intel_gpu_pvc \
// RUN:   %if spirv-backend %{ -fsycl-use-spirv-backend-for-spirv-gen %} \
// RUN:   -fsycl-device-code-split=per_kernel -save-offload-code=%t.dir/device \
// RUN:   %s -o %t.dir/atomic16.out
// RUN: ls %t.dir/device | FileCheck %s --check-prefix=IMAGES
// RUN: %{run} %t.dir/atomic16.out

// Native atomic16 kernels must survive CRI AOT filtering, but not appear in
// BMG/PVC images, so exactly one device image is saved. No spir64 image is
// provided to hide a missing CRI image, so the run on CRI also checks that the
// saved image is the CRI one. %clangxx is used instead of %{build} so that no
// default SYCL target is added: with the new offload model, repeated
// -fsycl-targets options are combined.
// IMAGES: {{.+}}
// IMAGES-NOT: {{.+}}

#include <sycl/atomic_ref.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <cassert>

int main() {
  sycl::queue Queue;
  sycl::half HalfValue = 1;
  sycl::ext::oneapi::bfloat16 BFloatValue{2};
  {
    sycl::buffer<sycl::half> HalfBuffer(&HalfValue, sycl::range<1>(1));
    sycl::buffer<sycl::ext::oneapi::bfloat16> BFloatBuffer(&BFloatValue,
                                                           sycl::range<1>(1));
    Queue
        .submit([&](sycl::handler &Handler) {
          auto Half =
              HalfBuffer.get_access<sycl::access_mode::read_write>(Handler);
          auto BFloat =
              BFloatBuffer.get_access<sycl::access_mode::read_write>(Handler);
          Handler.single_task<class Atomic16AOT>([=]() {
            sycl::atomic_ref<sycl::half, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                HalfAtomic(Half[0]);
            sycl::atomic_ref<sycl::ext::oneapi::bfloat16,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                BFloatAtomic(BFloat[0]);
            HalfAtomic.fetch_add(sycl::half{3});
            BFloatAtomic.fetch_add(sycl::ext::oneapi::bfloat16{4});
          });
        })
        .wait_and_throw();
  }
  assert(static_cast<float>(HalfValue) == 4.0f);
  assert(static_cast<float>(BFloatValue) == 6.0f);
}
