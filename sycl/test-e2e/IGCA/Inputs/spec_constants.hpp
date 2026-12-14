// Shared helpers for the IGCA specialization constant tests.

#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/kernel_handler.hpp>
#include <sycl/specialization_id.hpp>

namespace igca_test {

constexpr sycl::specialization_id<int> IntId(1);
constexpr sycl::specialization_id<float> FloatId(2.5f);

struct spec_values {
  int i = 0;
  float f = 0;
};

// Launches a kernel on Q that reads IntId and FloatId. With Set, the host first
// sets them to 42 and 0.5; otherwise the kernel sees their defaults.
inline spec_values launch_spec_const_kernel(sycl::queue &Q, bool Set) {
  spec_values Result;
  {
    sycl::buffer<spec_values> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      if (Set) {
        CGH.set_specialization_constant<IntId>(42);
        CGH.set_specialization_constant<FloatId>(0.5f);
      }
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=](sycl::kernel_handler KH) {
        Acc[0].i = KH.get_specialization_constant<IntId>();
        Acc[0].f = KH.get_specialization_constant<FloatId>();
      });
    });
  }
  return Result;
}

// Both the default values and the values set by the host must reach the
// kernel. Returns 0 on success.
inline int check_spec_constants(sycl::queue &Q) {
  spec_values Default = launch_spec_const_kernel(Q, false);
  spec_values Set = launch_spec_const_kernel(Q, true);
  return Default.i == 1 && Default.f == 2.5f && Set.i == 42 && Set.f == 0.5f
             ? 0
             : 1;
}

} // namespace igca_test
