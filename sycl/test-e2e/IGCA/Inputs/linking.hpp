// Shared helpers for the IGCA linking tests.

#pragma once

#include <sycl/detail/core.hpp>

// Launches a kernel that returns N. Each N is a distinct kernel, so a test can
// put kernels into different translation units by using different values.
template <int N> int launch_value_kernel(sycl::queue &Q) {
  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=] { Acc[0] = N; });
    });
  }
  return Result;
}
