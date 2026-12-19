// Shared helpers for the IGCA link E2E tests.
//
// These tests check that the device code of a binary built with
// --offload-arch is linked correctly: every kernel is found and computes the
// right result. Unlike the tests in ../SingleTarget and ../MultiTarget, they
// do not depend on the IGCA macros or on the device's IGCA target.

#pragma once

#include <sycl/detail/core.hpp>

namespace igca_link_test {

// Runs a kernel named KernelName that stores F() and returns whether the
// result is Expected.
template <typename KernelName, typename Func>
bool run_and_check(sycl::queue &Q, Func F, int Expected) {
  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task<KernelName>([=] { Acc[0] = F(); });
    });
  }
  return Result == Expected;
}

} // namespace igca_link_test
