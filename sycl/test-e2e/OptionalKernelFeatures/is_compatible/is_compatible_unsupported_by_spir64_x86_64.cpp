// REQUIRES: opencl-aot, opencl-cpu-rt, cpu

// RUN: %{run-aux} %clangxx -fsycl -fsycl-targets=spir64_x86_64 %s -o %t.out
// RUN: %{run} %t.out

// spir64_x86_64 does not support sub-group size 1, so the compiler does not
// build that kernel for it. The kernel must still be reported as incompatible
// and unsupported rather than unknown, and the other kernel must still run.

#include <sycl/detail/core.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/usm.hpp>

#include <cassert>

class SubGroupSize1Kernel;
class PlainKernel;

int main() {
  sycl::queue Q;
  assert(!sycl::is_compatible<SubGroupSize1Kernel>(Q.get_device()));
  assert(sycl::is_compatible<PlainKernel>(Q.get_device()));

  bool Thrown = false;
  try {
    Q.parallel_for<SubGroupSize1Kernel>(
        sycl::nd_range<1>{{1}, {1}},
        [=](sycl::nd_item<1>) [[sycl::reqd_sub_group_size(1)]] {});
  } catch (sycl::exception &E) {
    Thrown = true;
    assert(E.code() == sycl::errc::kernel_not_supported);
  }
  assert(Thrown);

  int *Result = sycl::malloc_shared<int>(1, Q);
  *Result = 0;
  Q.single_task<PlainKernel>([=] { *Result = 42; }).wait();
  assert(*Result == 42);
  sycl::free(Result, Q);
  return 0;
}
