// RUN: %{build} -o %t.out
// RUN: %{run} %t.out | FileCheck %s

// SYCL 2020 requires parallel_for(nd_range) to throw errc::nd_range when the
// global size is not evenly divisible by the local size in some dimension,
// even if the backend itself supports non-uniform work-groups.

#include <sycl/detail/core.hpp>

#include <iostream>

using namespace sycl;

template <int Dims>
bool launch_throws_nd_range(queue &Q, range<Dims> Global, range<Dims> Local) {
  try {
    Q.parallel_for(nd_range<Dims>(Global, Local), [=](nd_item<Dims>) {}).wait();
  } catch (exception &E) {
    if (E.code() == errc::nd_range) {
      std::cout << "errc::nd_range: " << E.what() << std::endl;
      return true;
    }
    std::cout << "Unexpected exception: " << E.what() << std::endl;
  }
  return false;
}

int main() {
  queue Q;
  int Failures = 0;

  auto Check = [&](bool Ok, const char *What) {
    if (!Ok) {
      std::cout << "FAILED: " << What << std::endl;
      ++Failures;
    }
  };

  Check(!launch_throws_nd_range(Q, range<1>{32}, range<1>{8}),
        "uniform 1D launch must not throw");

  // CHECK: errc::nd_range:
  // CHECK-SAME: Global work size {33, 1, 1} is not evenly divisible by local work-group size {8, 1, 1}. SYCL 2020 requires uniform work-groups: global size must be evenly divisible by local size in every dimension
  Check(launch_throws_nd_range(Q, range<1>{33}, range<1>{8}),
        "non-uniform 1D launch must throw errc::nd_range");
  // CHECK: errc::nd_range:
  // CHECK-SAME: Global work size {17, 16, 1} is not evenly divisible by local work-group size {4, 4, 1}. SYCL 2020 requires uniform work-groups: global size must be evenly divisible by local size in every dimension
  Check(launch_throws_nd_range(Q, range<2>{16, 17}, range<2>{4, 4}),
        "non-uniform 2D launch must throw errc::nd_range");
  // CHECK: errc::nd_range:
  // CHECK-SAME: Global work size {4, 4, 3} is not evenly divisible by local work-group size {2, 2, 2}. SYCL 2020 requires uniform work-groups: global size must be evenly divisible by local size in every dimension
  Check(launch_throws_nd_range(Q, range<3>{3, 4, 4}, range<3>{2, 2, 2}),
        "non-uniform 3D launch must throw errc::nd_range");

  // CHECK-NOT: FAILED
  return Failures;
}
