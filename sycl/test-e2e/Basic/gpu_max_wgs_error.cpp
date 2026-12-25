//===------------------------gpu_max_wgs_error.cpp-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Verifies that submitting a kernel with an oversized work-group throws
/// sycl::errc::nd_range with the expected backend-specific diagnostic.
///
//===----------------------------------------------------------------------===//
// REQUIRES: gpu

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/22300

// RUN: %{build} -o %t.out -fno-sycl-id-queries-fit-in-int
// RUN: %{run} %t.out

#include <cassert>
#include <string>
#include <sycl/detail/core.hpp>

using namespace sycl;

template <int dims> void check(queue &q, const range<dims> wg_range) {
  try {
    q.parallel_for(nd_range<dims>(wg_range, wg_range), [=](nd_item<dims> item) {
     }).wait();
    assert(false && "Exception expected");
  } catch (const sycl::exception &e) {
    std::string msg = e.what();
    assert(e.code() == errc::nd_range && "Unexpected error code");
    assert(msg.rfind("Total number of work-items in a work-group cannot exceed",
                     0) == 0 &&
           "Unexpected error message");
  }
}

// Creates a work-group range that exceeds the limit of work items per work
// group while keeping each dimension within its device limit.
template <int dims>
range<dims> create_oversized_wg(const range<dims> &limits_dim,
                                const size_t max_wi_in_wg) {
  range<dims> wg_range = range<dims>{} + 1;
  auto within_wg_limit = [&]() {
    if constexpr (dims == 2)
      return wg_range[0] * wg_range[1] <= max_wi_in_wg;
    else
      return wg_range[0] * wg_range[1] * wg_range[2] <= max_wi_in_wg;
  };

  while (within_wg_limit()) {
    size_t grow_dim = dims;
    for (size_t dim = 0; dim < dims; ++dim) {
      if (wg_range[dim] < limits_dim[dim] &&
          (grow_dim == dims || wg_range[dim] < wg_range[grow_dim]))
        grow_dim = dim;
    }
    // If none of the dimensions was selected to be increased
    // oversized work-group is impossible to create.
    if (grow_dim == dims)
      assert(false && "device dimension limits prevent test from forming an "
                      "oversized group.");
    ++wg_range[grow_dim];
  }
  return wg_range;
}

int main() {
  queue q;
  device d = q.get_device();
  size_t max_wi_in_wg = d.get_info<sycl::info::device::max_work_group_size>();

  range<2> limits_2dim =
      d.get_info<sycl::info::device::max_work_item_sizes<2>>();
  range<2> wg_range_2dim = create_oversized_wg<2>(limits_2dim, max_wi_in_wg);
  check(q, wg_range_2dim);

  range<3> limits_3dim =
      d.get_info<sycl::info::device::max_work_item_sizes<3>>();
  range<3> wg_range_3dim = create_oversized_wg<3>(limits_3dim, max_wi_in_wg);
  check(q, wg_range_3dim);

  return 0;
}
