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
// RUN: %{run-100} %t.out

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <sycl/detail/core.hpp>

using namespace sycl;

template <int dims>
void check(queue &q, range<dims> global, range<dims> local,
           const std::string &expected_msg) {
  try {
    q.parallel_for(nd_range<dims>(global, local), [=](nd_item<dims> item) {
     }).wait();
    assert(false && "Exception expected");
  } catch (const sycl::exception &e) {
    std::string msg = e.what();
    assert(e.code() == errc::nd_range && "Unexpected error code");
    assert(msg.rfind(expected_msg, 0) == 0 && "Unexpected error message");
  }
}

template <int dims>
bool oversized_wg(const range<dims> &test_dim, size_t max_wgr_size) {
  if (max_wgr_size == 0)
    return false;

  size_t w_items = 1;
  for (int dim = 0; dim < dims; ++dim) {
    assert(test_dim[dim] > 0 && "Work-group size must be positive");
    if (w_items > max_wgr_size / test_dim[dim])
      return true;
    w_items *= test_dim[dim];
  }
  return false;
}

template <int dims>
bool redistribute_wg(range<dims> &test_dim, const range<dims> &limits_dim,
                     size_t max_wgr_size) {
  // Keep each dimension within its limit. If needed, grow the smallest
  // dimension with remaining capacity until the total exceeds the work-group
  // limit. Return false if the per-dimension limits make this impossible.
  for (int dim = 0; dim < dims; ++dim)
    test_dim[dim] = std::min(test_dim[dim], limits_dim[dim]);

  while (!oversized_wg(test_dim, max_wgr_size)) {
    int dim_to_grow = dims;
    for (int dim = 0; dim < dims; ++dim) {
      if (test_dim[dim] < limits_dim[dim] &&
          (dim_to_grow == dims || test_dim[dim] < test_dim[dim_to_grow]))
        dim_to_grow = dim;
    }
    if (dim_to_grow == dims)
      return false;
    ++test_dim[dim_to_grow];
  }
  return true;
}

int main() {

  queue q;
  device d = q.get_device();
  size_t max_wgr_size = d.get_info<sycl::info::device::max_work_group_size>();
  std::string expected_msg =
      "Total number of work-items in a work-group cannot exceed";

  range<2> limits_2dim =
      d.get_info<sycl::info::device::max_work_item_sizes<2>>();
  size_t maxwgr_rooted = 1 + static_cast<size_t>(std::sqrt(max_wgr_size));
  range<2> test_2dim{maxwgr_rooted, maxwgr_rooted};
  bool successful_redistribute_2d =
      redistribute_wg(test_2dim, limits_2dim, max_wgr_size);
  assert(successful_redistribute_2d &&
         "2D case: device limits cannot form an oversized group.");
  check(q, test_2dim, test_2dim, expected_msg);

  range<3> limits_3dim =
      d.get_info<sycl::info::device::max_work_item_sizes<3>>();
  maxwgr_rooted = 1 + static_cast<size_t>(std::cbrt(max_wgr_size));
  range<3> test_3dim{maxwgr_rooted, maxwgr_rooted, maxwgr_rooted};
  bool successful_redistribute_3d =
      redistribute_wg(test_3dim, limits_3dim, max_wgr_size);
  assert(successful_redistribute_3d &&
         "3D case: device limits cannot form an oversized group.");
  check(q, test_3dim, test_3dim, expected_msg);

  return 0;
}
