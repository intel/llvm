//==---- WorkGroupSize.cpp --- range reductions with work_group_size ------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <gtest/gtest.h>
#include <helpers/UrMock.hpp>
#include <sycl/sycl.hpp>

namespace syclex = sycl::ext::oneapi::experimental;

// A range reduction must be launched with the work-group size that the
// work_group_size kernel property requires, whatever the range size.
TEST(ReductionWorkGroupSize, PropertyIsHonored) {
  sycl::unittest::UrMock<> Mock;
  constexpr size_t ReqdWGSize = 24;
  using Props =
      decltype(syclex::properties{syclex::work_group_size<ReqdWGSize>});
  for (size_t N : {size_t{1}, ReqdWGSize, ReqdWGSize + 1, size_t{1} << 20})
    sycl::queue{}.submit([&](sycl::handler &CGH) {
      EXPECT_EQ(sycl::detail::reduGetRangeWGSize<Props>(CGH, N, sizeof(int)),
                ReqdWGSize)
          << "N=" << N;
    });
}
