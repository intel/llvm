//==-------- NonUniformWorkGroups.cpp --- queue unit tests -----------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// SYCL 2020 requires parallel_for(nd_range) to throw errc::nd_range when the
// global size is not evenly divisible by the local size. The mock backend
// accepts any launch (like some real backends do), so the exception must come
// from the SYCL runtime before the kernel is submitted to the backend.

#include <helpers/TestKernel.hpp>
#include <helpers/UrMock.hpp>
#include <sycl/sycl.hpp>

#include <gtest/gtest.h>

#include <string>

static int NumKernelLaunches = 0;

static ur_result_t redefined_urEnqueueKernelLaunchWithArgsExp(void *) {
  ++NumKernelLaunches;
  return UR_RESULT_SUCCESS;
}

class NonUniformWorkGroupsTest : public ::testing::Test {
protected:
  void SetUp() override {
    NumKernelLaunches = 0;
    mock::getCallbacks().set_after_callback(
        "urEnqueueKernelLaunchWithArgsExp",
        &redefined_urEnqueueKernelLaunchWithArgsExp);
  }

  sycl::unittest::UrMock<> Mock;
  sycl::queue Q;
};

template <typename F> static void expectNDRangeError(F &&Launch,
                                                     const std::string &What) {
  try {
    Launch();
    FAIL() << "Expected errc::nd_range exception";
  } catch (const sycl::exception &E) {
    EXPECT_EQ(E.code(), sycl::errc::nd_range);
    EXPECT_NE(std::string(E.what()).find(What), std::string::npos) << E.what();
  }
}

TEST_F(NonUniformWorkGroupsTest, UniformLaunchIsSubmitted) {
  Q.submit([&](sycl::handler &CGH) {
     CGH.parallel_for<TestKernel>(sycl::nd_range<1>{32, 8},
                                  [=](sycl::nd_item<1>) {});
   }).wait();
  Q.parallel_for<TestKernel>(sycl::nd_range<2>{{16, 16}, {4, 4}},
                             [=](sycl::nd_item<2>) {})
      .wait();
  EXPECT_EQ(NumKernelLaunches, 2);
}

TEST_F(NonUniformWorkGroupsTest, HandlerParallelForThrows) {
  expectNDRangeError(
      [&] {
        Q.submit([&](sycl::handler &CGH) {
          CGH.parallel_for<TestKernel>(sycl::nd_range<1>{33, 8},
                                       [=](sycl::nd_item<1>) {});
        });
      },
      "Global work size {33} is not evenly divisible by local work-group "
      "size {8}. SYCL 2020 requires uniform work-groups");
  EXPECT_EQ(NumKernelLaunches, 0);
}

TEST_F(NonUniformWorkGroupsTest, ShortcutParallelForThrows) {
  expectNDRangeError(
      [&] {
        Q.parallel_for<TestKernel>(sycl::nd_range<2>{{16, 17}, {4, 4}},
                                   [=](sycl::nd_item<2>) {});
      },
      "Global work size {16, 17} is not evenly divisible by local work-group "
      "size {4, 4}.");
  EXPECT_EQ(NumKernelLaunches, 0);
}

TEST_F(NonUniformWorkGroupsTest, LocalGreaterThanGlobalThrows) {
  expectNDRangeError(
      [&] {
        Q.submit([&](sycl::handler &CGH) {
          CGH.parallel_for<TestKernel>(
              sycl::nd_range<3>{{1, 1, 1}, {1, 1, 16}},
              [=](sycl::nd_item<3>) {});
        });
      },
      "Local work-group size {1, 1, 16} is greater than global range size "
      "{1, 1, 1}.");
  EXPECT_EQ(NumKernelLaunches, 0);
}
