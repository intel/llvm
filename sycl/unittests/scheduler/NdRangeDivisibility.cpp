//==-- NdRangeDivisibility.cpp - Check nd_range divisibility validation ---==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <helpers/TestKernel.hpp>
#include <helpers/UrMock.hpp>
#include <sycl/sycl.hpp>

#include <gtest/gtest.h>

static bool EnqueueCalled = false;

static ur_result_t redefinedEnqueueKernelLaunch(void *) {
  EnqueueCalled = true;
  return UR_RESULT_SUCCESS;
}

// Verifies that submitting an nd_range whose global size is not evenly
// divisible by the local size throws errc::nd_range before any UR call.
template <int Dims>
static void checkThrows(sycl::nd_range<Dims> NDR,
                        const std::string &ExpectedGlobal,
                        const std::string &ExpectedLocal) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_before_callback("urEnqueueKernelLaunchWithArgsExp",
                                           &redefinedEnqueueKernelLaunch);

  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Q{Ctx, Dev, [](sycl::exception_list EL) {
                  for (auto E : EL)
                    std::rethrow_exception(E);
                }};

  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev});
  auto ExecBundle = sycl::build(KernelBundle);

  EnqueueCalled = false;
  bool Caught = false;
  try {
    Q.submit([&](sycl::handler &H) {
      H.use_kernel_bundle(ExecBundle);
      H.parallel_for<TestKernel>(NDR, [](auto) {});
    });
    Q.wait_and_throw();
  } catch (const sycl::exception &E) {
    ASSERT_EQ(E.code(), sycl::errc::nd_range);
    std::string Msg = E.what();
    EXPECT_NE(Msg.find(ExpectedGlobal), std::string::npos)
        << "Global range missing from message: " << Msg;
    EXPECT_NE(Msg.find(ExpectedLocal), std::string::npos)
        << "Local range missing from message: " << Msg;
    Caught = true;
  }
  EXPECT_TRUE(Caught) << "Expected errc::nd_range was not thrown";
  EXPECT_FALSE(EnqueueCalled)
      << "UR enqueue must not be reached for invalid nd_range";
}

// Verifies that a valid nd_range (global evenly divisible by local) does not
// throw and reaches the UR kernel launch.
template <int Dims> static void checkNoThrow(sycl::nd_range<Dims> NDR) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_replace_callback("urEnqueueKernelLaunchWithArgsExp",
                                            &redefinedEnqueueKernelLaunch);

  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Q{Ctx, Dev};

  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev});
  auto ExecBundle = sycl::build(KernelBundle);

  EnqueueCalled = false;
  Q.submit([&](sycl::handler &H) {
    H.use_kernel_bundle(ExecBundle);
    H.parallel_for<TestKernel>(NDR, [](auto) {});
  });
  Q.wait_and_throw();
  EXPECT_TRUE(EnqueueCalled)
      << "UR enqueue should be reached for valid nd_range";
}

TEST(NdRangeDivisibility, InvalidRangesThrow) {
  // 1D: global=1, local=2
  checkThrows(sycl::nd_range<1>{{1}, {2}}, "{1}", "{2}");

  // 1D: global=3, local=2
  checkThrows(sycl::nd_range<1>{{3}, {2}}, "{3}", "{2}");

  // 2D: second dimension not divisible
  checkThrows(sycl::nd_range<2>{{4, 3}, {2, 2}}, "{4, 3}", "{2, 2}");

  // 3D: third dimension not divisible
  checkThrows(sycl::nd_range<3>{{4, 4, 5}, {2, 2, 2}}, "{4, 4, 5}",
              "{2, 2, 2}");
}

TEST(NdRangeDivisibility, ValidRangesNoThrow) {
  // 1D evenly divisible
  checkNoThrow(sycl::nd_range<1>{{4}, {2}});

  // 2D both dimensions evenly divisible
  checkNoThrow(sycl::nd_range<2>{{4, 6}, {2, 3}});
}
