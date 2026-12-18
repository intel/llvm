//==--- RangeWGSizeClamp.cpp --- range reduction work-group size clamp test
//-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <sycl/sycl.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// User-visible name of the reduction below. Named so that the entry points
// are nameable (an unnamed kernel has no entry to look up).
class RangeClampName;

static constexpr char MainKernelName_OneWG[] = "RangeClampOneWG";
static constexpr char MainKernelName_MultiWG[] = "RangeClampMultiWG";
static constexpr char AuxKernelName_OneWG[] = "RangeClampAuxOneWG";
static constexpr char AuxKernelName_MultiWG[] = "RangeClampAuxMultiWG";

// The kernel functors (MainKrn/AuxKrn) are internal to reduction.hpp and
// cannot be named here, so their sizes cannot be taken with sizeof. A named
// kernel must report the exact size (checked by a static_assert in
// handler.hpp), so the values are measured for the one configuration this test
// instantiates (basic strategy, one int reduction on a buffer, empty lambda
// capture): clang -fdump-record-layouts-simple, bits / 8. The Main and Aux
// sizes do not depend on the one-group/multi-group tag. If the functor layout
// changes, the static_assert fails to compile; update these values.
static constexpr int64_t MainKrnSize = 96;
static constexpr int64_t AuxKrnSize = 112;

// Register the kernel names the reduction looks up, as the integration header
// would in a real build. An unregistered entry point makes the lookup in
// reduction_kernel_get_info throw. The main kernels are the ones the test
// queries and inspects; the aux (second pass) kernels are instantiated too and
// need a name and a matching size for the same static_assert.
namespace sycl {
inline namespace _V1 {
namespace detail {
constexpr auto Strategy = reduction::strategy::basic;
constexpr auto Dims = 1;

template <>
struct KernelInfo<reduction::KernelEntryPoint<RangeClampName, Strategy, Dims,
                                              false, KernelOneWGTag>>
    : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return MainKernelName_OneWG; }
  static constexpr int64_t getKernelSize() { return MainKrnSize; }
};

template <>
struct KernelInfo<reduction::KernelEntryPoint<RangeClampName, Strategy, Dims,
                                              false, KernelMultipleWGTag>>
    : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return MainKernelName_MultiWG; }
  static constexpr int64_t getKernelSize() { return MainKrnSize; }
};

template <>
struct KernelInfo<reduction::KernelEntryPoint<RangeClampName, Strategy, Dims,
                                              true, KernelOneWGTag>>
    : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return AuxKernelName_OneWG; }
  static constexpr int64_t getKernelSize() { return AuxKrnSize; }
};

template <>
struct KernelInfo<reduction::KernelEntryPoint<RangeClampName, Strategy, Dims,
                                              true, KernelMultipleWGTag>>
    : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return AuxKernelName_MultiWG; }
  static constexpr int64_t getKernelSize() { return AuxKrnSize; }
};
} // namespace detail
} // namespace _V1
} // namespace sycl

// The image makes the names above known to the program manager, so
// get_kernel_id and the executable kernel bundle resolve them.
static sycl::unittest::MockDeviceImage RangeClampImgs[] = {
    sycl::unittest::generateDefaultImage(
        {MainKernelName_OneWG, MainKernelName_MultiWG, AuxKernelName_OneWG,
         AuxKernelName_MultiWG})};
static sycl::unittest::MockDeviceImageArray<1> RangeClampImgArray{
    RangeClampImgs};

namespace {

// Device-level preferred size (drives the initial work-group size).
size_t DeviceMaxWGSize = 256;
// Per-kernel limits, set by each test.
size_t OneWGLimit = 0;
size_t MultiWGLimit = 0;

std::map<ur_kernel_handle_t, std::string> KernelNames;
std::vector<std::string> WGSizeQueries;

struct Launch {
  std::string Kernel;
  size_t Global;
  size_t Local;
};
std::vector<Launch> Launches;

ur_result_t redefinedDeviceGetInfo(void *pParams) {
  auto &P = *reinterpret_cast<ur_device_get_info_params_t *>(pParams);
  auto SetValue = [&](auto Value) {
    if (*P.ppPropValue)
      *static_cast<decltype(Value) *>(*P.ppPropValue) = Value;
    if (*P.ppPropSizeRet)
      **P.ppPropSizeRet = sizeof(Value);
  };
  if (*P.ppropName == UR_DEVICE_INFO_MAX_WORK_GROUP_SIZE)
    SetValue(DeviceMaxWGSize);
  // The maximum number of concurrent work-groups is derived from these. With
  // the mock's default of 0 the group count is capped at 0 before any clamp.
  else if (*P.ppropName == UR_DEVICE_INFO_MAX_COMPUTE_UNITS)
    SetValue(uint32_t{64});
  else if (*P.ppropName == UR_DEVICE_INFO_VENDOR_ID)
    SetValue(uint32_t{0x8086});
  else if (*P.ppropName == UR_DEVICE_INFO_HOST_UNIFIED_MEMORY)
    SetValue(ur_bool_t{false});
  else if (*P.ppropName == UR_DEVICE_INFO_MAX_WORK_GROUPS_3D)
    SetValue(std::array<size_t, 3>{UINT32_MAX, 1, 1});
  return UR_RESULT_SUCCESS;
}

// urKernelGetGroupInfo and the launch only receive a kernel handle. Remember
// which kernel name each handle was created for, so the hooks below can tell
// the one-group kernel from the multi-group kernel.
ur_result_t redefinedKernelCreate(void *pParams) {
  auto Params = *static_cast<ur_kernel_create_params_t *>(pParams);
  ur_kernel_handle_t Handle = mock::createDummyHandle<ur_kernel_handle_t>();
  KernelNames[Handle] = *Params.ppKernelName;
  **Params.pphKernel = Handle;
  return UR_RESULT_SUCCESS;
}

// Backs kernel::get_info<work_group_size>, the query the clamp is based on.
// Returns the limit chosen for the kernel and records which kernels were asked,
// in order.
ur_result_t redefinedKernelGetGroupInfo(void *pParams) {
  auto &P = *reinterpret_cast<ur_kernel_get_group_info_params_t *>(pParams);
  if (*P.ppropName != UR_KERNEL_GROUP_INFO_WORK_GROUP_SIZE)
    return UR_RESULT_SUCCESS;
  const std::string &Name = KernelNames[*P.phKernel];
  WGSizeQueries.push_back(Name);
  if (*P.ppPropValue)
    *static_cast<size_t *>(*P.ppPropValue) =
        Name == MainKernelName_OneWG ? OneWGLimit : MultiWGLimit;
  if (*P.ppPropSizeRet)
    **P.ppPropSizeRet = sizeof(size_t);
  return UR_RESULT_SUCCESS;
}

// The clamp's result is the nd_range of the launch. Reductions are launched
// through urEnqueueKernelLaunchWithArgsExp, not urEnqueueKernelLaunch.
ur_result_t redefinedKernelLaunch(void *pParams) {
  auto &P =
      *reinterpret_cast<ur_enqueue_kernel_launch_with_args_exp_params_t *>(
          pParams);
  Launches.push_back({KernelNames[*P.phKernel], (*P.ppGlobalWorkSize)[0],
                      (*P.ppLocalWorkSize)[0]});
  return UR_RESULT_SUCCESS;
}

class RangeWGSizeClampTest : public ::testing::Test {
protected:
  void SetUp() override {
    KernelNames.clear();
    WGSizeQueries.clear();
    Launches.clear();
    DeviceMaxWGSize = 256;
    mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                            &redefinedDeviceGetInfo);
    mock::getCallbacks().set_replace_callback("urKernelCreate",
                                              &redefinedKernelCreate);
    // After, so the value written here is not overwritten by the mock default.
    mock::getCallbacks().set_replace_callback("urKernelGetGroupInfo",
                                              &redefinedKernelGetGroupInfo);
    mock::getCallbacks().set_before_callback("urEnqueueKernelLaunchWithArgsExp",
                                             &redefinedKernelLaunch);
  }

  // Eight work-items, one reduction. The initial work-group size is 8 (one
  // group); the one-group kernel limit decides the rest. reduction_parallel_for
  // is called directly with a name so the entry points are the registered
  // ones; queue::parallel_for would go through the same function.
  void runEightItemReduction() {
    sycl::queue Queue;
    int Out = 0;
    {
      sycl::buffer<int, 1> Buf(&Out, sycl::range<1>(1));
      Queue.submit([&](sycl::handler &CGH) {
        auto Red = sycl::reduction(Buf, CGH, sycl::plus<int>());
        sycl::detail::reduction_parallel_for<
            RangeClampName, sycl::detail::reduction::strategy::basic>(
            CGH, sycl::range<1>(8),
            sycl::ext::oneapi::experimental::empty_properties_t{}, Red,
            [=](sycl::id<1>, auto &Sum) { Sum += 1; });
      });
    }
  }

  sycl::unittest::UrMock<> Mock;
};

} // namespace

// One-group limit 4 clamps 8 items to 4 work-items per group, which is two
// groups. The multi-group limit 2 must then be applied: 4 groups of 2.
TEST_F(RangeWGSizeClampTest, MultiGroupLimitAppliedAfterOneGroupClamp) {
  OneWGLimit = 4;
  MultiWGLimit = 2;
  runEightItemReduction();

  EXPECT_EQ(WGSizeQueries, (std::vector<std::string>{MainKernelName_OneWG,
                                                     MainKernelName_MultiWG}));
  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Kernel, MainKernelName_MultiWG);
  EXPECT_EQ(Launches[0].Local, 2u);
  EXPECT_EQ(Launches[0].Global, 8u);
}

// A one-group limit above the initial size does not change the launch.
TEST_F(RangeWGSizeClampTest, LimitAboveInitialSizeIgnored) {
  OneWGLimit = 1024;
  MultiWGLimit = 1024;
  runEightItemReduction();

  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Local, 8u);
  EXPECT_EQ(Launches[0].Global, 8u);
}

// A reported limit of zero is treated as no limit.
TEST_F(RangeWGSizeClampTest, ZeroLimitIgnored) {
  OneWGLimit = 0;
  MultiWGLimit = 0;
  runEightItemReduction();

  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Local, 8u);
}

// A limit that does not divide the size gives a rounded-up group count: 8 items
// with groups of 3 need 3 groups, so the global size is 9, a multiple of the
// local size.
TEST_F(RangeWGSizeClampTest, NonDividingLimitRoundsGlobalSizeUp) {
  OneWGLimit = 3;
  MultiWGLimit = 1024;
  runEightItemReduction();

  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Local, 3u);
  EXPECT_EQ(Launches[0].Global, 9u);
  EXPECT_EQ(Launches[0].Global % Launches[0].Local, 0u);
}

// A multi-group limit is only queried when the launch has more than one group.
// With a single group the multi-group kernel is never asked, so its limit has
// no effect.
TEST_F(RangeWGSizeClampTest, MultiGroupLimitIgnoredForSingleGroup) {
  OneWGLimit = 1024;
  MultiWGLimit = 2;
  runEightItemReduction();

  EXPECT_EQ(WGSizeQueries, (std::vector<std::string>{MainKernelName_OneWG}));
  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Kernel, MainKernelName_OneWG);
  EXPECT_EQ(Launches[0].Local, 8u);
  EXPECT_EQ(Launches[0].Global, 8u);
}

// The multi-group kernel is queried after the one-group clamp, but a limit
// above the clamped size leaves that size unchanged: 2 groups of 4.
TEST_F(RangeWGSizeClampTest, MultiGroupLimitAboveClampedSizeIgnored) {
  OneWGLimit = 4;
  MultiWGLimit = 1024;
  runEightItemReduction();

  EXPECT_EQ(WGSizeQueries, (std::vector<std::string>{MainKernelName_OneWG,
                                                     MainKernelName_MultiWG}));
  ASSERT_FALSE(Launches.empty());
  EXPECT_EQ(Launches[0].Local, 4u);
  EXPECT_EQ(Launches[0].Global, 8u);
}
