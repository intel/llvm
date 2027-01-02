//==---- passing_link_and_compile_options.cpp --- Test for passing link and
// compile options for online linker and compiler ---------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include <sycl/sycl.hpp>

#include <sycl/detail/defines_elementary.hpp>

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <gtest/gtest.h>

std::string current_link_options, current_compile_options, current_build_opts;

class EAMTestKernel1;
constexpr const char EAMTestKernelName1[] = "LinkCompileTestKernel1";
constexpr unsigned EAMTestKernelNumArgs1 = 4;

class EAMTestKernel2;
constexpr const char EAMTestKernelName2[] = "LinkCompileTestKernel2";
constexpr unsigned EAMTestKernelNumArgs2 = 4;

class EAMTestKernel3;
constexpr const char EAMTestKernelName3[] = "LinkCompileTestKernel3";
constexpr unsigned EAMTestKernelNumArgs3 = 4;

class EAMTestKernel4;
constexpr const char EAMTestKernelName4[] = "LinkCompileTestKernel4";
constexpr unsigned EAMTestKernelNumArgs4 = 4;

namespace sycl {
inline namespace _V1 {
namespace detail {
template <>
struct KernelInfo<EAMTestKernel1> : public unittest::MockKernelInfoBase {
  static constexpr unsigned getNumParams() { return EAMTestKernelNumArgs1; }
  static constexpr const char *getName() { return EAMTestKernelName1; }
};

template <>
struct KernelInfo<EAMTestKernel2> : public unittest::MockKernelInfoBase {
  static constexpr unsigned getNumParams() { return EAMTestKernelNumArgs2; }
  static constexpr const char *getName() { return EAMTestKernelName2; }
};

template <>
struct KernelInfo<EAMTestKernel3> : public unittest::MockKernelInfoBase {
  static constexpr unsigned getNumParams() { return EAMTestKernelNumArgs3; }
  static constexpr const char *getName() { return EAMTestKernelName3; }
};

template <>
struct KernelInfo<EAMTestKernel4> : public unittest::MockKernelInfoBase {
  static constexpr unsigned getNumParams() { return EAMTestKernelNumArgs4; }
  static constexpr const char *getName() { return EAMTestKernelName4; }
};

} // namespace detail
} // namespace _V1
} // namespace sycl

template <typename T>
static sycl::unittest::MockDeviceImage
generateEAMTestKernelImage(std::string _cmplOptions, std::string _lnkOptions) {
  using namespace sycl::unittest;

  std::vector<unsigned char> KernelEAM1{0b00000101};
  MockProperty EAMKernelPOI =
      makeKernelParamOptInfo(sycl::detail::KernelInfo<T>::getName(),
                             EAMTestKernelNumArgs1, KernelEAM1);
  std::vector<MockProperty> ImgKPOI{std::move(EAMKernelPOI)};

  MockPropertySet PropSet;
  PropSet.insert(__SYCL_PROPERTY_SET_KERNEL_PARAM_OPT_INFO, std::move(ImgKPOI));

  std::vector<unsigned char> Bin{0, 1, 2, 3, 4, 5}; // Random data

  std::vector<MockOffloadEntry> Entries =
      makeEmptyKernels({sycl::detail::KernelInfo<T>::getName()});

  MockDeviceImage Img{SYCL_DEVICE_BINARY_TYPE_SPIRV,      // Format
                      __SYCL_DEVICE_BINARY_TARGET_SPIR64, // DeviceTargetSpec
                      _cmplOptions,                       // Compile options
                      _lnkOptions,                        // Link options
                      std::move(Bin),
                      std::move(Entries),
                      std::move(PropSet)};
  return Img;
}

inline ur_result_t redefinedProgramLink(void *pParams) {
  auto params = *static_cast<ur_program_link_exp_params_t *>(pParams);
  assert(*params.ppOptions != nullptr);
  auto add_link_opts = std::string(*params.ppOptions);
  if (!add_link_opts.empty()) {
    if (!current_link_options.empty())
      current_link_options += " ";
    current_link_options += std::string(*params.ppOptions);
  }
  return UR_RESULT_SUCCESS;
}

inline ur_result_t redefinedProgramCompile(void *pParams) {
  auto params = *static_cast<ur_program_compile_exp_params_t *>(pParams);
  assert(*params.ppOptions != nullptr);
  auto add_compile_opts = std::string(*params.ppOptions);
  if (!add_compile_opts.empty()) {
    if (!current_compile_options.empty())
      current_compile_options += " ";
    current_compile_options += std::string(*params.ppOptions);
  }
  return UR_RESULT_SUCCESS;
}

inline ur_result_t redefinedProgramBuild(void *pParams) {
  auto params = *static_cast<ur_program_build_exp_params_t *>(pParams);
  assert(*params.ppOptions != nullptr);
  current_build_opts = std::string(*params.ppOptions);
  return UR_RESULT_SUCCESS;
}

TEST(Link_Compile_Options, compile_link_Options_Test_empty_options) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_before_callback("urProgramCompileExp",
                                           &redefinedProgramCompile);
  mock::getCallbacks().set_before_callback("urProgramLinkExp",
                                           &redefinedProgramLink);
  const sycl::device Dev = Plt.get_devices()[0];
  current_link_options.clear();
  current_compile_options.clear();
  std::string expected_options = "";
  static sycl::unittest::MockDeviceImage DevImage =
      generateEAMTestKernelImage<EAMTestKernel1>(expected_options,
                                                 expected_options);
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray_{&DevImage};
  auto KernelID_1 = sycl::get_kernel_id<EAMTestKernel1>();
  sycl::queue Queue{Dev};
  const sycl::context Ctx = Queue.get_context();
  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev},
                                                         {KernelID_1});
  auto BundleObj = sycl::compile(KernelBundle);
  sycl::link(BundleObj);
  EXPECT_EQ(expected_options, current_link_options);
  EXPECT_EQ(expected_options, current_compile_options);
}

TEST(Link_Compile_Options, compile_link_Options_Test_filled_options) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_before_callback("urProgramCompileExp",
                                           &redefinedProgramCompile);
  mock::getCallbacks().set_before_callback("urProgramLinkExp",
                                           &redefinedProgramLink);
  const sycl::device Dev = Plt.get_devices()[0];
  current_link_options.clear();
  current_compile_options.clear();
  std::string expected_compile_options_1 =
                  "-cl-opt-disable -cl-fp32-correctly-rounded-divide-sqrt",
              expected_link_options_1 =
                  "-cl-denorms-are-zero -cl-no-signed-zeros";
  static sycl::unittest::MockDeviceImage DevImage_1 =
      generateEAMTestKernelImage<EAMTestKernel2>(expected_compile_options_1,
                                                 expected_link_options_1);

  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage_1};
  auto KernelID_1 = sycl::get_kernel_id<EAMTestKernel2>();
  sycl::queue Queue{Dev};
  const sycl::context Ctx = Queue.get_context();
  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev},
                                                         {KernelID_1});
  auto BundleObj = sycl::compile(KernelBundle);
  sycl::link(BundleObj);
  EXPECT_EQ(expected_link_options_1, current_link_options);
  EXPECT_EQ(expected_compile_options_1, current_compile_options);
}

// According to kernel_bundle_impl.hpp:205 sycl::link now is not linking
// any two device images together
// TODO : Add check for linking 2 device images together when implemented.

TEST(Link_Compile_Options, check_sycl_build) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_before_callback("urProgramCompileExp",
                                           &redefinedProgramCompile);
  mock::getCallbacks().set_before_callback("urProgramLinkExp",
                                           &redefinedProgramLink);
  mock::getCallbacks().set_before_callback("urProgramBuildExp",
                                           &redefinedProgramBuild);
  const sycl::device Dev = Plt.get_devices()[0];
  current_link_options.clear();
  current_compile_options.clear();
  std::string expected_compile_options = "-cl-opt-disable",
              expected_link_options = "-cl-denorms-are-zero";
  static sycl::unittest::MockDeviceImage DevImage =
      generateEAMTestKernelImage<EAMTestKernel3>(expected_compile_options,
                                                 expected_link_options);
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray{&DevImage};
  auto KernelID = sycl::get_kernel_id<EAMTestKernel3>();
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};
  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev},
                                                         {KernelID});
  sycl::build(KernelBundle);
  EXPECT_EQ(expected_compile_options + " " + expected_link_options,
            current_build_opts);
}

// Mimics the OpenCL adapter's urPlatformGetBackendOption mapping.
inline ur_result_t redefinedPlatformGetBackendOption(void *pParams) {
  auto params =
      reinterpret_cast<ur_platform_get_backend_option_params_t *>(pParams);
  std::string_view Opt = *params->ppFrontendOption;
  if (Opt == "-ftarget-compile-fast")
    **params->pppPlatformOption =
        "-igc_opts 'PartitionUnit=1,SubroutineThreshold=50000'";
  else if (Opt == "-foffload-fp32-prec-div" ||
           Opt == "-foffload-fp32-prec-sqrt")
    **params->pppPlatformOption = "-cl-fp32-correctly-rounded-divide-sqrt";
  else
    **params->pppPlatformOption = "";
  return UR_RESULT_SUCCESS;
}

// Reproducer for intel/llvm#23373 (CMPLRLLVM-78655): the runtime maps only the
// first instance of each frontend option; repeated instances are forwarded
// as-is to the backend JIT compiler.
TEST(Link_Compile_Options, repeated_frontend_options_are_all_mapped) {
  sycl::unittest::UrMock<> Mock;
  sycl::platform Plt = sycl::platform();
  mock::getCallbacks().set_before_callback("urProgramBuildExp",
                                           &redefinedProgramBuild);
  mock::getCallbacks().set_replace_callback("urPlatformGetBackendOption",
                                            &redefinedPlatformGetBackendOption);
  const sycl::device Dev = Plt.get_devices()[0];
  current_build_opts.clear();
  // Each option appears twice, as produced by the new offload driver (once from
  // image metadata, once from clang-linker-wrapper arguments).
  std::string compile_options =
      "-ftarget-compile-fast -foffload-fp32-prec-div -foffload-fp32-prec-sqrt "
      "-ftarget-compile-fast -foffload-fp32-prec-div -foffload-fp32-prec-sqrt";
  static sycl::unittest::MockDeviceImage DevImage =
      generateEAMTestKernelImage<EAMTestKernel4>(compile_options, "");
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray{&DevImage};
  auto KernelID = sycl::get_kernel_id<EAMTestKernel4>();
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};
  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(Ctx, {Dev},
                                                         {KernelID});
  sycl::build(KernelBundle);
  // No clang driver option may reach the backend.
  EXPECT_EQ(current_build_opts.find("-ftarget-compile-fast"), std::string::npos)
      << current_build_opts;
  EXPECT_EQ(current_build_opts.find("-foffload-fp32-prec-div"),
            std::string::npos)
      << current_build_opts;
  EXPECT_EQ(current_build_opts.find("-foffload-fp32-prec-sqrt"),
            std::string::npos)
      << current_build_opts;
  // All four fp32-prec options must have been mapped.
  size_t Count = 0;
  for (size_t Pos = 0;
       (Pos = current_build_opts.find("-cl-fp32-correctly-rounded-divide-sqrt",
                                      Pos)) != std::string::npos;
       ++Pos)
    ++Count;
  EXPECT_EQ(Count, 4u) << current_build_opts;
}

class EAMTestKernel5;
constexpr const char EAMTestKernelName5[] = "LinkCompileTestKernel5";

namespace sycl {
inline namespace _V1 {
namespace detail {
template <>
struct KernelInfo<EAMTestKernel5> : public unittest::MockKernelInfoBase {
  static constexpr unsigned getNumParams() { return EAMTestKernelNumArgs1; }
  static constexpr const char *getName() { return EAMTestKernelName5; }
};
} // namespace detail
} // namespace _V1
} // namespace sycl

struct RegAllocModeCase {
  uint32_t IPVersion;
  uint32_t DeviceID;
  // The backend option expected in the build options, or empty for none.
  std::string ExpectedOption;
};

// Check that -ftarget-register-alloc-mode=<device>:<option> passes <option> to
// the backend only on a matching Intel GPU. Each device in the image has its
// own option value, so the test can tell which entry was applied.
class TargetRegisterAllocModeTest
    : public ::testing::TestWithParam<RegAllocModeCase> {
protected:
  static ur_result_t afterDeviceGetInfo(void *pParams) {
    auto &Info = *static_cast<ur_device_get_info_params_t *>(pParams);
    uint32_t Value = 0;
    switch (*Info.ppropName) {
    case UR_DEVICE_INFO_IP_VERSION:
      Value = GetParam().IPVersion;
      break;
    case UR_DEVICE_INFO_DEVICE_ID:
      Value = GetParam().DeviceID;
      break;
    case UR_DEVICE_INFO_VENDOR_ID:
      Value = 0x8086;
      break;
    default:
      return UR_RESULT_SUCCESS;
    }
    if (*Info.ppPropValue)
      *static_cast<uint32_t *>(*Info.ppPropValue) = Value;
    if (*Info.ppPropSizeRet)
      **Info.ppPropSizeRet = sizeof(uint32_t);
    return UR_RESULT_SUCCESS;
  }
};

TEST_P(TargetRegisterAllocModeTest, OptionReachesOnlyMatchingDevice) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                          &afterDeviceGetInfo);
  mock::getCallbacks().set_before_callback("urProgramBuildExp",
                                           &redefinedProgramBuild);
  current_build_opts.clear();
  static sycl::unittest::MockDeviceImage DevImage =
      generateEAMTestKernelImage<EAMTestKernel5>(
          "-ftarget-register-alloc-mode=pvc:-pvc-grf "
          "-ftarget-register-alloc-mode=bmg_g21:-bmg-g21-grf "
          "-ftarget-register-alloc-mode=bmg_g31:-bmg-g31-grf "
          "-ftarget-register-alloc-mode=cri:-cri-grf",
          "");
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray{&DevImage};
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::kernel_bundle KernelBundle =
      sycl::get_kernel_bundle<sycl::bundle_state::input>(
          Ctx, {Dev}, {sycl::get_kernel_id<EAMTestKernel5>()});
  sycl::build(KernelBundle);

  EXPECT_EQ(current_build_opts.find("-ftarget-register-alloc-mode"),
            std::string::npos)
      << current_build_opts;
  for (const char *Option :
       {"-pvc-grf", "-bmg-g21-grf", "-bmg-g31-grf", "-cri-grf"}) {
    bool Expected = GetParam().ExpectedOption == Option;
    EXPECT_EQ(current_build_opts.find(Option) != std::string::npos, Expected)
        << Option << " in: " << current_build_opts;
  }
}

INSTANTIATE_TEST_SUITE_P(
    IntelGPUs, TargetRegisterAllocModeTest,
    ::testing::Values(
        // PVC is matched by device ID, the others by architecture.
        RegAllocModeCase{0x030f0007, 0x0BD5, "-pvc-grf"},
        RegAllocModeCase{0x05004004, 0, "-bmg-g21-grf"},
        RegAllocModeCase{0x05008000, 0, "-bmg-g31-grf"},
        RegAllocModeCase{0x08c2c000, 0, "-cri-grf"},
        // NVL-P is in the same xe3p family as CRI, but is not supported.
        RegAllocModeCase{0x08c28004, 0, ""},
        // LNL is not supported.
        RegAllocModeCase{0x05010004, 0, ""}));
