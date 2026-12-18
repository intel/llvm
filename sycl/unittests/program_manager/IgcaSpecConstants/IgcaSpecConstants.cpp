//==------ IgcaSpecConstants.cpp --- Spec constants in --offload-arch mode -==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A module built in --offload-arch mode (one that carries the SYCL/igca
// metadata property set) always uses native specialization constants on Level
// Zero, even when it holds AOT-compiled native code, so the runtime must pass
// the values to the backend when it creates the program. Modules not built in
// --offload-arch mode keep today's behavior: AOT-compiled ones emulate
// specialization constants.
//
//===----------------------------------------------------------------------===//

#include <detail/device_binary_image.hpp>
#include <detail/device_image_impl.hpp>
#include <sycl/sycl.hpp>

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <gtest/gtest.h>

#include <cstring>
#include <optional>

class IgcaAotKernel;
class LegacyAotKernel;
class IgcaJitKernel;

static const sycl::specialization_id<int> SpecConst{42};

namespace sycl {
inline namespace _V1 {
namespace detail {
template <>
struct KernelInfo<IgcaAotKernel> : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return "IgcaSpecConsts_IgcaAot"; }
};
template <>
struct KernelInfo<LegacyAotKernel> : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return "IgcaSpecConsts_LegacyAot"; }
};
template <>
struct KernelInfo<IgcaJitKernel> : public unittest::MockKernelInfoBase {
  static constexpr const char *getName() { return "IgcaSpecConsts_IgcaJit"; }
};

template <> const char *get_spec_constant_symbolic_ID<SpecConst>() {
  return "IgcaSpecConsts_SC";
}
} // namespace detail
} // namespace _V1
} // namespace sycl

static constexpr uint32_t SpecConstID = 7;

static sycl::unittest::MockDeviceImage generateImage(const char *KernelName,
                                                     uint8_t Format,
                                                     const char *Target,
                                                     bool IsIgcaModule) {
  using namespace sycl::unittest;

  std::vector<char> SpecConstData;
  MockProperty SC = makeSpecConstant<int>(SpecConstData, "IgcaSpecConsts_SC",
                                          {SpecConstID}, {0}, {42});
  MockPropertySet PropSet;
  addSpecConstants({SC}, std::move(SpecConstData), PropSet);

  if (IsIgcaModule) {
    std::vector<char> Value(sizeof(uint32_t), 0);
    Value[0] = 1;
    PropSet.insert(
        __SYCL_PROPERTY_SET_SYCL_IGCA_METADATA,
        MockProperty("isIgcaModule", Value, SYCL_PROPERTY_TYPE_UINT32));
  }

  return MockDeviceImage(Format, Target, /*CompileOptions=*/"",
                         /*LinkOptions=*/"",
                         std::vector<unsigned char>{1, 2, 3},
                         makeEmptyKernels({KernelName}), std::move(PropSet));
}

static sycl::unittest::MockDeviceImage Imgs[] = {
    generateImage("IgcaSpecConsts_IgcaAot", SYCL_DEVICE_BINARY_TYPE_NATIVE,
                  __SYCL_DEVICE_BINARY_TARGET_SPIR64_GEN,
                  /*IsIgcaModule=*/true),
    generateImage("IgcaSpecConsts_LegacyAot", SYCL_DEVICE_BINARY_TYPE_NATIVE,
                  __SYCL_DEVICE_BINARY_TARGET_SPIR64_GEN,
                  /*IsIgcaModule=*/false),
    // A JIT-only module built in --offload-arch mode for several IGCA targets
    // is a native-format fat binary from ocloc, even though it holds only
    // SPIR-V sub-modules.
    generateImage("IgcaSpecConsts_IgcaJit", SYCL_DEVICE_BINARY_TYPE_NATIVE,
                  __SYCL_DEVICE_BINARY_TARGET_SPIR64,
                  /*IsIgcaModule=*/true)};
static sycl::unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

namespace {
// Value passed for SpecConstID through urProgramSetSpecializationConstants, if
// any, and whether it was passed before the program was built.
std::optional<int> PassedValue;
bool PassedBeforeBuild = false;
bool ProgramBuilt = false;

void resetCapture() {
  PassedValue.reset();
  PassedBeforeBuild = false;
  ProgramBuilt = false;
}

ur_result_t redefinedProgramSetSpecializationConstants(void *pParams) {
  auto Params =
      *static_cast<ur_program_set_specialization_constants_params_t *>(pParams);
  for (uint32_t I = 0; I < *Params.pcount; ++I) {
    const ur_specialization_constant_info_t &Info =
        (*Params.ppSpecConstants)[I];
    if (Info.id != SpecConstID)
      continue;
    int Value = 0;
    std::memcpy(&Value, Info.pValue, sizeof(Value));
    PassedValue = Value;
    PassedBeforeBuild = !ProgramBuilt;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedProgramBuild(void *) {
  ProgramBuilt = true;
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedDeviceGetInfo(void *pParams) {
  auto Params = *static_cast<ur_device_get_info_params_t *>(pParams);
  if (*Params.ppropName == UR_DEVICE_INFO_TYPE && *Params.ppPropValue)
    *static_cast<ur_device_type_t *>(*Params.ppPropValue) = UR_DEVICE_TYPE_GPU;
  return UR_RESULT_SUCCESS;
}

void setupCallbacks() {
  resetCapture();
  mock::getCallbacks().set_before_callback(
      "urProgramSetSpecializationConstants",
      &redefinedProgramSetSpecializationConstants);
  mock::getCallbacks().set_before_callback("urProgramBuild",
                                           &redefinedProgramBuild);
  mock::getCallbacks().set_before_callback("urProgramBuildExp",
                                           &redefinedProgramBuild);
  mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                          &redefinedDeviceGetInfo);
}

// Submits KernelT with a non-default value for SpecConst through the handler.
template <typename KernelT> void submitWithSpecConst(int Value) {
  sycl::queue Q;
  Q.submit([&](sycl::handler &CGH) {
     CGH.set_specialization_constant<SpecConst>(Value);
     CGH.single_task<KernelT>([] {});
   }).wait();
}

template <typename KernelT> bool isNativeInExecutableBundle() {
  sycl::queue Q;
  auto Bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      Q.get_context(), {Q.get_device()}, {sycl::get_kernel_id<KernelT>()});
  return Bundle.native_specialization_constant();
}

// Wraps one of the registered mock images in a fresh RTDeviceBinaryImage.
class ImageView {
public:
  explicit ImageView(sycl::unittest::MockDeviceImage &Mock)
      : MStruct(Mock.convertToNativeType()), MImage(&MStruct) {}
  const sycl::detail::RTDeviceBinaryImage &get() const { return MImage; }

private:
  sycl_device_binary_struct MStruct;
  sycl::detail::RTDeviceBinaryImage MImage;
};
} // namespace

TEST(IgcaSpecConstants, ImageSupportsSpecConstants) {
  using sycl::backend;
  ImageView IgcaAot{Imgs[0]};
  ImageView LegacyAot{Imgs[1]};
  ImageView IgcaJit{Imgs[2]};

  EXPECT_TRUE(IgcaAot.get().isIgcaImage());
  EXPECT_FALSE(LegacyAot.get().isIgcaImage());
  EXPECT_TRUE(IgcaJit.get().isIgcaImage());

  EXPECT_TRUE(
      IgcaAot.get().supportsSpecConstants(backend::ext_oneapi_level_zero));
  EXPECT_TRUE(
      IgcaJit.get().supportsSpecConstants(backend::ext_oneapi_level_zero));
  EXPECT_FALSE(IgcaAot.get().supportsSpecConstants(backend::opencl));

  // Modules not built in --offload-arch mode are unchanged: a native image
  // cannot take specialization constant values on any backend.
  EXPECT_FALSE(
      LegacyAot.get().supportsSpecConstants(backend::ext_oneapi_level_zero));
  EXPECT_FALSE(LegacyAot.get().supportsSpecConstants(backend::opencl));
}

TEST(IgcaSpecConstants, AotValueIsPassedToBackendOnLevelZero) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  setupCallbacks();

  submitWithSpecConst<IgcaAotKernel>(80);

  ASSERT_TRUE(PassedValue.has_value());
  EXPECT_EQ(*PassedValue, 80);
  EXPECT_TRUE(PassedBeforeBuild);
}

TEST(IgcaSpecConstants, AotIsNativeOnLevelZero) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  setupCallbacks();

  EXPECT_TRUE(isNativeInExecutableBundle<IgcaAotKernel>());
}

TEST(IgcaSpecConstants, JitValueIsPassedToBackendOnLevelZero) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  setupCallbacks();

  submitWithSpecConst<IgcaJitKernel>(81);

  ASSERT_TRUE(PassedValue.has_value());
  EXPECT_EQ(*PassedValue, 81);
  EXPECT_TRUE(PassedBeforeBuild);
}

TEST(IgcaSpecConstants, LegacyAotStaysEmulated) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  setupCallbacks();

  submitWithSpecConst<LegacyAotKernel>(80);
  EXPECT_FALSE(PassedValue.has_value());
  EXPECT_FALSE(isNativeInExecutableBundle<LegacyAotKernel>());
}

namespace {
ur_result_t redefinedProgramBuildFailsWithSpecConsts(void *) {
  ProgramBuilt = true;
  // As when the SPIR-V sub-module needed to apply non-default values was
  // dropped via --no-offload-embed-virtual-arch.
  return PassedValue ? UR_RESULT_ERROR_PROGRAM_BUILD_FAILURE
                     : UR_RESULT_SUCCESS;
}
} // namespace

// If the backend cannot apply non-default values to AOT-compiled code, it
// fails the build, and the failure must reach the user as an exception.
TEST(IgcaSpecConstants, AotBuildFailureIsReported) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  setupCallbacks();
  mock::getCallbacks().set_replace_callback(
      "urProgramBuild", &redefinedProgramBuildFailsWithSpecConsts);
  mock::getCallbacks().set_replace_callback(
      "urProgramBuildExp", &redefinedProgramBuildFailsWithSpecConsts);

  EXPECT_THROW(submitWithSpecConst<IgcaAotKernel>(82), sycl::exception);
  ASSERT_TRUE(PassedValue.has_value());
  EXPECT_EQ(*PassedValue, 82);
}
