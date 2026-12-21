// Checks how the runtime handles the placeholder image the compiler emits when
// the AOT compile target does not support the requirements of a kernel: the
// kernel is reported as not supported instead of unknown, and an image for
// another target is still used when one exists.

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <sycl/kernel_bundle.hpp>

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

using namespace sycl;

class PlaceholderOnlyKernel;
class PlaceholderAndSPIRVKernel;

MOCK_INTEGRATION_HEADER(PlaceholderOnlyKernel)
MOCK_INTEGRATION_HEADER(PlaceholderAndSPIRVKernel)

static sycl::unittest::MockDeviceImage
generatePlaceholderImage(const std::string &KernelName) {
  using namespace sycl::unittest;
  const std::string CompileTarget = "spir64_x86_64";
  std::vector<char> TargetData(8 + CompileTarget.size());
  std::copy(CompileTarget.begin(), CompileTarget.end(), TargetData.data() + 8);
  std::vector<char> FlagData(sizeof(uint32_t));
  FlagData[0] = 1;

  std::vector<MockProperty> Requirements;
  Requirements.emplace_back("compile_target", TargetData,
                            SYCL_PROPERTY_TYPE_BYTE_ARRAY);
  Requirements.emplace_back("unsupported_by_compile_target", FlagData,
                            SYCL_PROPERTY_TYPE_UINT32);
  MockPropertySet PropSet;
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_DEVICE_REQUIREMENTS,
                 std::move(Requirements));

  std::vector<unsigned char> Bin(KernelName.begin(), KernelName.end());
  Bin.push_back(0);
  return MockDeviceImage{SYCL_DEVICE_BINARY_TYPE_NATIVE,
                         __SYCL_DEVICE_BINARY_TARGET_SPIR64_X86_64,
                         "",
                         "",
                         std::move(Bin),
                         makeEmptyKernels({KernelName}),
                         std::move(PropSet)};
}

static sycl::unittest::MockDeviceImage Imgs[] = {
    generatePlaceholderImage("PlaceholderOnlyKernel"),
    generatePlaceholderImage("PlaceholderAndSPIRVKernel"),
    sycl::unittest::generateDefaultImage({"PlaceholderAndSPIRVKernel"})};
static sycl::unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

static int NumProgramsCreated = 0;
static ur_result_t redefinedProgramCreate(void *) {
  ++NumProgramsCreated;
  return UR_RESULT_SUCCESS;
}
static std::vector<std::string> CreatedWithIL;
static ur_result_t redefinedProgramCreateWithIL(void *pParams) {
  auto Params = *static_cast<ur_program_create_with_il_params_t *>(pParams);
  CreatedWithIL.push_back(reinterpret_cast<const char *>(*Params.ppIL));
  return redefinedProgramCreate(pParams);
}

static ur_result_t redefinedDeviceGetInfo(void *pParams) {
  auto Params = *static_cast<ur_device_get_info_params_t *>(pParams);
  // A CPU device of the x86_64 architecture, so it matches the placeholders.
  if (*Params.ppropName == UR_DEVICE_INFO_TYPE && *Params.ppPropValue)
    *static_cast<ur_device_type_t *>(*Params.ppPropValue) = UR_DEVICE_TYPE_CPU;
  if (*Params.ppropName == UR_DEVICE_INFO_IP_VERSION && *Params.ppPropValue)
    *static_cast<uint32_t *>(*Params.ppPropValue) = 0;
  return UR_RESULT_SUCCESS;
}

// Like a CPU backend, prefer native x86_64 code over SPIR-V.
static ur_result_t redefinedDeviceSelectBinary(void *pParams) {
  auto Params = *static_cast<ur_device_select_binary_params_t *>(pParams);
  uint32_t Selected = *Params.pNumBinaries;
  for (uint32_t I = 0; I < *Params.pNumBinaries; ++I) {
    const char *Target = (*Params.ppBinaries)[I].pDeviceTargetSpec;
    if (strcmp(Target, UR_DEVICE_BINARY_TARGET_SPIRV64_X86_64) == 0) {
      Selected = I;
      break;
    }
    if (strcmp(Target, UR_DEVICE_BINARY_TARGET_SPIRV64) == 0)
      Selected = I;
  }
  if (Selected == *Params.pNumBinaries)
    return UR_RESULT_ERROR_INVALID_BINARY;
  **Params.ppSelectedBinary = Selected;
  return UR_RESULT_SUCCESS;
}

class UnsupportedByCompileTargetTest : public testing::Test {
protected:
  sycl::unittest::UrMock<> Mock;
  UnsupportedByCompileTargetTest() {
    NumProgramsCreated = 0;
    CreatedWithIL.clear();
    mock::getCallbacks().set_before_callback("urProgramCreateWithBinary",
                                             &redefinedProgramCreate);
    mock::getCallbacks().set_before_callback("urProgramCreateWithIL",
                                             &redefinedProgramCreateWithIL);
    mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                            &redefinedDeviceGetInfo);
    mock::getCallbacks().set_after_callback("urDeviceSelectBinary",
                                            &redefinedDeviceSelectBinary);
  }
};

TEST_F(UnsupportedByCompileTargetTest, PlaceholderOnly) {
  queue Q;
  EXPECT_FALSE(sycl::is_compatible<PlaceholderOnlyKernel>(Q.get_device()));
  try {
    Q.single_task<PlaceholderOnlyKernel>([]() {});
    FAIL() << "Expected a kernel_not_supported exception";
  } catch (sycl::exception &E) {
    EXPECT_EQ(E.code(), sycl::errc::kernel_not_supported);
    EXPECT_NE(std::string(E.what()).find("'spir64_x86_64'"), std::string::npos)
        << E.what();
  }
  EXPECT_EQ(NumProgramsCreated, 0);
}

TEST_F(UnsupportedByCompileTargetTest, PlaceholderAndSPIRV) {
  queue Q;
  EXPECT_TRUE(sycl::is_compatible<PlaceholderAndSPIRVKernel>(Q.get_device()));
  Q.single_task<PlaceholderAndSPIRVKernel>([]() {});
  ASSERT_EQ(NumProgramsCreated, 1);
  ASSERT_EQ(CreatedWithIL.size(), 1U);
  EXPECT_EQ(CreatedWithIL.back(), "PlaceholderAndSPIRVKernel");
}
