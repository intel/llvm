// Checks that kernels in IGCA images, which have the "spirv64" target, are
// launched on Level Zero GPUs only: an IL image is created from IL, a native
// image from binary. Also checks that a device_image_scope device_global in an
// IGCA image can be copied to before its program is built, and that IGCA
// images are checked with urDeviceCheckBinaryCompatibilityExp.

#include <sycl/sycl.hpp>

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <vector>

class Spirv64JITKernel;
class Spirv64AOTKernel;
class Spirv64DeviceGlobalKernel;
class Spirv64IncompatibleKernel;
class Spirv64CheckUnsupportedKernel;
class Spirv64CheckCachedKernel;
class Spirv64CheckFailedKernel;
MOCK_INTEGRATION_HEADER(Spirv64JITKernel)
MOCK_INTEGRATION_HEADER(Spirv64AOTKernel)
MOCK_INTEGRATION_HEADER(Spirv64DeviceGlobalKernel)
MOCK_INTEGRATION_HEADER(Spirv64IncompatibleKernel)
MOCK_INTEGRATION_HEADER(Spirv64CheckUnsupportedKernel)
MOCK_INTEGRATION_HEADER(Spirv64CheckCachedKernel)
MOCK_INTEGRATION_HEADER(Spirv64CheckFailedKernel)

sycl::ext::oneapi::experimental::device_global<
    int, decltype(sycl::ext::oneapi::experimental::properties(
             sycl::ext::oneapi::experimental::device_image_scope))>
    Spirv64DeviceGlobal;

namespace {

constexpr unsigned char JITImageId = 0xA1;
constexpr unsigned char AOTImageId = 0xA2;
constexpr unsigned char DeviceGlobalImageId = 0xA3;
constexpr unsigned char IncompatibleImageId = 0xA4;
constexpr unsigned char CheckUnsupportedImageId = 0xA5;
constexpr unsigned char CheckCachedImageId = 0xA6;
constexpr unsigned char CheckFailedImageId = 0xA7;
constexpr const char *DeviceGlobalName = "Spirv64DeviceGlobal";

sycl::unittest::MockPropertySet makeIgcaMetadata() {
  std::vector<char> Storage(sizeof(uint32_t), 0);
  Storage[0] = 1;
  std::vector<sycl::unittest::MockProperty> Props;
  Props.emplace_back("isIgcaModule", Storage, SYCL_PROPERTY_TYPE_UINT32);
  sycl::unittest::MockPropertySet PropSet;
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_IGCA_METADATA, std::move(Props));
  return PropSet;
}

sycl::unittest::MockDeviceImage
makeImage(const char *KernelName, sycl_device_binary_type Format,
          unsigned char ImageId,
          sycl::unittest::MockPropertySet PropSet = makeIgcaMetadata()) {
  return {Format,
          __SYCL_DEVICE_BINARY_TARGET_SPIRV64,
          /*CompileOptions=*/"",
          /*LinkOptions=*/"",
          std::vector<unsigned char>{ImageId},
          sycl::unittest::makeEmptyKernels({KernelName}),
          std::move(PropSet)};
}

sycl::unittest::MockDeviceImage makeDeviceGlobalImage() {
  // Mimic the integration header.
  sycl::detail::device_global_map::add(&Spirv64DeviceGlobal, DeviceGlobalName);

  sycl::unittest::MockPropertySet PropSet = makeIgcaMetadata();
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_DEVICE_GLOBALS,
                 std::vector<sycl::unittest::MockProperty>{
                     sycl::unittest::makeDeviceGlobalInfo(
                         DeviceGlobalName, sizeof(int), /*IsDeviceImageScoped=*/
                         1)});
  return makeImage("Spirv64DeviceGlobalKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV,
                   DeviceGlobalImageId, std::move(PropSet));
}

sycl::unittest::MockDeviceImage Imgs[] = {
    makeImage("Spirv64JITKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV, JITImageId),
    makeImage("Spirv64AOTKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE, AOTImageId),
    makeDeviceGlobalImage(),
    // The compatibility of an image is cached per device, and the mock device
    // is the same in all tests, so each compatibility test has its own image.
    makeImage("Spirv64IncompatibleKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV,
              IncompatibleImageId),
    makeImage("Spirv64CheckUnsupportedKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE,
              CheckUnsupportedImageId),
    makeImage("Spirv64CheckCachedKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE,
              CheckCachedImageId),
    makeImage("Spirv64CheckFailedKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE,
              CheckFailedImageId)};
sycl::unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

int ILImage = -1;
int BinaryImage = -1;

struct CompatibilityCheck {
  unsigned char ImageId;
  ur_exp_device_binary_format_t Format;
};
std::vector<CompatibilityCheck> CompatibilityChecks;
ur_result_t CompatibilityCheckResult = UR_RESULT_SUCCESS;
ur_bool_t IsCompatible = true;

// Like the real adapters, reject images with an unknown target.
ur_result_t redefinedDeviceSelectBinary(void *pParams) {
  auto Params = *static_cast<ur_device_select_binary_params_t *>(pParams);
  for (uint32_t I = 0; I < *Params.pNumBinaries; ++I) {
    if (strcmp((*Params.ppBinaries)[I].pDeviceTargetSpec,
               UR_DEVICE_BINARY_TARGET_UNKNOWN) != 0) {
      **Params.ppSelectedBinary = I;
      return UR_RESULT_SUCCESS;
    }
  }
  **Params.ppSelectedBinary = std::numeric_limits<uint32_t>::max();
  return UR_RESULT_ERROR_INVALID_BINARY;
}

ur_result_t afterProgramCreateWithIL(void *pParams) {
  auto Params = *static_cast<ur_program_create_with_il_params_t *>(pParams);
  ILImage = *static_cast<const unsigned char *>(*Params.ppIL);
  return UR_RESULT_SUCCESS;
}

ur_result_t afterProgramCreateWithBinary(void *pParams) {
  auto Params = *static_cast<ur_program_create_with_binary_params_t *>(pParams);
  BinaryImage = (*Params.pppBinaries)[0][0];
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedDeviceCheckBinaryCompatibilityExp(void *pParams) {
  auto Params =
      *static_cast<ur_device_check_binary_compatibility_exp_params_t *>(
          pParams);
  CompatibilityChecks.push_back(
      {*static_cast<const unsigned char *>(*Params.ppBinary), *Params.pformat});
  if (CompatibilityCheckResult == UR_RESULT_SUCCESS)
    **Params.ppIsCompatible = IsCompatible;
  return CompatibilityCheckResult;
}

void setCallbacks() {
  ILImage = BinaryImage = -1;
  CompatibilityChecks.clear();
  CompatibilityCheckResult = UR_RESULT_SUCCESS;
  IsCompatible = true;
  mock::getCallbacks().set_replace_callback(
      "urDeviceCheckBinaryCompatibilityExp",
      &redefinedDeviceCheckBinaryCompatibilityExp);
  mock::getCallbacks().set_replace_callback("urDeviceSelectBinary",
                                            &redefinedDeviceSelectBinary);
  mock::getCallbacks().set_after_callback("urProgramCreateWithIL",
                                          &afterProgramCreateWithIL);
  mock::getCallbacks().set_after_callback("urProgramCreateWithBinary",
                                          &afterProgramCreateWithBinary);
}

class Spirv64TargetTest : public ::testing::Test {
protected:
  void SetUp() override { setCallbacks(); }

  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
};

TEST_F(Spirv64TargetTest, SPIRVImage) {
  sycl::queue Q;
  Q.single_task<Spirv64JITKernel>([] {}).wait();

  EXPECT_EQ(ILImage, JITImageId);
  EXPECT_EQ(BinaryImage, -1);
}

TEST_F(Spirv64TargetTest, NativeImage) {
  sycl::queue Q;
  Q.single_task<Spirv64AOTKernel>([] {}).wait();

  EXPECT_EQ(BinaryImage, AOTImageId);
  EXPECT_EQ(ILImage, -1);
}

// The program for a device_image_scope device_global is selected from the
// images that contain it, without urDeviceSelectBinary.
TEST_F(Spirv64TargetTest, DeviceGlobalImgScopeCopyBeforeUse) {
  sycl::queue Q;
  int Val = 42;
  Q.copy(&Val, Spirv64DeviceGlobal, 1).wait();

  EXPECT_EQ(ILImage, DeviceGlobalImageId);
  EXPECT_EQ(BinaryImage, -1);
}

TEST_F(Spirv64TargetTest, IncompatibleImage) {
  IsCompatible = false;
  sycl::queue Q;
  EXPECT_FALSE(sycl::is_compatible<Spirv64IncompatibleKernel>(Q.get_device()));
  EXPECT_THROW(Q.single_task<Spirv64IncompatibleKernel>([] {}),
               sycl::exception);
  EXPECT_EQ(ILImage, -1);
  ASSERT_FALSE(CompatibilityChecks.empty());
  EXPECT_EQ(CompatibilityChecks[0].ImageId, IncompatibleImageId);
  EXPECT_EQ(CompatibilityChecks[0].Format, UR_EXP_DEVICE_BINARY_FORMAT_IL);
}

// Without support for the check, e.g. in older drivers, IGCA images are not
// supported.
TEST_F(Spirv64TargetTest, CompatibilityCheckUnsupported) {
  CompatibilityCheckResult = UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  sycl::queue Q;
  EXPECT_FALSE(
      sycl::is_compatible<Spirv64CheckUnsupportedKernel>(Q.get_device()));
  EXPECT_THROW(Q.single_task<Spirv64CheckUnsupportedKernel>([] {}),
               sycl::exception);

  EXPECT_EQ(BinaryImage, -1);
  ASSERT_FALSE(CompatibilityChecks.empty());
  EXPECT_EQ(CompatibilityChecks[0].ImageId, CheckUnsupportedImageId);
  EXPECT_EQ(CompatibilityChecks[0].Format, UR_EXP_DEVICE_BINARY_FORMAT_NATIVE);
}

TEST_F(Spirv64TargetTest, CompatibilityCheckCached) {
  sycl::queue Q;
  EXPECT_TRUE(sycl::is_compatible<Spirv64CheckCachedKernel>(Q.get_device()));
  Q.single_task<Spirv64CheckCachedKernel>([] {}).wait();
  Q.single_task<Spirv64CheckCachedKernel>([] {}).wait();

  EXPECT_EQ(BinaryImage, CheckCachedImageId);
  EXPECT_EQ(CompatibilityChecks.size(), 1u);
}

// A failed check throws, and is not cached: the image is used once the check
// succeeds.
TEST_F(Spirv64TargetTest, CompatibilityCheckFailed) {
  CompatibilityCheckResult = UR_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  sycl::queue Q;
  try {
    sycl::is_compatible<Spirv64CheckFailedKernel>(Q.get_device());
    FAIL() << "Expected an exception";
  } catch (const sycl::exception &E) {
    EXPECT_EQ(E.code(), sycl::errc::runtime);
    EXPECT_NE(std::string(E.what()).find("IGCA device image"),
              std::string::npos)
        << E.what();
  }

  CompatibilityCheckResult = UR_RESULT_SUCCESS;
  Q.single_task<Spirv64CheckFailedKernel>([] {}).wait();
  EXPECT_EQ(BinaryImage, CheckFailedImageId);
}

TEST(Spirv64TargetOpenCL, NotCompatible) {
  sycl::unittest::UrMock<sycl::backend::opencl> Mock;
  setCallbacks();
  sycl::queue Q;
  EXPECT_FALSE(sycl::is_compatible<Spirv64JITKernel>(Q.get_device()));
  EXPECT_THROW(Q.single_task<Spirv64JITKernel>([] {}), sycl::exception);
  EXPECT_EQ(ILImage, -1);
}

} // namespace
