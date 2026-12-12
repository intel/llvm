// Checks that kernels in IGCA images, which have the "spirv64" target, are
// launched on Level Zero GPUs only: an IL image is created from IL, a native
// image from binary.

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
MOCK_INTEGRATION_HEADER(Spirv64JITKernel)
MOCK_INTEGRATION_HEADER(Spirv64AOTKernel)

namespace {

constexpr unsigned char JITImageId = 0xA1;
constexpr unsigned char AOTImageId = 0xA2;

sycl::unittest::MockPropertySet makeIgcaMetadata() {
  std::vector<char> Storage(sizeof(uint32_t), 0);
  Storage[0] = 1;
  std::vector<sycl::unittest::MockProperty> Props;
  Props.emplace_back("isIgcaModule", Storage, SYCL_PROPERTY_TYPE_UINT32);
  sycl::unittest::MockPropertySet PropSet;
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_IGCA_METADATA, std::move(Props));
  return PropSet;
}

sycl::unittest::MockDeviceImage makeImage(const char *KernelName,
                                          sycl_device_binary_type Format,
                                          unsigned char ImageId) {
  return {Format,
          __SYCL_DEVICE_BINARY_TARGET_SPIRV64,
          /*CompileOptions=*/"",
          /*LinkOptions=*/"",
          std::vector<unsigned char>{ImageId},
          sycl::unittest::makeEmptyKernels({KernelName}),
          makeIgcaMetadata()};
}

sycl::unittest::MockDeviceImage Imgs[] = {
    makeImage("Spirv64JITKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV, JITImageId),
    makeImage("Spirv64AOTKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE, AOTImageId)};
sycl::unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

int ILImage = -1;
int BinaryImage = -1;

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

void setCallbacks() {
  ILImage = BinaryImage = -1;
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

TEST(Spirv64TargetOpenCL, NotCompatible) {
  sycl::unittest::UrMock<sycl::backend::opencl> Mock;
  setCallbacks();
  sycl::queue Q;
  EXPECT_FALSE(sycl::is_compatible<Spirv64JITKernel>(Q.get_device()));
  EXPECT_THROW(Q.single_task<Spirv64JITKernel>([] {}), sycl::exception);
  EXPECT_EQ(ILImage, -1);
}

} // namespace
