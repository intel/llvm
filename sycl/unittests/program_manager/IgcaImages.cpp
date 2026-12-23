// Checks that kernels in IGCA images, which have the "spir64" target like other
// SPIR-V images, are launched on Level Zero GPUs only: an IL image is created
// from IL, a native image from binary. Also checks that a device_image_scope
// device_global in an IGCA image can be copied to before its program is built,
// and that the device requirements of IGCA images are not checked.

#include <sycl/sycl.hpp>

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

class IgcaJITKernel;
class IgcaAOTKernel;
class IgcaDeviceGlobalKernel;
class IgcaDeviceRequirementsKernel;
MOCK_INTEGRATION_HEADER(IgcaJITKernel)
MOCK_INTEGRATION_HEADER(IgcaAOTKernel)
MOCK_INTEGRATION_HEADER(IgcaDeviceGlobalKernel)
MOCK_INTEGRATION_HEADER(IgcaDeviceRequirementsKernel)

sycl::ext::oneapi::experimental::device_global<
    int, decltype(sycl::ext::oneapi::experimental::properties(
             sycl::ext::oneapi::experimental::device_image_scope))>
    IgcaDeviceGlobal;

namespace {

constexpr unsigned char JITImageId = 0xA1;
constexpr unsigned char AOTImageId = 0xA2;
constexpr unsigned char DeviceGlobalImageId = 0xA3;
constexpr unsigned char DeviceRequirementsImageId = 0xA4;
constexpr const char *DeviceGlobalName = "IgcaDeviceGlobal";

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
          __SYCL_DEVICE_BINARY_TARGET_SPIR64,
          /*CompileOptions=*/"",
          /*LinkOptions=*/"",
          std::vector<unsigned char>{ImageId},
          sycl::unittest::makeEmptyKernels({KernelName}),
          std::move(PropSet)};
}

sycl::unittest::MockDeviceImage makeDeviceGlobalImage() {
  // Mimic the integration header.
  sycl::detail::device_global_map::add(&IgcaDeviceGlobal, DeviceGlobalName);

  sycl::unittest::MockPropertySet PropSet = makeIgcaMetadata();
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_DEVICE_GLOBALS,
                 std::vector<sycl::unittest::MockProperty>{
                     sycl::unittest::makeDeviceGlobalInfo(
                         DeviceGlobalName, sizeof(int), /*IsDeviceImageScoped=*/
                         1)});
  return makeImage("IgcaDeviceGlobalKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV,
                   DeviceGlobalImageId, std::move(PropSet));
}

sycl::unittest::MockDeviceImage makeDeviceRequirementsImage() {
  // A real IGCA image never requires aspect::cpu, as IGCA images only run on
  // GPUs. This impossible requirement is only used to check that the device
  // requirements of IGCA images are not checked: the mock Level Zero device is
  // a GPU, so it does not have aspect::cpu.
  sycl::unittest::MockPropertySet PropSet = makeIgcaMetadata();
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_DEVICE_REQUIREMENTS,
                 std::vector<sycl::unittest::MockProperty>{
                     sycl::unittest::makeAspectsProp({sycl::aspect::cpu})});
  return makeImage("IgcaDeviceRequirementsKernel",
                   SYCL_DEVICE_BINARY_TYPE_NATIVE, DeviceRequirementsImageId,
                   std::move(PropSet));
}

sycl::unittest::MockDeviceImage Imgs[] = {
    makeImage("IgcaJITKernel", SYCL_DEVICE_BINARY_TYPE_SPIRV, JITImageId),
    makeImage("IgcaAOTKernel", SYCL_DEVICE_BINARY_TYPE_NATIVE, AOTImageId),
    makeDeviceGlobalImage(), makeDeviceRequirementsImage()};
sycl::unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

int ILImage = -1;
int BinaryImage = -1;

// Level Zero picks the sub-module of an IGCA image, so the runtime must not
// select IGCA images with urDeviceSelectBinary.
ur_result_t redefinedDeviceSelectBinary(void *pParams) {
  auto Params = *static_cast<ur_device_select_binary_params_t *>(pParams);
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

class IgcaImagesTest : public ::testing::Test {
protected:
  void SetUp() override { setCallbacks(); }

  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
};

TEST_F(IgcaImagesTest, SPIRVImage) {
  sycl::queue Q;
  Q.single_task<IgcaJITKernel>([] {}).wait();

  EXPECT_EQ(ILImage, JITImageId);
  EXPECT_EQ(BinaryImage, -1);
}

TEST_F(IgcaImagesTest, NativeImage) {
  sycl::queue Q;
  Q.single_task<IgcaAOTKernel>([] {}).wait();

  EXPECT_EQ(BinaryImage, AOTImageId);
  EXPECT_EQ(ILImage, -1);
}

// The program for a device_image_scope device_global is selected from the
// images that contain it, without urDeviceSelectBinary.
TEST_F(IgcaImagesTest, DeviceGlobalImgScopeCopyBeforeUse) {
  sycl::queue Q;
  int Val = 42;
  Q.copy(&Val, IgcaDeviceGlobal, 1).wait();

  EXPECT_EQ(ILImage, DeviceGlobalImageId);
  EXPECT_EQ(BinaryImage, -1);
}

// The runtime does not know which sub-module of an IGCA image Level Zero
// selects, so the device requirements of the image are not checked: the image
// is reported as compatible and the launch does not throw, even though the
// device does not have the (impossible) aspect::cpu requirement.
TEST_F(IgcaImagesTest, DeviceRequirementsNotChecked) {
  sycl::queue Q;
  EXPECT_TRUE(
      sycl::is_compatible<IgcaDeviceRequirementsKernel>(Q.get_device()));
  Q.single_task<IgcaDeviceRequirementsKernel>([] {}).wait();

  EXPECT_EQ(BinaryImage, DeviceRequirementsImageId);
}

TEST(IgcaImagesOpenCL, NotCompatible) {
  sycl::unittest::UrMock<sycl::backend::opencl> Mock;
  setCallbacks();
  sycl::queue Q;
  EXPECT_FALSE(sycl::is_compatible<IgcaJITKernel>(Q.get_device()));
  EXPECT_THROW(Q.single_task<IgcaJITKernel>([] {}), sycl::exception);
  EXPECT_EQ(ILImage, -1);
}

} // namespace
