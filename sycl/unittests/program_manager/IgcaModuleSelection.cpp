// Checks that a kernel defined in a module built in --offload-arch mode is
// taken from that module without ranking, that modules not built that way keep
// using the existing selection.

#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>

#include <gtest/gtest.h>

#include <algorithm>

using namespace sycl;

namespace {

std::vector<char> byteArrayValue(const std::string &Value) {
  // A byte array property value is preceded by an 8 byte size header.
  std::vector<char> Data(8 + Value.size());
  std::copy(Value.begin(), Value.end(), Data.data() + 8);
  return Data;
}

std::vector<char> uint32Value(uint32_t Value) {
  std::vector<char> Data(sizeof(uint32_t));
  std::memcpy(Data.data(), &Value, sizeof(Value));
  return Data;
}

// An AOT module built in --offload-arch mode: native code concatenated from a
// sub-module per IGCA target. Its binary is the kernel name so that the test
// can tell which image reached the backend.
unittest::MockDeviceImage generateIgcaModule(
    const std::string &KernelName,
    const char *DeviceTargetSpec = __SYCL_DEVICE_BINARY_TARGET_SPIRV64_GEN,
    const std::string &CompileTarget = "") {
  unittest::MockPropertySet PropSet;
  std::vector<unittest::MockProperty> Props;
  Props.emplace_back("isIgcaModule", uint32Value(1), SYCL_PROPERTY_TYPE_UINT32);
  PropSet.insert(__SYCL_PROPERTY_SET_SYCL_IGCA_METADATA, std::move(Props));
  if (!CompileTarget.empty())
    PropSet.insert(__SYCL_PROPERTY_SET_SYCL_DEVICE_REQUIREMENTS,
                   unittest::MockProperty{"compile_target",
                                          byteArrayValue(CompileTarget),
                                          SYCL_PROPERTY_TYPE_BYTE_ARRAY});

  std::vector<unsigned char> Bin(KernelName.begin(), KernelName.end());
  Bin.push_back(0);

  return unittest::MockDeviceImage{SYCL_DEVICE_BINARY_TYPE_NATIVE,
                                   DeviceTargetSpec,
                                   "",
                                   "",
                                   std::move(Bin),
                                   unittest::makeEmptyKernels({KernelName}),
                                   std::move(PropSet)};
}

} // namespace

class IgcaOnlyKernel;
class IgcaAndJitKernel;
class IgcaSpirvOnlyKernel;
class IgcaSpirvAndJitKernel;
class JitOnlyKernel;

MOCK_INTEGRATION_HEADER(IgcaOnlyKernel)
MOCK_INTEGRATION_HEADER(IgcaAndJitKernel)
MOCK_INTEGRATION_HEADER(IgcaSpirvOnlyKernel)
MOCK_INTEGRATION_HEADER(IgcaSpirvAndJitKernel)
MOCK_INTEGRATION_HEADER(JitOnlyKernel)

// An uber-module may be labelled with either target spec, so the selection
// tests run on both.
static unittest::MockDeviceImage Imgs[] = {
    // An uber-module whose sub-modules were AOT compiled, so it carries a
    // compile_target that describes only one of them and does not match the
    // mock device.
    generateIgcaModule("IgcaOnlyKernel",
                       __SYCL_DEVICE_BINARY_TARGET_SPIRV64_GEN,
                       /*CompileTarget=*/"intel_gpu_pvc"),
    generateIgcaModule("IgcaSpirvOnlyKernel",
                       __SYCL_DEVICE_BINARY_TARGET_SPIRV64,
                       /*CompileTarget=*/"intel_gpu_pvc"),
    // The same kernel in a module built in --offload-arch mode and in a JIT
    // module, to check which of the two is picked.
    generateIgcaModule("IgcaAndJitKernel"),
    unittest::generateDefaultImage({"IgcaAndJitKernel"}),
    generateIgcaModule("IgcaSpirvAndJitKernel",
                       __SYCL_DEVICE_BINARY_TARGET_SPIRV64),
    unittest::generateDefaultImage({"IgcaSpirvAndJitKernel"}),
    // A kernel with no --offload-arch module involved, in two images the
    // backend has to rank: selection must be unchanged for it, even though the
    // binary holds --offload-arch modules for other kernels.
    unittest::generateDefaultImage({"JitOnlyKernel"}),
    unittest::generateDefaultImage({"JitOnlyKernel"}),
};

static unittest::MockDeviceImageArray<std::size(Imgs)> ImgArray{Imgs};

namespace {

std::vector<std::string> BinariesGivenToBackend;
std::vector<std::string> ILGivenToBackend;
// Largest number of images the runtime asked the backend to choose between.
// Above one means the runtime ranked images rather than picking one itself.
uint32_t MaxImagesOfferedToRanking = 0;

ur_result_t afterProgramCreateWithBinary(void *pParams) {
  auto Params = *static_cast<ur_program_create_with_binary_params_t *>(pParams);
  for (uint32_t I = 0; I < *Params.pnumDevices; ++I)
    BinariesGivenToBackend.push_back(
        reinterpret_cast<const char *>(*Params.pppBinaries[I]));
  return UR_RESULT_SUCCESS;
}

ur_result_t afterProgramCreateWithIL(void *pParams) {
  auto Params = *static_cast<ur_program_create_with_il_params_t *>(pParams);
  ILGivenToBackend.push_back(reinterpret_cast<const char *>(*Params.ppIL));
  return UR_RESULT_SUCCESS;
}

ur_result_t afterDeviceSelectBinary(void *pParams) {
  auto Params = *static_cast<ur_device_select_binary_params_t *>(pParams);
  MaxImagesOfferedToRanking =
      std::max(MaxImagesOfferedToRanking, *Params.pNumBinaries);
  **Params.ppSelectedBinary = 0;
  return UR_RESULT_SUCCESS;
}

class IgcaModuleSelectionTest : public ::testing::Test {
protected:
  void SetUp() override {
    BinariesGivenToBackend.clear();
    ILGivenToBackend.clear();
    MaxImagesOfferedToRanking = 0;

    mock::getCallbacks().set_after_callback("urProgramCreateWithBinary",
                                            &afterProgramCreateWithBinary);
    mock::getCallbacks().set_after_callback("urProgramCreateWithIL",
                                            &afterProgramCreateWithIL);
    mock::getCallbacks().set_after_callback("urDeviceSelectBinary",
                                            &afterDeviceSelectBinary);
  }

  unittest::UrMock<backend::ext_oneapi_level_zero> Mock;
};

struct SpirvGenTargetSpec {
  static constexpr const char *Name = __SYCL_DEVICE_BINARY_TARGET_SPIRV64_GEN;
  using OnlyKernel = IgcaOnlyKernel;
  using AndJitKernel = IgcaAndJitKernel;
};
struct SpirvTargetSpec {
  static constexpr const char *Name = __SYCL_DEVICE_BINARY_TARGET_SPIRV64;
  using OnlyKernel = IgcaSpirvOnlyKernel;
  using AndJitKernel = IgcaSpirvAndJitKernel;
};

template <typename TargetSpec>
class IgcaModuleSelectionTargetSpecTest : public IgcaModuleSelectionTest {};

using TargetSpecs = ::testing::Types<SpirvGenTargetSpec, SpirvTargetSpec>;
struct TargetSpecName {
  template <typename TargetSpec> static std::string GetName(int) {
    return TargetSpec::Name;
  }
};
TYPED_TEST_SUITE(IgcaModuleSelectionTargetSpecTest, TargetSpecs,
                 TargetSpecName);

template <typename KernelName> std::string kernelName() {
  return std::string{sycl::detail::KernelInfo<KernelName>::getName()};
}

} // namespace

// An uber-module's compile_target describes at most one of its sub-modules, so
// it must not be used to reject the module: the backend picks the sub-module.
TYPED_TEST(IgcaModuleSelectionTargetSpecTest,
           IgcaModuleUsedDespiteCompileTarget) {
  using Kernel = typename TypeParam::OnlyKernel;
  queue{}.single_task<Kernel>([]() {});

  ASSERT_EQ(BinariesGivenToBackend.size(), 1U);
  EXPECT_EQ(BinariesGivenToBackend.back(), kernelName<Kernel>());
}

// The --offload-arch module is more specific than a JIT module defining the
// same kernel, so it wins and the backend is never asked to rank the two.
TYPED_TEST(IgcaModuleSelectionTargetSpecTest, IgcaModuleWinsWithoutRanking) {
  using Kernel = typename TypeParam::AndJitKernel;
  queue{}.single_task<Kernel>([]() {});

  EXPECT_TRUE(ILGivenToBackend.empty());
  ASSERT_EQ(BinariesGivenToBackend.size(), 1U);
  EXPECT_EQ(BinariesGivenToBackend.back(), kernelName<Kernel>());
  EXPECT_LE(MaxImagesOfferedToRanking, 1U);
}

// The kernel_bundle queries have to find a kernel's defining module the same
// way kernel submission does, so they must not reject an --offload-arch module
// over its compile_target either.
TYPED_TEST(IgcaModuleSelectionTargetSpecTest, KernelBundleFindsIgcaModule) {
  using Kernel = typename TypeParam::OnlyKernel;
  device Dev = platform{}.get_devices()[0];
  EXPECT_TRUE(sycl::is_compatible<Kernel>(Dev));

  kernel_id Id = sycl::get_kernel_id<Kernel>();
  kernel_bundle KB = sycl::get_kernel_bundle<bundle_state::executable>(
      context{Dev}, {Dev}, {Id});
  EXPECT_TRUE(KB.has_kernel(Id));
}

// Whether the new selection applies is a per-module decision: a kernel that is
// not in an --offload-arch module keeps being ranked by the backend, even
// though the same binary holds --offload-arch modules for other kernels.
TEST_F(IgcaModuleSelectionTest, NonIgcaKernelStillRanked) {
  queue{}.single_task<JitOnlyKernel>([]() {});

  EXPECT_GT(MaxImagesOfferedToRanking, 1U);
}
