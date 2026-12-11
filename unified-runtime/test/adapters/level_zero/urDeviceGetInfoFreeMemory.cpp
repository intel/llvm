// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v1 env ZE_AFFINITY_MASK=0 SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v2 env ZE_AFFINITY_MASK=0 SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v1 env ZE_AFFINITY_MASK=0 SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v2 env ZE_AFFINITY_MASK=0 SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=1 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=1 UR_L0_ENABLE_ZESINIT_DEFAULT=0 ./free_memory_info-test
// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=FLAT ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// RUN: %maybe-v1 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=0 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// RUN: %maybe-v2 env -u ZE_AFFINITY_MASK SYCL_UR_USE_LEVEL_ZERO_V2=1 ZE_FLAT_DEVICE_HIERARCHY=COMBINED ZES_ENABLE_SYSMAN=0 UR_L0_ENABLE_SYSMAN_ENV_DEFAULT=0 UR_L0_ENABLE_ZESINIT_DEFAULT=1 ./free_memory_info-test
// UNSUPPORTED: windows

#include <uur/fixtures.h>
#include <uur/raii.h>
#include <uur/utils.h>
#include <ze_api.h>
#include <zes_api.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <vector>

namespace {

bool environmentIs(const char *Name, const char *Value) {
  const char *Setting = std::getenv(Name);
  return Setting && std::strcmp(Setting, Value) == 0;
}

struct urLevelZeroFreeMemoryTest : uur::urDeviceTest {
  void SetUp() override {
    UUR_RETURN_ON_FATAL_FAILURE(uur::urDeviceTest::SetUp());
    ur_backend_t Backend;
    ASSERT_SUCCESS(urPlatformGetInfo(platform, UR_PLATFORM_INFO_BACKEND,
                                     sizeof(Backend), &Backend, nullptr));
    if (Backend != UR_BACKEND_LEVEL_ZERO) {
      GTEST_SKIP() << "Requires the Level Zero adapter";
    }
    ASSERT_EQ(zeInit(ZE_INIT_FLAG_GPU_ONLY), ZE_RESULT_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(nativeDevice(device, NativeDevice));
    ur_native_handle_t NativePlatform = 0;
    ASSERT_SUCCESS(urPlatformGetNativeHandle(platform, &NativePlatform));
    NativeDriver = reinterpret_cast<ze_driver_handle_t>(NativePlatform);
    ASSERT_EQ(zeDriverGetApiVersion(NativeDriver, &ApiVersion),
              ZE_RESULT_SUCCESS);
#ifdef ZE_DEVICE_USABLEMEM_SIZE_PROPERTIES_EXT_NAME
    uint32_t Count = 0;
    ASSERT_EQ(zeDriverGetExtensionProperties(NativeDriver, &Count, nullptr),
              ZE_RESULT_SUCCESS);
    std::vector<ze_driver_extension_properties_t> Extensions(Count);
    if (Count) {
      ASSERT_EQ(zeDriverGetExtensionProperties(NativeDriver, &Count,
                                               Extensions.data()),
                ZE_RESULT_SUCCESS);
      Extensions.resize(Count);
    }
    for (const auto &Extension : Extensions)
      if (std::strcmp(Extension.name,
                      ZE_DEVICE_USABLEMEM_SIZE_PROPERTIES_EXT_NAME) == 0 &&
          Extension.version >= ZE_MAKE_VERSION(1, 0))
        HasCoreMemory = true;
#endif
  }

  void nativeDevice(ur_device_handle_t Device, ze_device_handle_t &Native) {
    ur_native_handle_t Handle = 0;
    ASSERT_SUCCESS(urDeviceGetNativeHandle(Device, &Handle));
    Native = reinterpret_cast<ze_device_handle_t>(Handle);
  }

  void checkQueries(ur_device_handle_t Device,
                    std::optional<ur_result_t> Expected = std::nullopt) {
    size_t Size = 0;
    uint64_t Value = std::numeric_limits<uint64_t>::max();
    const auto SizeResult = urDeviceGetInfo(
        Device, UR_DEVICE_INFO_GLOBAL_MEM_FREE, 0, nullptr, &Size);
    // Always make the value query, even when the support probe fails.
    const auto ValueResult = urDeviceGetInfo(
        Device, UR_DEVICE_INFO_GLOBAL_MEM_FREE, sizeof(Value), &Value, nullptr);
    EXPECT_EQ(SizeResult, ValueResult);
    if (Expected) {
      EXPECT_EQ(SizeResult, *Expected);
      EXPECT_EQ(ValueResult, *Expected);
    }
    if (SizeResult == UR_RESULT_SUCCESS && ValueResult == UR_RESULT_SUCCESS) {
      EXPECT_EQ(Size, sizeof(Value));
      uint64_t Capacity = 0;
      ASSERT_SUCCESS(urDeviceGetInfo(Device, UR_DEVICE_INFO_GLOBAL_MEM_SIZE,
                                     sizeof(Capacity), &Capacity, nullptr));
      EXPECT_LE(Value, Capacity);
    } else {
      EXPECT_EQ(SizeResult, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
      EXPECT_EQ(ValueResult, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
    }
  }

  void checkLegacyModules(ur_device_handle_t Device, ze_device_handle_t Native,
                          std::optional<uint32_t> SubdeviceId) {
    checkSysmanModules(Device, reinterpret_cast<zes_device_handle_t>(Native),
                       SubdeviceId);
  }

  void checkSysmanModules(ur_device_handle_t Device,
                          zes_device_handle_t SysmanDevice,
                          std::optional<uint32_t> SubdeviceId) {
    uint32_t Count = 0;
    const auto Result =
        zesDeviceEnumMemoryModules(SysmanDevice, &Count, nullptr);
    if (Result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
        Result == ZE_RESULT_ERROR_UNSUPPORTED_VERSION) {
      ASSERT_NO_FATAL_FAILURE(
          checkQueries(Device, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
      return;
    }
    ASSERT_EQ(Result, ZE_RESULT_SUCCESS);
    std::vector<zes_mem_handle_t> Modules(Count);
    if (Count) {
      ASSERT_EQ(
          zesDeviceEnumMemoryModules(SysmanDevice, &Count, Modules.data()),
          ZE_RESULT_SUCCESS);
      Modules.resize(Count);
    }
    bool Found = false;
    for (auto Module : Modules) {
      zes_mem_properties_t Properties{};
      Properties.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
      const auto PropertiesResult = zesMemoryGetProperties(Module, &Properties);
      if (PropertiesResult == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
          PropertiesResult == ZE_RESULT_ERROR_UNSUPPORTED_VERSION) {
        ASSERT_NO_FATAL_FAILURE(
            checkQueries(Device, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
        return;
      }
      ASSERT_EQ(PropertiesResult, ZE_RESULT_SUCCESS);
      if (SubdeviceId &&
          (!Properties.onSubdevice || Properties.subdeviceId != *SubdeviceId))
        continue;
      zes_mem_state_t State{};
      State.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
      const auto StateResult = zesMemoryGetState(Module, &State);
      if (StateResult == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
          StateResult == ZE_RESULT_ERROR_UNSUPPORTED_VERSION) {
        ASSERT_NO_FATAL_FAILURE(
            checkQueries(Device, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
        return;
      }
      ASSERT_EQ(StateResult, ZE_RESULT_SUCCESS);
      Found = true;
    }
    // Native and UR snapshots can differ due to concurrent GPU allocations.
    // Check module sums with fake modules, not against a second live snapshot.
    ASSERT_NO_FATAL_FAILURE(
        checkQueries(Device, Found ? UR_RESULT_SUCCESS
                                   : UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
  }

  ze_device_handle_t NativeDevice = nullptr;
  ze_driver_handle_t NativeDriver = nullptr;
  ze_api_version_t ApiVersion{};
  bool HasCoreMemory = false;
};

} // namespace

UUR_INSTANTIATE_DEVICE_TEST_SUITE(urLevelZeroFreeMemoryTest);

TEST_P(urLevelZeroFreeMemoryTest, SupportAndValueQueriesAgree) {
  if (HasCoreMemory) {
    ASSERT_NO_FATAL_FAILURE(checkQueries(device, UR_RESULT_SUCCESS));
  } else if (environmentIs("ZE_FLAT_DEVICE_HIERARCHY", "COMPOSITE") &&
             environmentIs("ZES_ENABLE_SYSMAN", "1")) {
    ASSERT_NO_FATAL_FAILURE(
        checkLegacyModules(device, NativeDevice, std::nullopt));
  } else {
    ASSERT_NO_FATAL_FAILURE(checkQueries(device));
  }
}

TEST_P(urLevelZeroFreeMemoryTest, StandaloneNativeTile) {
  if (!environmentIs("ZES_ENABLE_SYSMAN", "0") ||
      !environmentIs("UR_L0_ENABLE_ZESINIT_DEFAULT", "1"))
    GTEST_SKIP() << "Requires standalone Sysman";
  if (HasCoreMemory)
    GTEST_SKIP() << "The core extension bypasses the Sysman fallback";

  const auto InitResult = zesInit(0);
  if (InitResult == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
      InitResult == ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
    GTEST_SKIP() << "Standalone Sysman is unavailable";
  ASSERT_EQ(InitResult, ZE_RESULT_SUCCESS);
  uint32_t Count = 0;
  ASSERT_EQ(zesDriverGet(&Count, nullptr), ZE_RESULT_SUCCESS);
  if (!Count)
    GTEST_SKIP() << "No standalone Sysman drivers";
  std::vector<zes_driver_handle_t> Drivers(Count);
  ASSERT_EQ(zesDriverGet(&Count, Drivers.data()), ZE_RESULT_SUCCESS);
  Drivers.resize(Count);

  ze_device_properties_t Properties{};
  Properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ASSERT_EQ(zeDeviceGetProperties(NativeDevice, &Properties),
            ZE_RESULT_SUCCESS);
  zes_uuid_t Uuid{};
  static_assert(sizeof(Uuid) == sizeof(Properties.uuid));
  std::memcpy(&Uuid, &Properties.uuid, sizeof(Uuid));
  for (auto Driver : Drivers) {
    zes_device_handle_t SysmanDevice = nullptr;
    ze_bool_t OnSubdevice = false;
    uint32_t SubdeviceId = 0;
    const auto Result = zesDriverGetDeviceByUuidExp(Driver, Uuid, &SysmanDevice,
                                                    &OnSubdevice, &SubdeviceId);
    if (Result == ZE_RESULT_ERROR_INVALID_ARGUMENT ||
        Result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
        Result == ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
      continue;
    ASSERT_EQ(Result, ZE_RESULT_SUCCESS);
    if (!OnSubdevice)
      GTEST_SKIP() << "The native UUID identifies a whole card, not a tile";
    ASSERT_NE(SysmanDevice, nullptr);
    ASSERT_NO_FATAL_FAILURE(
        checkSysmanModules(device, SysmanDevice, SubdeviceId));
    return;
  }
  GTEST_SKIP() << "No Sysman driver can map the native UUID";
}

TEST_P(urLevelZeroFreeMemoryTest, MaskedLegacyNativeTile) {
  if (!environmentIs("ZES_ENABLE_SYSMAN", "1") ||
      !environmentIs("ZE_AFFINITY_MASK", "0"))
    GTEST_SKIP() << "Requires masked legacy Sysman";
  if (HasCoreMemory)
    GTEST_SKIP() << "The core extension bypasses the Sysman fallback";

  ze_device_properties_t Properties{};
  Properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ASSERT_EQ(zeDeviceGetProperties(NativeDevice, &Properties),
            ZE_RESULT_SUCCESS);
  if (!(Properties.flags & ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE))
    GTEST_SKIP() << "The native device does not identify a tile";
  ur_device_handle_t Parent = nullptr;
  ASSERT_SUCCESS(urDeviceGetInfo(device, UR_DEVICE_INFO_PARENT_DEVICE,
                                 sizeof(Parent), &Parent, nullptr));
  ASSERT_EQ(Parent, nullptr) << "The native tile must be exposed as a UR root";
  uint32_t Count = 0;
  ASSERT_EQ(zeDeviceGet(NativeDriver, &Count, nullptr), ZE_RESULT_SUCCESS);
  ASSERT_GT(Count, 0u);
  std::vector<ze_device_handle_t> Devices(Count);
  ASSERT_EQ(zeDeviceGet(NativeDriver, &Count, Devices.data()),
            ZE_RESULT_SUCCESS);
  Devices.resize(Count);
  uint32_t TileCount = 0;
  for (auto Native : Devices) {
    ze_device_properties_t PeerProperties{};
    PeerProperties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ASSERT_EQ(zeDeviceGetProperties(Native, &PeerProperties),
              ZE_RESULT_SUCCESS);
    if (PeerProperties.flags & ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE)
      ++TileCount;
  }
  ASSERT_EQ(TileCount, 1u) << "The mask must hide the peer tiles";
  ASSERT_NO_FATAL_FAILURE(
      checkLegacyModules(device, NativeDevice, Properties.subdeviceId));
}

TEST_P(urLevelZeroFreeMemoryTest, LegacyFlatTilesRejectUnscopedModules) {
  if (!environmentIs("ZE_FLAT_DEVICE_HIERARCHY", "FLAT") ||
      !environmentIs("ZES_ENABLE_SYSMAN", "1"))
    GTEST_SKIP() << "Requires legacy FLAT Sysman";
  if (HasCoreMemory)
    GTEST_SKIP() << "The core extension bypasses the Sysman fallback";

  ze_pci_ext_properties_t Pci{};
  Pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
  const auto PciResult = zeDevicePciGetPropertiesExt(NativeDevice, &Pci);
  if (PciResult == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
      PciResult == ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
    GTEST_SKIP() << "PCI topology is unavailable";
  ASSERT_EQ(PciResult, ZE_RESULT_SUCCESS);
  uint32_t Count = 0;
  ASSERT_EQ(zeDeviceGet(NativeDriver, &Count, nullptr), ZE_RESULT_SUCCESS);
  ASSERT_GT(Count, 0u);
  std::vector<ze_device_handle_t> Peers(Count);
  ASSERT_EQ(zeDeviceGet(NativeDriver, &Count, Peers.data()), ZE_RESULT_SUCCESS);
  Peers.resize(Count);
  bool SharedCard = false;
  for (auto Peer : Peers) {
    if (Peer == NativeDevice)
      continue;
    ze_pci_ext_properties_t Other{};
    Other.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    ASSERT_EQ(zeDevicePciGetPropertiesExt(Peer, &Other), ZE_RESULT_SUCCESS);
    SharedCard |= Pci.address.domain == Other.address.domain &&
                  Pci.address.bus == Other.address.bus &&
                  Pci.address.device == Other.address.device &&
                  Pci.address.function == Other.address.function;
  }
  if (!SharedCard)
    GTEST_SKIP() << "No visible FLAT peer on the same physical card";

  auto SysmanDevice = reinterpret_cast<zes_device_handle_t>(NativeDevice);
  ASSERT_EQ(zesDeviceEnumMemoryModules(SysmanDevice, &Count, nullptr),
            ZE_RESULT_SUCCESS);
  if (!Count)
    GTEST_SKIP() << "No Sysman modules";
  std::vector<zes_mem_handle_t> Modules(Count);
  ASSERT_EQ(zesDeviceEnumMemoryModules(SysmanDevice, &Count, Modules.data()),
            ZE_RESULT_SUCCESS);
  Modules.resize(Count);
  for (auto Module : Modules) {
    zes_mem_properties_t Properties{};
    Properties.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
    ASSERT_EQ(zesMemoryGetProperties(Module, &Properties), ZE_RESULT_SUCCESS);
    if (Properties.onSubdevice)
      GTEST_SKIP() << "This driver supplies tile-scoped modules";
  }
  ASSERT_NO_FATAL_FAILURE(
      checkQueries(device, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
}

TEST_P(urLevelZeroFreeMemoryTest, MaskedLegacyFlatRootIsUnsupported) {
  if (!environmentIs("ZE_FLAT_DEVICE_HIERARCHY", "FLAT") ||
      !environmentIs("ZES_ENABLE_SYSMAN", "1") ||
      !environmentIs("ZE_AFFINITY_MASK", "0"))
    GTEST_SKIP() << "Requires the masked legacy FLAT invocation";
  if (HasCoreMemory)
    GTEST_SKIP() << "The core extension bypasses the Sysman fallback";

  ze_device_properties_t Properties{};
  Properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ASSERT_EQ(zeDeviceGetProperties(NativeDevice, &Properties),
            ZE_RESULT_SUCCESS);
  if (Properties.flags & ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE)
    GTEST_SKIP() << "The native subdevice flag establishes tile ownership";

  uint32_t DeviceCount = 0;
  ASSERT_EQ(zeDeviceGet(NativeDriver, &DeviceCount, nullptr),
            ZE_RESULT_SUCCESS);
  ASSERT_EQ(DeviceCount, 1u) << "The mask must hide the other root devices";
  uint32_t SubdeviceCount = 0;
  ASSERT_EQ(zeDeviceGetSubDevices(NativeDevice, &SubdeviceCount, nullptr),
            ZE_RESULT_SUCCESS);
  ASSERT_EQ(SubdeviceCount, 0u);
  uint32_t ModuleCount = 0;
  auto SysmanDevice = reinterpret_cast<zes_device_handle_t>(NativeDevice);
  const auto Result =
      zesDeviceEnumMemoryModules(SysmanDevice, &ModuleCount, nullptr);
  if (Result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
      Result == ZE_RESULT_ERROR_UNSUPPORTED_VERSION ||
      (Result == ZE_RESULT_SUCCESS && ModuleCount == 0))
    GTEST_SKIP() << "No Sysman modules to exercise the ownership rejection";
  ASSERT_EQ(Result, ZE_RESULT_SUCCESS);

  ASSERT_NO_FATAL_FAILURE(
      checkQueries(device, UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION));
}

TEST_P(urLevelZeroFreeMemoryTest, CompositePartitionedSubdevices) {
  if (!environmentIs("ZE_FLAT_DEVICE_HIERARCHY", "COMPOSITE"))
    GTEST_SKIP() << "Requires COMPOSITE topology";
  uint32_t NativeCount = 0;
  ASSERT_EQ(zeDeviceGetSubDevices(NativeDevice, &NativeCount, nullptr),
            ZE_RESULT_SUCCESS);
  if (NativeCount < 2)
    GTEST_SKIP() << "Partitioning requires at least two native tile subdevices";
  ASSERT_TRUE(uur::hasDevicePartitionSupport(
      device, UR_DEVICE_PARTITION_BY_AFFINITY_DOMAIN));
  auto Property = uur::makePartitionByAffinityDomain(
      UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE);
  ur_device_partition_properties_t Properties{
      UR_STRUCTURE_TYPE_DEVICE_PARTITION_PROPERTIES, nullptr, &Property, 1};
  uint32_t Count = 0;
  ASSERT_SUCCESS(urDevicePartition(device, &Properties, 0, nullptr, &Count));
  ASSERT_EQ(Count, NativeCount);
  std::vector<ur_device_handle_t> Handles(Count);
  ASSERT_SUCCESS(
      urDevicePartition(device, &Properties, Count, Handles.data(), nullptr));
  std::vector<uur::raii::Device> Subdevices;
  for (auto Handle : Handles)
    Subdevices.emplace_back(Handle);

  const bool Legacy = environmentIs("ZES_ENABLE_SYSMAN", "1") && !HasCoreMemory;
  if (Legacy) {
    ASSERT_NO_FATAL_FAILURE(
        checkLegacyModules(device, NativeDevice, std::nullopt));
  }
  std::set<uint32_t> SubdeviceIds;
  for (auto &Subdevice : Subdevices) {
    ur_device_handle_t Parent = nullptr;
    ASSERT_SUCCESS(urDeviceGetInfo(Subdevice, UR_DEVICE_INFO_PARENT_DEVICE,
                                   sizeof(Parent), &Parent, nullptr));
    EXPECT_EQ(Parent, device);
    ze_device_handle_t NativeSubdevice = nullptr;
    ASSERT_NO_FATAL_FAILURE(nativeDevice(Subdevice, NativeSubdevice));
    ze_device_properties_t NativeProperties{};
    NativeProperties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ASSERT_EQ(zeDeviceGetProperties(NativeSubdevice, &NativeProperties),
              ZE_RESULT_SUCCESS);
    ASSERT_TRUE(NativeProperties.flags & ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE);
    EXPECT_TRUE(SubdeviceIds.insert(NativeProperties.subdeviceId).second);
    if (Legacy) {
      ASSERT_NO_FATAL_FAILURE(checkLegacyModules(Subdevice, NativeSubdevice,
                                                 NativeProperties.subdeviceId));
    } else {
      ASSERT_NO_FATAL_FAILURE(checkQueries(Subdevice));
    }
  }
}

TEST_P(urLevelZeroFreeMemoryTest, CombinedNativeRoot) {
  if (!environmentIs("ZE_FLAT_DEVICE_HIERARCHY", "COMBINED"))
    GTEST_SKIP() << "Requires COMBINED topology";
  if (ApiVersion < ZE_API_VERSION_1_7)
    GTEST_SKIP() << "zeDeviceGetRootDevice requires Level Zero 1.7";
  ze_device_handle_t Root = nullptr;
  const auto Result = zeDeviceGetRootDevice(NativeDevice, &Root);
  if (Result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
      Result == ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
    GTEST_SKIP() << "Native root query is unsupported";
  ASSERT_EQ(Result, ZE_RESULT_SUCCESS);
  if (!Root)
    GTEST_SKIP() << "This device has no COMBINED parent card";
  uint32_t Count = 0;
  ASSERT_EQ(zeDeviceGetSubDevices(Root, &Count, nullptr), ZE_RESULT_SUCCESS);
  ASSERT_GT(Count, 0u);
  ur_device_native_properties_t Properties{
      UR_STRUCTURE_TYPE_DEVICE_NATIVE_PROPERTIES, nullptr, false};
  uur::raii::Device RootDevice;
  ASSERT_SUCCESS(
      urDeviceCreateWithNativeHandle(reinterpret_cast<ur_native_handle_t>(Root),
                                     adapter, &Properties, RootDevice.ptr()));
  ASSERT_NE(RootDevice, nullptr);
  if (environmentIs("ZES_ENABLE_SYSMAN", "1") && !HasCoreMemory) {
    ASSERT_NO_FATAL_FAILURE(checkLegacyModules(RootDevice, Root, std::nullopt));
  } else {
    ASSERT_NO_FATAL_FAILURE(checkQueries(RootDevice));
  }
}
