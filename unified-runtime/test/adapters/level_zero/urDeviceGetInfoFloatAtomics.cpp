// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %maybe-v1 ./float_atomics_ext-test
// RUN: %maybe-v2 ./float_atomics_ext-test

#include "ze_api.h"
#include <uur/fixtures.h>

#include <cstring>
#include <vector>

using urLevelZeroFloatAtomicsExtTest = uur::urDeviceTest;
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urLevelZeroFloatAtomicsExtTest);

TEST_P(urLevelZeroFloatAtomicsExtTest, Fp16AtomicMatchesFp16Flags) {
  // Query fp16 atomic support from UR.
  ur_bool_t fp16Atomic = false;
  ASSERT_SUCCESS(urDeviceGetInfo(device, UR_DEVICE_INFO_FP16_ATOMIC,
                                 sizeof(fp16Atomic), &fp16Atomic, nullptr));
  const bool urReports = fp16Atomic;

  // Query the same information natively. The test binary may link its own
  // (static) copy of the L0 loader, which must be initialized first.
  ASSERT_EQ(zeInit(ZE_INIT_FLAG_GPU_ONLY), ZE_RESULT_SUCCESS);
  ur_native_handle_t nativeDevice = 0;
  ASSERT_SUCCESS(urDeviceGetNativeHandle(device, &nativeDevice));
  auto zeDevice = reinterpret_cast<ze_device_handle_t>(nativeDevice);

  ur_platform_handle_t platform = nullptr;
  ASSERT_SUCCESS(urDeviceGetInfo(device, UR_DEVICE_INFO_PLATFORM,
                                 sizeof(platform), &platform, nullptr));
  ur_native_handle_t nativePlatform = 0;
  ASSERT_SUCCESS(urPlatformGetNativeHandle(platform, &nativePlatform));
  auto zeDriver = reinterpret_cast<ze_driver_handle_t>(nativePlatform);

  uint32_t count = 0;
  ASSERT_EQ(zeDriverGetExtensionProperties(zeDriver, &count, nullptr),
            ZE_RESULT_SUCCESS);
  std::vector<ze_driver_extension_properties_t> driverExts(count);
  ASSERT_EQ(zeDriverGetExtensionProperties(zeDriver, &count, driverExts.data()),
            ZE_RESULT_SUCCESS);
  bool driverHasExt = false;
  for (const auto &ext : driverExts)
    if (std::strcmp(ext.name, ZE_FLOAT_ATOMICS_EXT_NAME) == 0)
      driverHasExt = true;

  ze_float_atomic_ext_properties_t floatProps = {};
  floatProps.stype = ZE_STRUCTURE_TYPE_FLOAT_ATOMIC_EXT_PROPERTIES;
  if (driverHasExt) {
    ze_device_module_properties_t moduleProps = {};
    moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
    moduleProps.pNext = &floatProps;
    ASSERT_EQ(zeDeviceGetModuleProperties(zeDevice, &moduleProps),
              ZE_RESULT_SUCCESS);
  }

  constexpr ze_device_fp_atomic_ext_flags_t required =
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_LOAD_STORE |
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD |
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_MIN_MAX |
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_LOCAL_LOAD_STORE |
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_LOCAL_ADD |
      ZE_DEVICE_FP_ATOMIC_EXT_FLAG_LOCAL_MIN_MAX;

  ASSERT_EQ(urReports,
            driverHasExt && (floatProps.fp16Flags & required) == required);
}
