//===--------- platform.cpp - Level Zero Adapter --------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "platform.hpp"
#include "adapter.hpp"

// The default value of the driver versions skiplist
// (SYCL_UR_L0_DRIVER_SKIPLIST)
static const std::vector<std::string> DriverSkiplistDefault = {};

namespace ur::level_zero {

ur_result_t urPlatformGet(
    ::ur_adapter_handle_t hAdapterOpque,
    /// [in] the number of platforms to be added to phPlatforms. If phPlatforms
    /// is not NULL, then NumEntries should be greater than zero, otherwise
    /// ::UR_RESULT_ERROR_INVALID_SIZE, will be returned.
    uint32_t NumEntries,
    /// [out][optional][range(0, NumEntries)] array of handle of platforms.
    /// If NumEntries is less than the number of platforms available, then
    /// ::urPlatformGet shall only retrieve that number of platforms.
    ::ur_platform_handle_t *Platforms,
    /// [out][optional] returns the total number of platforms available.
    uint32_t *NumPlatforms) {
  auto hAdapter = common_cast(hAdapterOpque);
  // Platform handles are cached for reuse. This is to ensure consistent
  // handle pointers across invocations and to improve retrieval performance.
  uint32_t nplatforms = (uint32_t)hAdapter->Platforms.size();
  if (NumPlatforms) {
    *NumPlatforms = nplatforms;
  }
  if (Platforms) {
    for (uint32_t i = 0; i < std::min(nplatforms, NumEntries); ++i) {
      Platforms[i] = common_cast(hAdapter->Platforms.at(i).get());
    }
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t urPlatformGetInfo(
    /// [in] handle of the platform
    ::ur_platform_handle_t PlatformOpque,
    /// [in] type of the info to retrieve
    ur_platform_info_t ParamName,
    /// [in] the number of bytes pointed to by pPlatformInfo.
    size_t Size,
    /// [out][optional] array of bytes holding the info. If Size is not equal to
    /// or greater to the real number of bytes needed to return the info then
    /// the ::UR_RESULT_ERROR_INVALID_SIZE error is returned and pPlatformInfo
    /// is not used.
    void *ParamValue,
    /// [out][optional] pointer to the actual number of bytes being queried by
    /// pPlatformInfo.
    size_t *SizeRet) {
  UrReturnHelper ReturnValue(Size, ParamValue, SizeRet);

  switch (ParamName) {
  case UR_PLATFORM_INFO_NAME:
    // TODO: Query Level Zero driver when relevant info is added there.
    return ReturnValue("Intel(R) oneAPI Unified Runtime over Level-Zero");
  case UR_PLATFORM_INFO_VENDOR_NAME:
    // TODO: Query Level Zero driver when relevant info is added there.
    return ReturnValue("Intel(R) Corporation");
  case UR_PLATFORM_INFO_EXTENSIONS:
    // Convention adopted from OpenCL:
    //     "Returns a space-separated list of extension names (the extension
    // names themselves do not contain any spaces) supported by the platform.
    // Extensions defined here must be supported by all devices associated
    // with this platform."
    //
    // TODO: Check the common extensions supported by all connected devices and
    // return them. For now, hardcoding some extensions we know are supported by
    // all Level Zero devices.
    return ReturnValue(ZE_SUPPORTED_EXTENSIONS);
  case UR_PLATFORM_INFO_PROFILE:
    // TODO: figure out what this means and how is this used
    return ReturnValue("FULL_PROFILE");
  case UR_PLATFORM_INFO_VERSION:
    // TODO: this should query to zeDriverGetDriverVersion
    // but we don't yet have the driver handle here.
    //
    // From OpenCL 2.1: "This version string has the following format:
    // OpenCL<space><major_version.minor_version><space><platform-specific
    // information>. Follow the same notation here.
    //
    return ReturnValue(common_cast(PlatformOpque)->ZeDriverApiVersion.c_str());
  case UR_PLATFORM_INFO_BACKEND:
    return ReturnValue(UR_BACKEND_LEVEL_ZERO);
  case UR_PLATFORM_INFO_ADAPTER:
    return ReturnValue(common_cast(common_cast(PlatformOpque)->Adapter));
  default:
    UR_LOG(DEBUG, "urPlatformGetInfo: unrecognized ParamName");
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t urPlatformGetApiVersion(
    /// [in] handle of the platform
    ::ur_platform_handle_t /*Driver*/,
    /// [out] api version
    ur_api_version_t *Version) {
  *Version = UR_API_VERSION_CURRENT;
  return UR_RESULT_SUCCESS;
}

ur_result_t urPlatformGetNativeHandle(
    /// [in] handle of the platform.
    ::ur_platform_handle_t PlatformOpque,
    /// [out] a pointer to the native handle of the platform.
    ::ur_native_handle_t *NativePlatform) {
  // Extract the Level Zero driver handle from the given PI platform
  *NativePlatform = reinterpret_cast<ur_native_handle_t>(
      common_cast(PlatformOpque)->ZeDriver);
  return UR_RESULT_SUCCESS;
}

ur_result_t urPlatformCreateWithNativeHandle(
    /// [in] the native handle of the platform.
    ::ur_native_handle_t NativePlatform, ::ur_adapter_handle_t hAdapterOpque,
    /// [in][optional] pointer to native platform properties struct.
    const ur_platform_native_properties_t * /*Properties*/,
    /// [out] pointer to the handle of the platform object created.
    ::ur_platform_handle_t *Platform) {
  auto ZeDriver = ur_cast<ze_driver_handle_t>(NativePlatform);

  uint32_t NumPlatforms = 0;
  UR_CALL(
      ur::level_zero::urPlatformGet(hAdapterOpque, 0, nullptr, &NumPlatforms));

  if (NumPlatforms) {
    std::vector<::ur_platform_handle_t> Platforms(NumPlatforms);
    UR_CALL(ur::level_zero::urPlatformGet(hAdapterOpque, NumPlatforms,
                                          Platforms.data(), nullptr));

    // The SYCL spec requires that the set of platforms must remain fixed for
    // the duration of the application's execution. We assume that we found all
    // of the Level Zero drivers when we initialized the platform cache, so the
    // "NativeHandle" must already be in the cache. If it is not, this must not
    // be a valid Level Zero driver.
    for (const ::ur_platform_handle_t &CachedPlatformGlobal : Platforms) {
      if (common_cast(CachedPlatformGlobal)->ZeDriver == ZeDriver) {
        *Platform = CachedPlatformGlobal;
        return UR_RESULT_SUCCESS;
      }
    }
  }

  return UR_RESULT_ERROR_INVALID_VALUE;
}

// Returns plugin specific backend option.
// Current support is only for optimization options.
// Return '-ze-opt-disable' for frontend_option = -O0.
// Return '-ze-opt-level=2' for frontend_option = -O1, -O2 or -O3.
// Return '-igc_opts 'PartitionUnit=1,SubroutineThreshold=50000'' for
// frontend_option=-ftarget-compile-fast.
ur_result_t urPlatformGetBackendOption(
    /// [in] handle of the platform instance.
    ::ur_platform_handle_t /*Platform*/,
    /// [in] string containing the frontend option.
    const char *FrontendOption,
    /// [out] returns the correct platform specific compiler option based on
    /// the frontend option.
    const char **PlatformOption) {
  using namespace std::literals;
  if (FrontendOption == nullptr) {
    return UR_RESULT_SUCCESS;
  }
  if (FrontendOption == ""sv) {
    *PlatformOption = "";
    return UR_RESULT_SUCCESS;
  }
  if (FrontendOption == "-O0"sv) {
    *PlatformOption = "-ze-opt-disable";
    return UR_RESULT_SUCCESS;
  }
  if (FrontendOption == "-O1"sv || FrontendOption == "-O2"sv ||
      FrontendOption == "-O3"sv) {
    *PlatformOption = "-ze-opt-level=2";
    return UR_RESULT_SUCCESS;
  }
  if (FrontendOption == "-ftarget-compile-fast"sv) {
    *PlatformOption = "-igc_opts 'PartitionUnit=1,SubroutineThreshold=50000'";
    return UR_RESULT_SUCCESS;
  }
  if (FrontendOption == "-foffload-fp32-prec-div"sv ||
      FrontendOption == "-foffload-fp32-prec-sqrt"sv) {
    *PlatformOption = "-ze-fp32-correctly-rounded-divide-sqrt";
    return UR_RESULT_SUCCESS;
  }
  return UR_RESULT_ERROR_INVALID_VALUE;
}

ur_result_t ur_platform_handle_t_::initialize() {
  ZE2UR_CALL(zeDriverGetApiVersion, (ZeDriver, &ZeApiVersion));
  ZeDriverApiVersion = std::to_string(ZE_MAJOR_VERSION(ZeApiVersion)) + "." +
                       std::to_string(ZE_MINOR_VERSION(ZeApiVersion));

  // Counter-based events became part of the core API in Level Zero spec
  // version 1.15; drivers reporting an older API version only support them
  // through the deprecated ZEX_counter_based_event extension.
  ZeCounterBasedEventsCoreApiSupported = ZeApiVersion >= ZE_API_VERSION_1_15;

  // Cache driver extension properties
  uint32_t Count = 0;
  ZE2UR_CALL(zeDriverGetExtensionProperties, (ZeDriver, &Count, nullptr));

  std::vector<ze_driver_extension_properties_t> ZeExtensions(Count);

  ZE2UR_CALL(zeDriverGetExtensionProperties,
             (ZeDriver, &Count, ZeExtensions.data()));

  bool MutableCommandListSpecExtensionSupported = false;
  bool ZeExternalSemaphoreExtensionSupported = false;
  bool ZeImmediateCommandListAppendExtensionFound = false;
  for (auto &extension : ZeExtensions) {
    // Check if global offset extension is available
    if (strncmp(extension.name, ZE_GLOBAL_OFFSET_EXP_NAME,
                strlen(ZE_GLOBAL_OFFSET_EXP_NAME) + 1) == 0) {
      if (extension.version == ZE_GLOBAL_OFFSET_EXP_VERSION_1_0) {
        ZeDriverGlobalOffsetExtensionFound = true;
      }
    }
    // Check if extension is available for "static linking" (compiling multiple
    // SPIR-V modules together into one Level Zero module).
    if (strncmp(extension.name, ZE_MODULE_PROGRAM_EXP_NAME,
                strlen(ZE_MODULE_PROGRAM_EXP_NAME) + 1) == 0) {
      if (extension.version == ZE_MODULE_PROGRAM_EXP_VERSION_1_0) {
        ZeDriverModuleProgramExtensionFound = true;
      }
    }
    // Check if extension is available for Counting Events.
    if (strncmp(extension.name, ZE_EVENT_POOL_COUNTER_BASED_EXP_NAME,
                strlen(ZE_EVENT_POOL_COUNTER_BASED_EXP_NAME) + 1) == 0) {
      if (extension.version ==
          ZE_EVENT_POOL_COUNTER_BASED_EXP_VERSION_CURRENT) {
        ZeDriverEventPoolCountingEventsExtensionFound = true;
      }
    }
    // Check if the ImmediateAppendCommandLists extension is available.
    if (strncmp(extension.name, ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME,
                strlen(ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_NAME) + 1) == 0) {
      if (extension.version ==
          ZE_IMMEDIATE_COMMAND_LIST_APPEND_EXP_VERSION_CURRENT) {
        ZeImmediateCommandListAppendExtensionFound = true;
      }
    }
    // Check if extension is available for Mutable Command List v1.1.
    if (strncmp(extension.name, ZE_MUTABLE_COMMAND_LIST_EXP_NAME,
                strlen(ZE_MUTABLE_COMMAND_LIST_EXP_NAME) + 1) == 0) {
      if (extension.version == ZE_MUTABLE_COMMAND_LIST_EXP_VERSION_1_1) {
        MutableCommandListSpecExtensionSupported = true;
      }
    }
    // Check if extension is available for Spec External Sempahores
    if (strncmp(extension.name, ZE_EXTERNAL_SEMAPHORES_EXTENSION_NAME,
                strlen(ZE_EXTERNAL_SEMAPHORES_EXTENSION_NAME) + 1) == 0) {
      if (extension.version == ZE_EXTERNAL_SEMAPHORE_EXT_VERSION_1_0) {
        ZeExternalSemaphoreExtensionSupported = true;
      }
    }
    if (strncmp(extension.name, ZE_EU_COUNT_EXT_NAME,
                strlen(ZE_EU_COUNT_EXT_NAME) + 1) == 0) {
      if (extension.version == ZE_EU_COUNT_EXT_VERSION_1_0) {
        ZeDriverEuCountExtensionFound = true;
      }
    }
    if (strncmp(extension.name, ZE_BINDLESS_IMAGE_EXP_NAME,
                strlen(ZE_BINDLESS_IMAGE_EXP_NAME) + 1) == 0) {
      if (extension.version == ZE_BINDLESS_IMAGE_EXP_VERSION_1_0) {
        ZeBindlessImagesExtensionSupported = true;
      }
    }
    if (strncmp(extension.name, ZE_DEVICE_LUID_EXT_NAME,
                strlen(ZE_DEVICE_LUID_EXT_NAME) + 1) == 0) {
      if (extension.version == ZE_DEVICE_LUID_EXT_VERSION_1_0) {
        ZeLUIDSupported = true;
      }
    }
    if (strncmp(extension.name, ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME,
                strlen(ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME) + 1) == 0) {
      if (extension.version == ZE_EXTERNAL_MEMMAP_SYSMEM_EXT_VERSION_CURRENT) {
        ZeExternalMemoryMappingExtensionSupported = true;
      }
    }
    zeDriverExtensionMap[extension.name] = extension.version;
  }

  const auto StableGraphExtension =
      zeDriverExtensionMap.find(ZE_RECORD_REPLAY_GRAPH_EXT_NAME);
  const bool ZeStableGraphExtensionSupported =
      StableGraphExtension != zeDriverExtensionMap.end() &&
      StableGraphExtension->second >= ZE_RECORD_REPLAY_GRAPH_EXT_VERSION_1_0;

  // Fallback for drivers that have not yet adopted the stable record & replay
  // graph extension and still expose only the experimental variant. The
  // experimental extension uses different entry-point names (Exp suffix) and a
  // different parameter order for a few functions; both differences are handled
  // when the function pointers are populated below.
  constexpr char ZeRecordReplayGraphExpName[] =
      "ZE_experimental_record_replay_graph";
  const auto ExpGraphExtension =
      zeDriverExtensionMap.find(ZeRecordReplayGraphExpName);
  const bool ZeExpGraphExtensionSupported =
      !ZeStableGraphExtensionSupported &&
      ExpGraphExtension != zeDriverExtensionMap.end() &&
      ExpGraphExtension->second >= ZE_MAKE_VERSION(1, 0);

  const bool ZeGraphExtensionSupported =
      ZeStableGraphExtensionSupported || ZeExpGraphExtensionSupported;

  ZE2UR_CALL(zelLoaderTranslateHandle, (ZEL_HANDLE_DRIVER, ZeDriver,
                                        (void **)&ZeDriverHandleExpTranslated));

  // Check if intel Driver Version Extension is supported.
  ZeDriverVersionString.setZeDriverVersionString(this);
  // Cache driver properties
  ZeStruct<ze_driver_properties_t> ZeDriverProperties;
  ZE2UR_CALL(zeDriverGetProperties, (ZeDriver, &ZeDriverProperties));
  if (!ZeDriverVersionString.Supported) {
    uint32_t DriverVersion = ZeDriverProperties.driverVersion;
    // Intel Level-Zero GPU driver stores version as:
    // | 31 - 24 | 23 - 16 | 15 - 0 |
    // |  Major  |  Minor  | Build  |
    auto VersionMajor = std::to_string((DriverVersion & 0xFF000000) >> 24);
    auto VersionMinor = std::to_string((DriverVersion & 0x00FF0000) >> 16);
    auto VersionBuild = std::to_string(DriverVersion & 0x0000FFFF);
    ZeDriverVersion = VersionMajor + "." + VersionMinor + "." + VersionBuild;
  } else {
    size_t sizeOfDriverString = 0;
    ZeDriverVersionString.getDriverVersionString(ZeDriverHandleExpTranslated,
                                                 nullptr, &sizeOfDriverString);
    ZeDriverVersion.resize(sizeOfDriverString);
    ZeDriverVersionString.getDriverVersionString(ZeDriverHandleExpTranslated,
                                                 ZeDriverVersion.data(),
                                                 &sizeOfDriverString);
  }

  auto DriverSkiplist = getenv_to_vec("SYCL_UR_L0_DRIVER_SKIPLIST");
  if (!DriverSkiplist.has_value()) {
    DriverSkiplist = DriverSkiplistDefault;
  }

  UR_LOG(DEBUG, "Level Zero Driver version: {}", ZeDriverVersion);
  for (const auto &version : DriverSkiplist.value()) {
    UR_LOG(DEBUG, "Checking driver version {} against skiplist entry {}",
           ZeDriverVersion, version);
    if (version == ZeDriverVersion) {
      UR_LOG(WARN,
             "Skipping Level Zero driver due to the driver version: {} "
             "matches a skiplist entry (set SYCL_UR_L0_DRIVER_SKIPLIST to "
             "override)",
             version);
      IsDriverVersionSkipListed = true;
      return UR_RESULT_ERROR_UNINITIALIZED;
    }
  }

  // Check if import user ptr into USM feature has been requested.
  // If yes, then set up L0 API pointers if the platform supports it.
  ZeUSMImport.setZeUSMImport(this);

  if (ZeExternalSemaphoreExtensionSupported) {
#ifdef UR_STATIC_LEVEL_ZERO
    ZeExternalSemaphoreExt.zexImportExternalSemaphoreExp =
        zeDeviceImportExternalSemaphoreExt;
    ZeExternalSemaphoreExt.zexCommandListAppendWaitExternalSemaphoresExp =
        zeCommandListAppendWaitExternalSemaphoreExt;
    ZeExternalSemaphoreExt.zexCommandListAppendSignalExternalSemaphoresExp =
        zeCommandListAppendSignalExternalSemaphoreExt;
    ZeExternalSemaphoreExt.zexDeviceReleaseExternalSemaphoreExp =
        zeDeviceReleaseExternalSemaphoreExt;
#else
    ZeExternalSemaphoreExt.zexImportExternalSemaphoreExp =
        (ze_pfnDeviceImportExternalSemaphoreExt_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeDeviceImportExternalSemaphoreExt");

    ZeExternalSemaphoreExt.zexCommandListAppendWaitExternalSemaphoresExp =
        (ze_pfnCommandListAppendWaitExternalSemaphoreExt_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListAppendWaitExternalSemaphoreExt");

    ZeExternalSemaphoreExt.zexCommandListAppendSignalExternalSemaphoresExp =
        (ze_pfnCommandListAppendSignalExternalSemaphoreExt_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListAppendSignalExternalSemaphoreExt");

    ZeExternalSemaphoreExt.zexDeviceReleaseExternalSemaphoreExp =
        (ze_pfnDeviceReleaseExternalSemaphoreExt_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeDeviceReleaseExternalSemaphoreExt");
#endif
    ZeExternalSemaphoreExt.Supported |=
        ZeExternalSemaphoreExt.zexImportExternalSemaphoreExp != nullptr;
    ZeExternalSemaphoreExt.Supported |=
        ZeExternalSemaphoreExt.zexCommandListAppendWaitExternalSemaphoresExp !=
        nullptr;
    ZeExternalSemaphoreExt.Supported |=
        ZeExternalSemaphoreExt
            .zexCommandListAppendSignalExternalSemaphoresExp != nullptr;
    ZeExternalSemaphoreExt.Supported |=
        ZeExternalSemaphoreExt.zexDeviceReleaseExternalSemaphoreExp != nullptr;
  }

  // Check if mutable command list extension is supported and initialize
  // function pointers.
  if (MutableCommandListSpecExtensionSupported) {
#ifdef UR_STATIC_LEVEL_ZERO
    ZeMutableCmdListExt.zexCommandListGetNextCommandIdExp =
        zeCommandListGetNextCommandIdExp;
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandsExp =
        zeCommandListUpdateMutableCommandsExp;
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandSignalEventExp =
        zeCommandListUpdateMutableCommandSignalEventExp;
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandWaitEventsExp =
        zeCommandListUpdateMutableCommandWaitEventsExp;
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandKernelsExp =
        zeCommandListUpdateMutableCommandKernelsExp;
    ZeMutableCmdListExt.zexCommandListGetNextCommandIdWithKernelsExp =
        zeCommandListGetNextCommandIdWithKernelsExp;
#else
    ZeMutableCmdListExt.zexCommandListGetNextCommandIdExp =
        (ze_pfnCommandListGetNextCommandIdExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListGetNextCommandIdExp");
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandsExp =
        (ze_pfnCommandListUpdateMutableCommandsExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListUpdateMutableCommandsExp");
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandSignalEventExp =
        (ze_pfnCommandListUpdateMutableCommandSignalEventExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListUpdateMutableCommandSignalEventExp");
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandWaitEventsExp =
        (ze_pfnCommandListUpdateMutableCommandWaitEventsExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListUpdateMutableCommandWaitEventsExp");
    ZeMutableCmdListExt.zexCommandListUpdateMutableCommandKernelsExp =
        (ze_pfnCommandListUpdateMutableCommandKernelsExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListUpdateMutableCommandKernelsExp");
    ZeMutableCmdListExt.zexCommandListGetNextCommandIdWithKernelsExp =
        (ze_pfnCommandListGetNextCommandIdWithKernelsExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListGetNextCommandIdWithKernelsExp");
#endif
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListGetNextCommandIdExp != nullptr;
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListGetNextCommandIdWithKernelsExp !=
        nullptr;
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListUpdateMutableCommandKernelsExp !=
        nullptr;
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListUpdateMutableCommandWaitEventsExp !=
        nullptr;
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListUpdateMutableCommandSignalEventExp !=
        nullptr;
    ZeMutableCmdListExt.Supported |=
        ZeMutableCmdListExt.zexCommandListUpdateMutableCommandsExp != nullptr;
    ZeMutableCmdListExt.LoaderExtension = true;
  } else {
    ZeMutableCmdListExt.Supported |=
        (ZE_CALL_NOCHECK(
             zeDriverGetExtensionFunctionAddress,
             (ZeDriver, "zeCommandListGetNextCommandIdExp",
              reinterpret_cast<void **>(
                  &ZeMutableCmdListExt.zexCommandListGetNextCommandIdExp))) ==
         0);

    ZeMutableCmdListExt.Supported &=
        (ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                         (ZeDriver, "zeCommandListUpdateMutableCommandsExp",
                          reinterpret_cast<void **>(
                              &ZeMutableCmdListExt
                                   .zexCommandListUpdateMutableCommandsExp))) ==
         0);

    ZeMutableCmdListExt.Supported &=
        (ZE_CALL_NOCHECK(
             zeDriverGetExtensionFunctionAddress,
             (ZeDriver, "zeCommandListUpdateMutableCommandSignalEventExp",
              reinterpret_cast<void **>(
                  &ZeMutableCmdListExt
                       .zexCommandListUpdateMutableCommandSignalEventExp))) ==
         0);

    ZeMutableCmdListExt.Supported &=
        (ZE_CALL_NOCHECK(
             zeDriverGetExtensionFunctionAddress,
             (ZeDriver, "zeCommandListUpdateMutableCommandWaitEventsExp",
              reinterpret_cast<void **>(
                  &ZeMutableCmdListExt
                       .zexCommandListUpdateMutableCommandWaitEventsExp))) ==
         0);
    ZeMutableCmdListExt.Supported &=
        (ZE_CALL_NOCHECK(
             zeDriverGetExtensionFunctionAddress,
             (ZeDriver, "zeCommandListUpdateMutableCommandKernelsExp",
              reinterpret_cast<void **>(
                  &ZeMutableCmdListExt
                       .zexCommandListUpdateMutableCommandKernelsExp))) == 0);

    ZeMutableCmdListExt.Supported &=
        (ZE_CALL_NOCHECK(
             zeDriverGetExtensionFunctionAddress,
             (ZeDriver, "zeCommandListGetNextCommandIdWithKernelsExp",
              reinterpret_cast<void **>(
                  &ZeMutableCmdListExt
                       .zexCommandListGetNextCommandIdWithKernelsExp))) == 0);
  }

  // Check if ImmediateAppendCommandList is supported and initialize the
  // function pointer.
  if (ZeImmediateCommandListAppendExtensionFound) {
#ifdef UR_STATIC_LEVEL_ZERO
    ZeCommandListImmediateAppendExt
        .zeCommandListImmediateAppendCommandListsExp =
        zeCommandListImmediateAppendCommandListsExp;
#else
    ZeCommandListImmediateAppendExt
        .zeCommandListImmediateAppendCommandListsExp =
        (ze_pfnCommandListImmediateAppendCommandListsExp_t)
            ur_loader::LibLoader::getFunctionPtr(
                GlobalAdapter->processHandle,
                "zeCommandListImmediateAppendCommandListsExp");
#endif
    ZeCommandListImmediateAppendExt.Supported =
        ZeCommandListImmediateAppendExt
            .zeCommandListImmediateAppendCommandListsExp != nullptr;
  }

  if (ZeApiVersion >= ZE_API_VERSION_1_15) {
    ZeImageGetDeviceOffsetExt.zeImageGetDeviceOffsetExp =
        zeImageGetDeviceOffsetExp;
    ZeMemGetPitchFor2dImageExt.zeMemGetPitchFor2dImage =
        zeMemGetPitchFor2dImage;
  } else {
    ZE_CALL_NOCHECK(
        zeDriverGetExtensionFunctionAddress,
        (ZeDriver, "zeImageGetDeviceOffsetExp",
         reinterpret_cast<void **>(
             &ZeImageGetDeviceOffsetExt.zeImageGetDeviceOffsetExp)));
    ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                    (ZeDriver, "zeMemGetPitchFor2dImage",
                     reinterpret_cast<void **>(
                         &ZeMemGetPitchFor2dImageExt.zeMemGetPitchFor2dImage)));
  }

  ZeImageGetDeviceOffsetExt.Supported =
      ZeImageGetDeviceOffsetExt.zeImageGetDeviceOffsetExp != nullptr;
  ZeMemGetPitchFor2dImageExt.Supported =
      ZeMemGetPitchFor2dImageExt.zeMemGetPitchFor2dImage != nullptr;

#ifdef UR_STATIC_LEVEL_ZERO
  zeModuleCheckCompatibility = ::zeModuleCheckCompatibility;
#else
  zeModuleCheckCompatibility =
      reinterpret_cast<ze_pfnModuleCheckCompatibility_t>(
          ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                               "zeModuleCheckCompatibility"));
#endif

  if (ZeGraphExtensionSupported) {
    const bool UseExp = ZeExpGraphExtensionSupported;
    ZeGraphExt.UsesLegacyExperimentalApi = UseExp;

    if (UseExp) {
      // Older drivers only expose the experimental variant, and only through
      // zeDriverGetExtensionFunctionAddress name lookup.
      //
      // Populate Graph Extension structure. Mandatory graph functions whose
      // signature is identical between the stable and experimental variants;
      // only the entry-point name (Exp vs Ext suffix) differs.
      std::unordered_map<std::string, void **> ZeGraphFuncNameToAddrMap = {
          {"zeCommandListBeginGraphCaptureExp",
           reinterpret_cast<void **>(
               &ZeGraphExt.zeCommandListBeginGraphCaptureExp)},
          {"zeCommandListBeginCaptureIntoGraphExp",
           reinterpret_cast<void **>(
               &ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp)},
          {"zeCommandListAppendGraphExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeCommandListAppendGraphExp)},
          {"zeGraphDestroyExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeGraphDestroyExp)},
          {"zeExecutableGraphDestroyExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeExecutableGraphDestroyExp)},
          {"zeCommandListIsGraphCaptureEnabledExp",
           reinterpret_cast<void **>(
               &ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp)},
          {"zeGraphIsEmptyExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeGraphIsEmptyExp)},
          {"zeGraphDumpContentsExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeGraphDumpContentsExp)},
          // Mandatory functions whose parameter order differs from the stable
          // API. They are loaded into variant-specific fields and dispatched
          // through the wrapper helpers on ZeGraphExtension.
          {"zeGraphCreateExp",
           reinterpret_cast<void **>(&ZeGraphExt.zeGraphCreateExpLegacy)},
          {"zeCommandListEndGraphCaptureExp",
           reinterpret_cast<void **>(
               &ZeGraphExt.zeCommandListEndGraphCaptureExpLegacy)},
          {"zeCommandListInstantiateGraphExp",
           reinterpret_cast<void **>(
               &ZeGraphExt.zeCommandListInstantiateGraphExpLegacy)},
      };

      ZeGraphExt.Supported = true;
      for (auto &[funcName, funcAddr] : ZeGraphFuncNameToAddrMap) {
        ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                        (ZeDriver, funcName.c_str(), funcAddr));
        ZeGraphExt.Supported &= (*funcAddr != nullptr);
      }

      // Optional graph functions. If the function is not supported due to
      // driver version, then still mark graphs as supported and only return
      // unsupported code in affected function.
      std::unordered_map<std::string, void **>
          ZeGraphOptionalFuncNameToAddrMap = {
              {"zeCommandListGetGraphExp",
               reinterpret_cast<void **>(&ZeGraphExt.zeCommandListGetGraphExp)},
              {"zeGraphSetDestructionCallbackExp",
               reinterpret_cast<void **>(
                   &ZeGraphExt.zeGraphSetDestructionCallbackExp)},
          };

      for (auto &[funcName, funcAddr] : ZeGraphOptionalFuncNameToAddrMap) {
        ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                        (ZeDriver, funcName.c_str(), funcAddr));
      }
    } else {
      // The stable record & replay graph functions are ordinary Core API
      // entry points (ZE_APIEXPORT in ze_api.h), not zex-prefixed extension
      // functions, so unlike the experimental variant they are never
      // registered with zeDriverGetExtensionFunctionAddress. The loader
      // exports them directly (it resolves each one to the driver's DDI
      // table entry internally via zeGetGraphProcAddrTable /
      // zeGetExecutableGraphProcAddrTable at init time), so they can be
      // resolved the same way as other >=1.15 Core API additions below.
#ifdef UR_STATIC_LEVEL_ZERO
      ZeGraphExt.zeCommandListBeginGraphCaptureExp =
          (decltype(ZeGraphExt.zeCommandListBeginGraphCaptureExp))
              zeCommandListBeginGraphCaptureExt;
      ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp =
          (decltype(ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp))
              zeCommandListBeginCaptureIntoGraphExt;
      ZeGraphExt.zeCommandListEndGraphCaptureExp =
          (decltype(ZeGraphExt.zeCommandListEndGraphCaptureExp))
              zeCommandListEndGraphCaptureExt;
      ZeGraphExt.zeCommandListAppendGraphExp =
          (decltype(ZeGraphExt.zeCommandListAppendGraphExp))
              zeCommandListAppendGraphExt;
      ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp =
          (decltype(ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp))
              zeCommandListIsGraphCaptureEnabledExt;
      ZeGraphExt.zeCommandListGetGraphExp =
          (decltype(ZeGraphExt.zeCommandListGetGraphExp))
              zeCommandListGetGraphExt;
      ZeGraphExt.zeGraphCreateExp =
          (decltype(ZeGraphExt.zeGraphCreateExp))zeGraphCreateExt;
      ZeGraphExt.zeCommandListInstantiateGraphExp =
          (decltype(ZeGraphExt.zeCommandListInstantiateGraphExp))
              zeGraphInstantiateExt;
      ZeGraphExt.zeGraphIsEmptyExp =
          (decltype(ZeGraphExt.zeGraphIsEmptyExp))zeGraphIsEmptyExt;
      ZeGraphExt.zeGraphDumpContentsExp =
          (decltype(ZeGraphExt.zeGraphDumpContentsExp))zeGraphDumpContentsExt;
      ZeGraphExt.zeGraphDestroyExp =
          (decltype(ZeGraphExt.zeGraphDestroyExp))zeGraphDestroyExt;
      ZeGraphExt.zeGraphSetDestructionCallbackExp =
          (decltype(ZeGraphExt.zeGraphSetDestructionCallbackExp))
              zeGraphSetDestructionCallbackExt;
      ZeGraphExt.zeExecutableGraphDestroyExp =
          (decltype(ZeGraphExt.zeExecutableGraphDestroyExp))
              zeExecutableGraphDestroyExt;
#else
      ZeGraphExt.zeCommandListBeginGraphCaptureExp =
          (decltype(ZeGraphExt.zeCommandListBeginGraphCaptureExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle,
                  "zeCommandListBeginGraphCaptureExt");
      ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp =
          (decltype(ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle,
                  "zeCommandListBeginCaptureIntoGraphExt");
      ZeGraphExt.zeCommandListEndGraphCaptureExp =
          (decltype(ZeGraphExt.zeCommandListEndGraphCaptureExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle,
                  "zeCommandListEndGraphCaptureExt");
      ZeGraphExt.zeCommandListAppendGraphExp =
          (decltype(ZeGraphExt.zeCommandListAppendGraphExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle, "zeCommandListAppendGraphExt");
      ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp =
          (decltype(ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle,
                  "zeCommandListIsGraphCaptureEnabledExt");
      ZeGraphExt.zeCommandListGetGraphExp =
          (decltype(ZeGraphExt.zeCommandListGetGraphExp))
              ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                                   "zeCommandListGetGraphExt");
      ZeGraphExt.zeGraphCreateExp = (decltype(ZeGraphExt.zeGraphCreateExp))
          ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                               "zeGraphCreateExt");
      ZeGraphExt.zeCommandListInstantiateGraphExp =
          (decltype(ZeGraphExt.zeCommandListInstantiateGraphExp))
              ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                                   "zeGraphInstantiateExt");
      ZeGraphExt.zeGraphIsEmptyExp = (decltype(ZeGraphExt.zeGraphIsEmptyExp))
          ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                               "zeGraphIsEmptyExt");
      ZeGraphExt.zeGraphDumpContentsExp =
          (decltype(ZeGraphExt.zeGraphDumpContentsExp))
              ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                                   "zeGraphDumpContentsExt");
      ZeGraphExt.zeGraphDestroyExp = (decltype(ZeGraphExt.zeGraphDestroyExp))
          ur_loader::LibLoader::getFunctionPtr(GlobalAdapter->processHandle,
                                               "zeGraphDestroyExt");
      ZeGraphExt.zeGraphSetDestructionCallbackExp =
          (decltype(ZeGraphExt.zeGraphSetDestructionCallbackExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle,
                  "zeGraphSetDestructionCallbackExt");
      ZeGraphExt.zeExecutableGraphDestroyExp =
          (decltype(ZeGraphExt.zeExecutableGraphDestroyExp))
              ur_loader::LibLoader::getFunctionPtr(
                  GlobalAdapter->processHandle, "zeExecutableGraphDestroyExt");
#endif

      // zeCommandListGetGraphExt and zeGraphSetDestructionCallbackExt are
      // optional: don't let their absence clear Supported, only the
      // mandatory functions do.
      ZeGraphExt.Supported =
          (ZeGraphExt.zeCommandListBeginGraphCaptureExp != nullptr) &&
          (ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp != nullptr) &&
          (ZeGraphExt.zeCommandListEndGraphCaptureExp != nullptr) &&
          (ZeGraphExt.zeCommandListAppendGraphExp != nullptr) &&
          (ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp != nullptr) &&
          (ZeGraphExt.zeGraphCreateExp != nullptr) &&
          (ZeGraphExt.zeCommandListInstantiateGraphExp != nullptr) &&
          (ZeGraphExt.zeGraphIsEmptyExp != nullptr) &&
          (ZeGraphExt.zeGraphDumpContentsExp != nullptr) &&
          (ZeGraphExt.zeGraphDestroyExp != nullptr) &&
          (ZeGraphExt.zeExecutableGraphDestroyExp != nullptr);
    }

    // zeGraphGetIdExt must be special-cased: it isn't part of the graph DDI
    // tables above, and querying its address on drivers that predate its
    // support leads to memory corruption errors in
    // sycl/test-e2e/Adapters/level_zero/ tests, so manually check the driver
    // version until the issue is resolved.
    if (this->isDriverVersionNewerOrSimilar(1, 15, 38921)) {
      ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                      (ZeDriver, "zeGraphGetIdExt",
                       reinterpret_cast<void **>(&ZeGraphExt.zeGraphGetIdExt)));
    } else {
      ZeGraphExt.zeGraphGetIdExt = nullptr;
    }
  }

  if (this->isDriverVersionNewerOrSimilar(1, 14, 36035)) {
    ZeCommandListAppendLaunchKernelWithArgumentsExt.Supported = true;
  } else {
    ZeCommandListAppendLaunchKernelWithArgumentsExt.Supported = false;
  }

  // Check if the driver supports zeCommandListAppendLaunchKernelWithArguments()
  // with cooperative mode (version >= 1.6.35005)
  ZeCommandListAppendLaunchKernelWithArgumentsExt
      .DriverSupportsCooperativeKernelLaunchWithArgs =
      this->isDriverVersionNewerOrSimilar(1, 6, 35005);

  ZeCommandListAppendLaunchKernelWithArgumentsExt
      .DisableZeLaunchKernelWithArgs =
      getenv_tobool("UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS", false);

  if (this->isDriverVersionNewerOrSimilar(1, 17, 0)) {
    ZeHostTaskExt.zeCommandListAppendHostFunction =
        zeCommandListAppendHostFunction;
  } else {
    ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                    (ZeDriver, "zeCommandListAppendHostFunction",
                     reinterpret_cast<void **>(
                         &ZeHostTaskExt.zeCommandListAppendHostFunction)));
  }

  ZeHostTaskExt.Supported =
      ZeHostTaskExt.zeCommandListAppendHostFunction != nullptr;

  // ZE_COMMAND_QUEUE_FLAG_COPY_OFFLOAD_HINT flag is support since L0 v1.14.0
  ZeCopyOffloadQueueFlagSupported =
      this->isDriverVersionNewerOrSimilar(1, 14, 0);

  // ZE_COMMAND_LIST_FLAG_COPY_OFFLOAD_HINT flag is support since L0 v1.15.0
  ZeCopyOffloadListFlagSupported =
      this->isDriverVersionNewerOrSimilar(1, 15, 0);

  // ze_event_sync_mode_desc_t is supported since L0 v1.15.0
  ZeEventSyncModeSupported = this->isDriverVersionNewerOrSimilar(1, 15, 0);

  ZE_CALL_NOCHECK(
      zeDriverGetExtensionFunctionAddress,
      (ZeDriver, "zeDeviceGetVectorWidthPropertiesExt",
       reinterpret_cast<void **>(
           &ZeDeviceVectorWidthExt.zeDeviceGetVectorWidthPropertiesExt)));

  ZeDeviceVectorWidthExt.Supported =
      ZeDeviceVectorWidthExt.zeDeviceGetVectorWidthPropertiesExt != nullptr;

  ZE_CALL_NOCHECK(zeDriverGetExtensionFunctionAddress,
                  (ZeDriver, "zeDeviceGetPriorityLevels",
                   reinterpret_cast<void **>(
                       &ZeQueuePriorityExt.zeDeviceGetPriorityLevels)));

  ZeQueuePriorityExt.Supported =
      ZeQueuePriorityExt.zeDeviceGetPriorityLevels != nullptr;

  const auto MemGetHandleForAddressRangeExtension = zeDriverExtensionMap.find(
      UR_ZE_INTEL_MEM_GET_HANDLE_FOR_ADDRESS_RANGE_EXP_NAME);
  if (MemGetHandleForAddressRangeExtension != zeDriverExtensionMap.end() &&
      MemGetHandleForAddressRangeExtension->second >= ZE_MAKE_VERSION(1, 0)) {
    ZE_CALL_NOCHECK(
        zeDriverGetExtensionFunctionAddress,
        (ZeDriver, "zeIntelMemGetHandleForAddressRange",
         reinterpret_cast<void **>(&ZeMemGetHandleForAddressRangeExt
                                        .zeIntelMemGetHandleForAddressRange)));
  }
  ZeMemGetHandleForAddressRangeExt.Supported =
      ZeMemGetHandleForAddressRangeExt.zeIntelMemGetHandleForAddressRange !=
      nullptr;
  return UR_RESULT_SUCCESS;
}

// Checks whether the driver accepts ze_event_ext_flags_desc_t as pNext of
// zeCommandListAppendSignalEventWithParameters. Drivers that don't know the
// descriptor reject it, like any unknown pNext structure, with
// ZE_RESULT_ERROR_UNSUPPORTED_FEATURE, and a failed append during a graph
// capture breaks that capture. So the descriptor is tried here first, on a
// temporary immediate command list that is not capturing, and without flags,
// because ZE_EVENT_EXT_FLAG_APPEND_GRAPH_EXTERNAL is only valid while
// recording.
static bool probeEventExtFlagsDesc(ze_driver_handle_t ZeDriver,
                                   ur_device_handle_t Device) {
  const int32_t Ordinal =
      Device->QueueGroup[ur_device_handle_t_::queue_group_info_t::Compute]
          .ZeOrdinal;
  if (Ordinal < 0) {
    return false;
  }

  ZeStruct<ze_context_desc_t> ContextDesc;
  ZeStruct<ze_command_queue_desc_t> QueueDesc;
  QueueDesc.ordinal = static_cast<uint32_t>(Ordinal);
  QueueDesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  ZeStruct<ze_event_counter_based_desc_t> EventDesc;
  EventDesc.flags = ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE |
                    ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE;
  EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;

  ze_context_handle_t ZeContext = nullptr;
  ze_command_list_handle_t ZeCommandList = nullptr;
  ze_event_handle_t ZeEvent = nullptr;
  ze_result_t ZeResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
  if (ZE_CALL_NOCHECK(zeContextCreate, (ZeDriver, &ContextDesc, &ZeContext)) ==
          ZE_RESULT_SUCCESS &&
      ZE_CALL_NOCHECK(zeCommandListCreateImmediate,
                      (ZeContext, Device->ZeDevice, &QueueDesc,
                       &ZeCommandList)) == ZE_RESULT_SUCCESS &&
      ZE_CALL_NOCHECK(zeEventCounterBasedCreate,
                      (ZeContext, Device->ZeDevice, &EventDesc, &ZeEvent)) ==
          ZE_RESULT_SUCCESS) {
    ZeStruct<ze_event_ext_flags_desc_t> FlagsDesc; // flags = 0
    ZeResult = ZE_CALL_NOCHECK(zeCommandListAppendSignalEventWithParameters,
                               (ZeCommandList, &FlagsDesc, ZeEvent));
    if (ZeResult == ZE_RESULT_SUCCESS) {
      ZE_CALL_NOCHECK(zeCommandListHostSynchronize,
                      (ZeCommandList, UINT64_MAX));
    }
  }

  if (ZeEvent) {
    ZE_CALL_NOCHECK(zeEventDestroy, (ZeEvent));
  }
  if (ZeCommandList) {
    ZE_CALL_NOCHECK(zeCommandListDestroy, (ZeCommandList));
  }
  if (ZeContext) {
    ZE_CALL_NOCHECK(zeContextDestroy, (ZeContext));
  }

  UR_LOG(INFO,
         "ze_event_ext_flags_desc_t probe returned 0x{}, graph-external "
         "events are {}supported",
         logger::toHex(ZeResult), ZeResult == ZE_RESULT_SUCCESS ? "" : "not ");
  return ZeResult == ZE_RESULT_SUCCESS;
}

bool ur_platform_handle_t_::isGraphExternalEventsSupported(
    ur_device_handle_t Device) {
  // The probe needs the core counter-based event API (spec 1.15); a driver
  // without it doesn't know the descriptor, which is newer, either.
  if (!ZeGraphExt.Supported || !ZeCounterBasedEventsCoreApiSupported) {
    return false;
  }
  std::call_once(ZeGraphExt.ExternalEventsProbed, [&] {
    ZeGraphExt.ExternalEventsSupported =
        probeEventExtFlagsDesc(ZeDriver, Device);
  });
  return ZeGraphExt.ExternalEventsSupported;
}

bool ur_platform_handle_t_::allowDriverInOrderLists(bool OnlyIfRequested) {
  // Use in-order lists implementation from L0 driver instead
  // of adapter's implementation.

  // The following driver version is known to be passing and only this or newer
  // drivers should be allowed by default for in order lists.
#define L0_DRIVER_INORDER_MINOR_VERSION 6
#define L0_DRIVER_INORDER_PATCH_VERSION 32149

  static const bool UseEnvVarDriverInOrderLists = [&] {
    const char *UrRet = std::getenv("UR_L0_USE_DRIVER_INORDER_LISTS");
    return UrRet ? std::atoi(UrRet) != 0 : false;
  }();
  static const bool UseDriverInOrderLists = [this] {
    bool CompatibleDriver = this->isDriverVersionNewerOrSimilar(
        1, L0_DRIVER_INORDER_MINOR_VERSION, L0_DRIVER_INORDER_PATCH_VERSION);
    return CompatibleDriver || UseEnvVarDriverInOrderLists;
  }();

  return OnlyIfRequested ? UseEnvVarDriverInOrderLists : UseDriverInOrderLists;
}

/// Checks the version of the level-zero driver.
/// @param VersionMajor Major verion number to compare to.
/// @param VersionMinor Minor verion number to compare to.
/// @param VersionBuild Build verion number to compare to.
/// @return true is the version of the driver is higher than or equal to the
/// compared version
bool ur_platform_handle_t_::isDriverVersionNewerOrSimilar(
    uint32_t VersionMajor, uint32_t VersionMinor, uint32_t VersionBuild) {
  uint32_t DriverVersionMajor = 0;
  uint32_t DriverVersionMinor = 0;
  uint32_t DriverVersionBuild = 0;
  if (!ZeDriverVersionString.Supported) {
    ZeStruct<ze_driver_properties_t> ZeDriverProperties;
    ZE2UR_CALL(zeDriverGetProperties, (ZeDriver, &ZeDriverProperties));
    uint32_t DriverVersion = ZeDriverProperties.driverVersion;
    DriverVersionMajor = (DriverVersion & 0xFF000000) >> 24;
    DriverVersionMinor = (DriverVersion & 0x00FF0000) >> 16;
    DriverVersionBuild = DriverVersion & 0x0000FFFF;
  } else {
    std::string DriverVersionStr;
    size_t sizeOfDriverString = 0;
    ZeDriverVersionString.getDriverVersionString(ZeDriverHandleExpTranslated,
                                                 nullptr, &sizeOfDriverString);
    DriverVersionStr.resize(sizeOfDriverString);
    ZeDriverVersionString.getDriverVersionString(ZeDriverHandleExpTranslated,
                                                 DriverVersionStr.data(),
                                                 &sizeOfDriverString);

    // Intel driver version string is in the format:
    // Major.Minor.Build+Hotfix where hotfix is optional.
    std::stringstream VersionString(DriverVersionStr);

    std::string VersionValue;
    std::vector<std::string> VersionValues;
    char VersionDelim = '.';
    char HotfixDelim = '+';

    while (getline(VersionString, VersionValue, VersionDelim)) {
      VersionValues.push_back(VersionValue);
    }
    // If the extension exists, but the string value comes by empty or
    // malformed, assume this is a developer driver.
    if (VersionValues.size() >= 3) {
      DriverVersionMajor = atoi(VersionValues[0].c_str());
      DriverVersionMinor = atoi(VersionValues[1].c_str());
      std::stringstream HotfixString(VersionValues[2]);
      std::vector<std::string> BuildHotfixVersionValues;
      // Check to see if there is a hotfix value and strip it off.
      while (getline(HotfixString, VersionValue, HotfixDelim)) {
        BuildHotfixVersionValues.push_back(VersionValue);
      }
      DriverVersionBuild = atoi(BuildHotfixVersionValues[0].c_str());
    } else {
      return true;
    }
  }
  return std::make_tuple(DriverVersionMajor, DriverVersionMinor,
                         DriverVersionBuild) >=
         std::make_tuple(VersionMajor, VersionMinor, VersionBuild);
}

// Get the cached PI device created for the L0 device handle.
// Return NULL if no such PI device found.
ur_device_handle_t
ur_platform_handle_t_::getDeviceFromNativeHandle(ze_device_handle_t ZeDevice) {

  ur_result_t Res = populateDeviceCacheIfNeeded();
  if (Res != UR_RESULT_SUCCESS) {
    return nullptr;
  }

  // TODO: our sub-sub-device representation is currently [Level-Zero device
  // handle + Level-Zero compute group/engine index], so there is now no 1:1
  // mapping from L0 device handle to PI device assumed in this function. Until
  // Level-Zero adds unique ze_device_handle_t for sub-sub-devices, here we
  // filter out PI sub-sub-devices.
  std::shared_lock<ur_shared_mutex> Lock(URDevicesCacheMutex);
  auto it = std::find_if(URDevicesCache.begin(), URDevicesCache.end(),
                         [&](std::unique_ptr<ur_device_handle_t_> &D) {
                           return D->ZeDevice == ZeDevice &&
                                  (D->RootDevice == nullptr ||
                                   D->RootDevice->RootDevice == nullptr);
                         });
  if (it != URDevicesCache.end()) {
    return (*it).get();
  }
  return nullptr;
}

ur_result_t
ur_platform_handle_t_::getRootDevice(ze_device_handle_t Device,
                                     ze_device_handle_t *RootDevice) const {
  *RootDevice = nullptr;
  // Older loaders may report UNINITIALIZED for a missing driver entry point.
  // Avoid the query based on the driver's advertised API version rather than
  // treating every UNINITIALIZED error as an unsupported feature.
  if (ZeApiVersion < ZE_API_VERSION_1_7)
    return UR_RESULT_SUCCESS;

  const auto Result =
      ZE_CALL_NOCHECK(zeDeviceGetRootDevice, (Device, RootDevice));
  if (Result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE ||
      Result == ZE_RESULT_ERROR_UNSUPPORTED_VERSION) {
    *RootDevice = nullptr;
    return UR_RESULT_SUCCESS;
  }
  return ze2urResult(Result);
}

// Check the device cache and load it if necessary.
ur_result_t ur_platform_handle_t_::populateDeviceCacheIfNeeded() {
  std::scoped_lock<ur_shared_mutex> Lock(URDevicesCacheMutex);

  if (DeviceCachePopulated) {
    return UR_RESULT_SUCCESS;
  }

  uint32_t ZeDeviceCount = 0;
  ZE2UR_CALL(zeDeviceGet, (ZeDriver, &ZeDeviceCount, nullptr));

  try {
    std::vector<ze_device_handle_t> ZeDevices(ZeDeviceCount);
    ZE2UR_CALL(zeDeviceGet, (ZeDriver, &ZeDeviceCount, ZeDevices.data()));

    for (uint32_t I = 0; I < ZeDeviceCount; ++I) {
      std::unique_ptr<ur_device_handle_t_> Device(
          new ur_device_handle_t_(ZeDevices[I], (ur_platform_handle_t)this));
      UR_CALL(Device->initialize());

      // Additionally we need to cache all sub-devices too, such that they
      // are readily visible to the urDeviceCreateWithNativeHandle.
      //
      uint32_t SubDevicesCount = 0;
      ZE2UR_CALL(zeDeviceGetSubDevices,
                 (Device->ZeDevice, &SubDevicesCount, nullptr));

      auto ZeSubdevices = new ze_device_handle_t[SubDevicesCount];
      ZE2UR_CALL(zeDeviceGetSubDevices,
                 (Device->ZeDevice, &SubDevicesCount, ZeSubdevices));

      // Wrap the Level Zero sub-devices into PI sub-devices, and add them to
      // cache.
      for (uint32_t SubI = 0; SubI < SubDevicesCount; ++SubI) {
        std::unique_ptr<ur_device_handle_t_> UrSubDevice(
            new ur_device_handle_t_(ZeSubdevices[SubI],
                                    (ur_platform_handle_t)this, Device.get()));
        auto Result = UrSubDevice->initialize();
        if (Result != UR_RESULT_SUCCESS) {
          delete[] ZeSubdevices;
          return Result;
        }

        // collect all the ordinals for the sub-sub-devices
        std::vector<int> Ordinals;

        uint32_t numQueueGroups = 0;
        ZE2UR_CALL(zeDeviceGetCommandQueueGroupProperties,
                   (UrSubDevice->ZeDevice, &numQueueGroups, nullptr));
        if (numQueueGroups == 0) {
          return UR_RESULT_ERROR_UNKNOWN;
        }
        std::vector<ZeStruct<ze_command_queue_group_properties_t>>
            QueueGroupProperties(numQueueGroups);
        ZE2UR_CALL(zeDeviceGetCommandQueueGroupProperties,
                   (UrSubDevice->ZeDevice, &numQueueGroups,
                    QueueGroupProperties.data()));

        for (uint32_t i = 0; i < numQueueGroups; i++) {
          if (QueueGroupProperties[i].flags &
                  ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE &&
              QueueGroupProperties[i].numQueues > 1) {
            Ordinals.push_back(i);
          }
        }

        // If isn't PVC, then submissions to different CCS can be executed on
        // the same EUs still, so we cannot treat them as sub-sub-devices.
        if (UrSubDevice->isPVC() || ExposeCSliceInAffinityPartitioning) {
          // Create PI sub-sub-devices with the sub-device for all the ordinals.
          // Each {ordinal, index} points to a specific CCS which constructs
          // a sub-sub-device at this point.
          //
          // FIXME: Level Zero creates multiple UrDevices for a single physical
          // device when sub-device is partitioned into sub-sub-devices.
          // Sub-sub-device is technically a command queue and we should not
          // build program for each command queue. UrDevice is probably not the
          // right abstraction for a Level Zero command queue.
          for (uint32_t J = 0; J < Ordinals.size(); ++J) {
            for (uint32_t K = 0;
                 K < QueueGroupProperties[Ordinals[J]].numQueues; ++K) {
              std::unique_ptr<ur_device_handle_t_> URSubSubDevice(
                  new ur_device_handle_t_(ZeSubdevices[SubI],
                                          (ur_platform_handle_t)this,
                                          UrSubDevice.get()));
              UR_CALL(URSubSubDevice->initialize(Ordinals[J], K));

              // save pointers to sub-sub-devices for quick retrieval in the
              // future.
              UrSubDevice->SubDevices.push_back(URSubSubDevice.get());
              URDevicesCache.push_back(std::move(URSubSubDevice));
            }
          }
        }

        // save pointers to sub-devices for quick retrieval in the future.
        Device->SubDevices.push_back(UrSubDevice.get());
        URDevicesCache.push_back(std::move(UrSubDevice));
      }
      delete[] ZeSubdevices;

      // When using ZE_FLAT_DEVICE_HIERARCHY=COMBINED, zeDeviceGet will
      // return tiles as devices, but we can get the card device handle
      // through zeDeviceGetRootDevice. We need to cache the card device
      // handle too, such that it is readily visible to the
      // urDeviceCreateWithNativeHandle.
      ze_device_handle_t RootDevice = nullptr;
      UR_CALL(getRootDevice(Device->ZeDevice, &RootDevice));

      if (RootDevice) {
        if (std::find_if(URDevicesCache.begin(), URDevicesCache.end(),
                         [&](auto &Dev) {
                           return Dev->ZeDevice == RootDevice;
                         }) == URDevicesCache.end()) {
          std::unique_ptr<ur_device_handle_t_> UrRootDevice(
              new ur_device_handle_t_(RootDevice, (ur_platform_handle_t)this));
          UR_CALL(UrRootDevice->initialize());
          URDevicesCache.push_back(std::move(UrRootDevice));
        }
      }

      // Save the root device in the cache for future uses.
      URDevicesCache.push_back(std::move(Device));
    }
  } catch (const std::bad_alloc &) {
    return UR_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  } catch (...) {
    return UR_RESULT_ERROR_UNKNOWN;
  }
  DeviceCachePopulated = true;

  size_t id = 0;
  for (auto &dev : URDevicesCache) {
    dev->Id = id++;
  }

  // Check if platform supports device synchronization by calling
  // zeDeviceSynchronize on the first device.
  // Don't call zeDeviceSynchronize if driver version is older than 1.13.36015,
  // it may cause a crash on older drivers.
  if (this->isDriverVersionNewerOrSimilar(1, 13, 36015) &&
      !URDevicesCache.empty()) {
    auto ZeDevice = URDevicesCache[0]->ZeDevice;
    auto ZeResult = ZE_CALL_NOCHECK(zeDeviceSynchronize, (ZeDevice));
    bool Supported = (ZeResult != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE &&
                      ZeResult != ZE_RESULT_ERROR_UNSUPPORTED_VERSION);
    ZeDeviceSynchronizeSupported = Supported;
  }

  for (auto &dev : URDevicesCache) {
    dev->peers = std::vector<ur_device_handle_t_::PeerStatus>(
        URDevicesCache.size(), ur_device_handle_t_::PeerStatus::NO_CONNECTION);

    for (size_t peerId = 0; peerId < URDevicesCache.size(); ++peerId) {
      if (peerId == dev->Id.value())
        continue;

      ZeStruct<ze_device_p2p_properties_t> p2pProperties;
      ZE2UR_CALL(
          zeDeviceGetP2PProperties,
          (dev->ZeDevice, URDevicesCache[peerId]->ZeDevice, &p2pProperties));
      if (!(p2pProperties.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS)) {
        UR_LOG(INFO,
               "p2p access to memory of dev:{} from dev:{} not possible due to "
               "lack of p2p property",
               peerId, dev->Id.value());
        continue;
      }

      ze_bool_t p2p;
      ZE2UR_CALL(zeDeviceCanAccessPeer,
                 (dev->ZeDevice, URDevicesCache[peerId]->ZeDevice, &p2p));
      if (!p2p) {
        UR_LOG(INFO,
               "p2p access to memory of dev:{} from dev:{} not possible due to "
               "no connection",
               peerId, dev->Id.value());
        continue;
      }

      // By default (i.e. unless SYCL_UR_L0_RESTRICT_USM_RESIDENCY_TO_P2P is
      // set), P2P access is treated as enabled for all connectable peers, so
      // that USM allocations are made resident on all of them without
      // requiring the user to call urUsmP2PEnablePeerAccessExp explicitly.
      if (restrictUsmResidencyToP2P()) {
        UR_LOG(INFO,
               "p2p access to memory of dev:{} from dev:{} can be enabled",
               peerId, dev->Id.value());
        dev->peers[peerId] = ur_device_handle_t_::PeerStatus::DISABLED;
      } else {
        UR_LOG(INFO,
               "p2p access to memory of dev:{} from dev:{} is enabled by "
               "default",
               peerId, dev->Id.value());
        dev->peers[peerId] = ur_device_handle_t_::PeerStatus::ENABLED;
      }
    }
  }

  return UR_RESULT_SUCCESS;
}

size_t ur_platform_handle_t_::getNumDevices() { return URDevicesCache.size(); }

ur_device_handle_t ur_platform_handle_t_::getDeviceById(DeviceId id) {
  for (auto &dev : URDevicesCache) {
    if (dev->Id == id) {
      return dev.get();
    }
  }
  return nullptr;
}

} // namespace ur::level_zero
