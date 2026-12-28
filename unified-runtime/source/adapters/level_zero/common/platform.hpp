//===--------- platform.hpp - Level Zero Adapter -------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <string_view>

#include "device.hpp"
#include "interfaces.hpp"
#include "unified-runtime/ur_api.h"
#include "ze_api.h"
#include "ze_ddi.h"
#include "zes_api.h"

namespace ur::level_zero {

struct ur_zes_device_handle_data_t {
  zes_device_handle_t ZesDevice;
  uint32_t SubDeviceId;
  ze_bool_t SubDevice = false;
};

struct ur_platform_handle_t_;
typedef struct ur_platform_handle_t_ *ur_platform_handle_t;

struct ur_platform_handle_t_ : ur::level_zero::ur_object_t, public ur_platform {
  ur_platform_handle_t_(ze_driver_handle_t Driver)
      : ZeDriver{Driver}, ZeApiVersion{ZE_API_VERSION_CURRENT} {}
  // Performs initialization of a newly constructed PI platform.
  ur_result_t initialize();

  // Level Zero lacks the notion of a platform, but there is a driver, which is
  // a pretty good fit to keep here.
  ze_driver_handle_t ZeDriver;

  // Adapter owning this platform. Set once when the platform is created and
  // valid for the platform's whole lifetime, since the adapter owns it.
  ur_adapter_handle_t_ *Adapter = nullptr;

  // Cache of the ZesDevices mapped to the ZeDevices for use in zes apis calls
  // based on a ze device handle.
  std::unordered_map<ze_device_handle_t, ur_zes_device_handle_data_t>
      ZedeviceToZesDeviceMap;

  // Given a multi driver scenario, the driver handle must be translated to the
  // internal driver handle to allow calls to driver experimental apis.
  // Populated by initialize() via zelLoaderTranslateHandle(); default-
  // initialized to nullptr so it is never read uninitialized if a use ever
  // races ahead of, or occurs despite a failure in, that initialization.
  ze_driver_handle_t ZeDriverHandleExpTranslated = nullptr;

  // Helper wrapper for working with Driver Version String extension in Level
  // Zero.
  ZeDriverVersionStringExtension ZeDriverVersionString;

  // Helper function to check if the driver supports Driver In Order Lists or
  // the User has Requested this support.
  bool allowDriverInOrderLists(bool OnlyIfRequested = false);

  // Cache versions info from zeDriverGetProperties.
  std::string ZeDriverVersion;
  std::string ZeDriverApiVersion;
  ze_api_version_t ZeApiVersion;

  bool IsDriverVersionSkipListed{false};

  // Checks whether the driver reports the extension with at least MinVersion.
  bool supportsExtension(std::string_view Name, uint32_t MinVersion = 0) const {
    const auto Extension = zeDriverExtensionMap.find(Name);
    return Extension != zeDriverExtensionMap.end() &&
           Extension->second >= MinVersion;
  }

  // Flags to tell whether various Level Zero platform extensions are available.
  bool ZeDriverGlobalOffsetExtensionFound{false};
  bool ZeDriverModuleProgramExtensionFound{false};
  bool ZeDriverEventPoolCountingEventsExtensionFound{false};
  bool zeDriverImmediateCommandListAppendFound{false};
  bool ZeDriverEuCountExtensionFound{false};
  bool ZeCopyOffloadQueueFlagSupported{false};
  bool ZeCopyOffloadListFlagSupported{false};
  bool ZeBindlessImagesExtensionSupported{false};
  bool ZeExternalMemoryMappingExtensionSupported{false};
  bool ZeLUIDSupported{false};
  bool ZeEventSyncModeSupported{false};

  // Counter-based events (ze_event_counter_based_desc_t /
  // zeEventCounterBasedCreate) are part of the core Level Zero API since spec
  // version 1.15. On older drivers only the deprecated
  // ZEX_counter_based_event extension (zexCounterBasedEventCreate2) is
  // available, so callers must fall back to it when this is false.
  bool ZeCounterBasedEventsCoreApiSupported{false};

  // Cache UR devices for reuse
  std::vector<std::unique_ptr<ur_device_handle_t_>> URDevicesCache;
  ur_shared_mutex URDevicesCacheMutex;
  bool DeviceCachePopulated = false;

  // Check the device cache and load it if necessary.
  ur_result_t populateDeviceCacheIfNeeded();

  // Root-device information was added in Level Zero 1.7. Older drivers and
  // loaders can still enumerate devices without this optional query.
  ur_result_t getRootDevice(ze_device_handle_t Device,
                            ze_device_handle_t *RootDevice) const;

  size_t getNumDevices();

  ur_device_handle_t getDeviceById(DeviceId);

  // Return the PI device from cache that represents given native device.
  // If not found, then nullptr is returned.
  ur_device_handle_t getDeviceFromNativeHandle(ze_device_handle_t);

  /// Checks the version of the level-zero driver.
  bool isDriverVersionNewerOrSimilar(uint32_t VersionMajor,
                                     uint32_t VersionMinor,
                                     uint32_t VersionBuild);

  // Keep track of all contexts in the platform. In v1 L0 this is needed to
  // manage a lifetime of memory allocations in each context when there are
  // kernels with indirect access. In v2 it is used during
  // ext_oneapi_enable_peer_access and ext_oneapi_disable_peer_access calls.
  std::list<ur_context_handle_t> Contexts;
  ur_shared_mutex ContextsMutex;

  // Structure with function pointers for mutable command list extension.
  // Not all drivers may support it, so considering that the platform object is
  // associated with particular Level Zero driver, store this extension here.
  struct ZeMutableCmdListExtension {
    bool Supported = false;
    // If LoaderExtension is true, the L0 loader is aware of the MCL extension.
    // If it is false, the extension has to be loaded directly from the driver
    // using zeDriverGetExtensionFunctionAddress. If it is loaded directly from
    // the driver, any handles passed to it must be translated using
    // zelLoaderTranslateHandle.
    bool LoaderExtension = false;
    ze_result_t (*zexCommandListGetNextCommandIdExp)(
        ze_command_list_handle_t, const ze_mutable_command_id_exp_desc_t *,
        uint64_t *) = nullptr;
    ze_result_t (*zexCommandListUpdateMutableCommandsExp)(
        ze_command_list_handle_t,
        const ze_mutable_commands_exp_desc_t *) = nullptr;
    ze_result_t (*zexCommandListUpdateMutableCommandSignalEventExp)(
        ze_command_list_handle_t, uint64_t, ze_event_handle_t) = nullptr;
    ze_result_t (*zexCommandListUpdateMutableCommandWaitEventsExp)(
        ze_command_list_handle_t, uint64_t, uint32_t,
        ze_event_handle_t *) = nullptr;
    ze_result_t (*zexCommandListUpdateMutableCommandKernelsExp)(
        ze_command_list_handle_t, uint32_t, uint64_t *,
        ze_kernel_handle_t *) = nullptr;
    ze_result_t (*zexCommandListGetNextCommandIdWithKernelsExp)(
        ze_command_list_handle_t, const ze_mutable_command_id_exp_desc_t *,
        uint32_t, ze_kernel_handle_t *, uint64_t *) = nullptr;
  } ZeMutableCmdListExt;

  // Structure with function pointers for External Semaphore Extension.
  struct ZeExternalSemaphoreExtension {
    bool Supported = false;
    // Spec Functions
    ze_pfnDeviceImportExternalSemaphoreExt_t zexImportExternalSemaphoreExp =
        nullptr;
    ze_pfnCommandListAppendWaitExternalSemaphoreExt_t
        zexCommandListAppendWaitExternalSemaphoresExp = nullptr;
    ze_pfnCommandListAppendSignalExternalSemaphoreExt_t
        zexCommandListAppendSignalExternalSemaphoresExp = nullptr;
    ze_pfnDeviceReleaseExternalSemaphoreExt_t
        zexDeviceReleaseExternalSemaphoreExp = nullptr;
  } ZeExternalSemaphoreExt;

  struct ZeCommandListImmediateAppendExtension {
    bool Supported = false;
    ze_result_t (*zeCommandListImmediateAppendCommandListsExp)(
        ze_command_list_handle_t, uint32_t, ze_command_list_handle_t *,
        ze_event_handle_t, uint32_t, ze_event_handle_t *);
  } ZeCommandListImmediateAppendExt;

  struct ZeImageGetDeviceOffsetExtension {
    bool Supported = false;
    ze_result_t (*zeImageGetDeviceOffsetExp)(ze_image_handle_t, uint64_t *);
  } ZeImageGetDeviceOffsetExt;

  struct ZeMemGetPitchFor2dImageExtension {
    bool Supported = false;
    ze_result_t (*zeMemGetPitchFor2dImage)(ze_context_handle_t,
                                           ze_device_handle_t, size_t, size_t,
                                           unsigned int, size_t *);
  } ZeMemGetPitchFor2dImageExt;

  struct ZeCommandListAppendLaunchKernelWithArgumentsExtension {
    bool Supported = false;
    bool DriverSupportsCooperativeKernelLaunchWithArgs = false;
    bool DisableZeLaunchKernelWithArgs = false;
  } ZeCommandListAppendLaunchKernelWithArgumentsExt;

  struct ZeGraphExtension {
    bool Supported = false;
    // Older Level Zero drivers only expose the experimental
    // (ZE_experimental_record_replay_graph) variant of the record & replay
    // graph extension instead of the stable one. The two variants differ both
    // in the entry-point names (Exp vs Ext suffix) and in the parameter order
    // of a few functions. When this flag is set, the *Legacy function pointers
    // below are populated and used instead of the stable ones.
    bool UsesLegacyExperimentalApi = false;
    ze_result_t (*zeGraphCreateExp)(ze_context_handle_t hContext, void *pNext,
                                    ze_graph_handle_t *phGraph);
    ze_result_t (*zeCommandListBeginGraphCaptureExp)(
        ze_command_list_handle_t hCommandList, void *pNext);
    ze_result_t (*zeCommandListBeginCaptureIntoGraphExp)(
        ze_command_list_handle_t hCommandList, ze_graph_handle_t hGraph,
        void *pNext);
    ze_result_t (*zeCommandListEndGraphCaptureExp)(
        ze_command_list_handle_t hCommandList, void *pNext,
        ze_graph_handle_t *phGraph);
    ze_result_t (*zeCommandListInstantiateGraphExp)(
        ze_graph_handle_t hGraph, void *pNext,
        ze_executable_graph_handle_t *phExecutableGraph);
    ze_result_t (*zeCommandListAppendGraphExp)(
        ze_command_list_handle_t hCommandList,
        ze_executable_graph_handle_t hGraph, void *pNext,
        ze_event_handle_t hSignalEvent, uint32_t numWaitEvents,
        ze_event_handle_t *phWaitEvents);
    ze_result_t (*zeGraphDestroyExp)(ze_graph_handle_t hGraph);
    ze_result_t (*zeExecutableGraphDestroyExp)(
        ze_executable_graph_handle_t hGraph);
    ze_result_t (*zeCommandListIsGraphCaptureEnabledExp)(
        ze_command_list_handle_t hCommandList);
    ze_result_t (*zeCommandListGetGraphExp)(
        ze_command_list_handle_t hCommandList, ze_graph_handle_t *phGraph);
    ze_result_t (*zeGraphIsEmptyExp)(ze_graph_handle_t hGraph);
    ze_result_t (*zeGraphGetIdExt)(ze_graph_handle_t hGraph,
                                   uint64_t *pGraphId);
    ze_result_t (*zeGraphDumpContentsExp)(ze_graph_handle_t hGraph,
                                          const char *filePath, void *pNext);
    ze_result_t (*zeGraphSetDestructionCallbackExp)(
        ze_graph_handle_t hGraph, zex_mem_graph_free_callback_fn_t pfnCallback,
        void *pUserData, void *pNext);

    // Legacy experimental-API entry points for the functions whose parameter
    // order differs from the stable API (the output handle and pNext are
    // swapped). These are only populated when UsesLegacyExperimentalApi is set.
    ze_result_t (*zeGraphCreateExpLegacy)(ze_context_handle_t hContext,
                                          ze_graph_handle_t *phGraph,
                                          void *pNext) = nullptr;
    ze_result_t (*zeCommandListEndGraphCaptureExpLegacy)(
        ze_command_list_handle_t hCommandList, ze_graph_handle_t *phGraph,
        void *pNext) = nullptr;
    ze_result_t (*zeCommandListInstantiateGraphExpLegacy)(
        ze_graph_handle_t hGraph,
        ze_executable_graph_handle_t *phExecutableGraph, void *pNext) = nullptr;

    // Dispatch helpers presenting the stable parameter order to all callers,
    // routing to either the stable or the legacy experimental entry point.
    ze_result_t graphCreate(ze_context_handle_t hContext, void *pNext,
                            ze_graph_handle_t *phGraph) const {
      return UsesLegacyExperimentalApi
                 ? zeGraphCreateExpLegacy(hContext, phGraph, pNext)
                 : zeGraphCreateExp(hContext, pNext, phGraph);
    }
    ze_result_t endGraphCapture(ze_command_list_handle_t hCommandList,
                                void *pNext, ze_graph_handle_t *phGraph) const {
      return UsesLegacyExperimentalApi
                 ? zeCommandListEndGraphCaptureExpLegacy(hCommandList, phGraph,
                                                         pNext)
                 : zeCommandListEndGraphCaptureExp(hCommandList, pNext,
                                                   phGraph);
    }
    ze_result_t
    instantiateGraph(ze_graph_handle_t hGraph, void *pNext,
                     ze_executable_graph_handle_t *phExecutableGraph) const {
      return UsesLegacyExperimentalApi ? zeCommandListInstantiateGraphExpLegacy(
                                             hGraph, phExecutableGraph, pNext)
                                       : zeCommandListInstantiateGraphExp(
                                             hGraph, pNext, phExecutableGraph);
    }

    bool hasEndGraphCapture() const {
      return UsesLegacyExperimentalApi
                 ? zeCommandListEndGraphCaptureExpLegacy != nullptr
                 : zeCommandListEndGraphCaptureExp != nullptr;
    }

    // Legacy experimental query results use different bit patterns than the
    // stable enumerators of the same name; translate to the stable ones.
    // Applied unconditionally: a known NEO bug makes the stable *Ext query
    // entry points return the legacy bit patterns too (tracked with NEO team).
    ze_result_t normalizeGraphQueryResult(ze_result_t ZeResult) const {
      switch (static_cast<uint32_t>(ZeResult)) {
      case 0x7fff0000:
        return ZE_RESULT_QUERY_TRUE;
      case 0x7fff0001:
        return ZE_RESULT_QUERY_FALSE;
      case 0x7fff0002:
        return ZE_RESULT_ERROR_INVALID_GRAPH;
      default:
        return ZeResult;
      }
    }

    // Whether the driver accepts ze_event_ext_flags_desc_t, which is used to
    // record graph-external events. Set once by
    // ur_platform_handle_t_::isGraphExternalEventsSupported().
    bool ExternalEventsSupported = false;
    std::once_flag ExternalEventsProbed;
  } ZeGraphExt;

  // Returns whether graph-external events can be recorded, probing the driver
  // with Device on the first call.
  bool isGraphExternalEventsSupported(ur_device_handle_t Device);

  struct ZeHostTaskExtension {
    bool Supported = false;
    ze_result_t (*zeCommandListAppendHostFunction)(
        ze_command_list_handle_t hCommandList,
        ze_host_function_callback_t pHostFunction, void *pUserData,
        const void *pNext, ze_event_handle_t hSignalEvent,
        uint32_t numWaitEvents, _ze_event_handle_t **phWaitEvents);
  } ZeHostTaskExt;

  // Flag to indicate whether zeDeviceSynchronize is supported.
  // Some platforms may not support this API due to frozen driver, eg. gen12 on
  // Windows. For details, see https://github.com/intel/llvm/issues/20927.
  bool ZeDeviceSynchronizeSupported{false};

  struct ZeDeviceVectorWidthExtension {
    bool Supported = false;
    ze_result_t (*zeDeviceGetVectorWidthPropertiesExt)(
        ze_device_handle_t, uint32_t *,
        ze_device_vector_width_properties_ext_t *) = nullptr;
  } ZeDeviceVectorWidthExt;

  // Intel driver extension for queue priority levels, see ze_intel_ext.hpp.
  struct ZeQueuePriorityExtension {
    bool Supported = false;
    ze_result_t (*zeDeviceGetPriorityLevels)(ze_device_handle_t, int32_t *,
                                             int32_t *) = nullptr;
  } ZeQueuePriorityExt;

  // Intel driver extension for exporting existing device allocations, see
  // ze_intel_ext.hpp. The function is obtained directly from the driver, so
  // the context handle passed to it must be translated with
  // zelLoaderTranslateHandle.
  struct ZeMemGetHandleForAddressRangeExtension {
    bool Supported = false;
    ur_ze_pfnIntelMemGetHandleForAddressRange_t
        zeIntelMemGetHandleForAddressRange = nullptr;
  } ZeMemGetHandleForAddressRangeExt;

private:
  // Versions of the extensions reported by the driver, keyed by name.
  std::map<std::string, uint32_t, std::less<>> zeDriverExtensionMap;
};

} // namespace ur::level_zero
