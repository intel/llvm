//===--------- device.hpp - Level Zero Adapter ---------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include <algorithm>
#include <cassert>
#include <list>
#include <map>
#include <optional>
#include <stdarg.h>
#include <string>
#include <unified-runtime/ur_api.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "api.hpp"
#include "common/ur_ref_count.hpp"
#include "helpers/shared_helpers.hpp"
#include "interfaces.hpp"
#include "sysman_memory.hpp"
#include "ur_util.hpp"
#include <unified-runtime/ur_ddi.h>
#include <ur/ur.hpp>
#include <ze_api.h>
#include <zes_api.h>

// Minimum Intel Level Zero driver build number starting from which USM
// pooling in the adapter is disabled on Xe2 or newer devices.
//
// The detection logic (Xe2 or newer = Intel GPU with IP version >= 0x05004000,
// i.e. 20.1.0, plus this driver build via intel_driver_build()) can be
// queried through the UR_DEVICE_INFO_USM_POOLING_DISABLED_EXP device info
// query, which is implemented using
// ur_device_handle_t_::isUsmPoolingDisabled(). It is also duplicated in
// sycl/test-e2e/lit.cfg.py (level_zero_usm_pooling_disabled feature), which
// cannot call into UR and must parse sycl-ls output instead; keep that copy in
// sync with ur_device_handle_t_::isUsmPoolingDisabled().
#define UR_L0_USM_POOLING_DISABLED_MIN_DRIVER_BUILD 41439u

namespace usm {
struct pool_descriptor;
} // namespace usm

namespace ur::level_zero {

typedef size_t DeviceId;

struct ur_device_handle_t_;
typedef struct ur_device_handle_t_ *ur_device_handle_t;

// Controls whether USM device memory residency on peer devices is restricted
// to peers with explicitly enabled P2P access (see
// urUsmP2P(Enable|Disable)PeerAccessExp). This is disabled by default, which
// means P2P access is treated as enabled for all connectable peers and USM
// allocations are made resident on all of them. Set
// SYCL_UR_L0_RESTRICT_USM_RESIDENCY_TO_P2P=1 to opt into the restrictive
// behavior, requiring P2P access to be explicitly enabled for a peer before
// USM allocations become resident on it.
inline bool restrictUsmResidencyToP2P() {
  static const bool RestrictUsmResidencyToP2P =
      getenv_tobool("SYCL_UR_L0_RESTRICT_USM_RESIDENCY_TO_P2P", false);
  return RestrictUsmResidencyToP2P;
}

enum EventsScope {
  // All events are created host-visible.
  AllHostVisible,
  // All events are created with device-scope and only when
  // host waits them or queries their status that a proxy
  // host-visible event is created and set to signal after
  // original event signals.
  OnDemandHostVisibleProxy,
  // All events are created with device-scope and only
  // when a batch of commands is submitted for execution a
  // last command in that batch is added to signal host-visible
  // completion of each command in this batch (the default mode).
  LastCommandInBatchHostVisible
};

struct ze_global_memsize {
  uint64_t value;
};

// Queue priority range, see makeQueuePriorityRange.
struct ze_queue_priority_range {
  int32_t Highest;
  // Maps to ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW instead of a priority level.
  int32_t Lowest;
  // Whether the levels above Lowest are the levels of
  // zeDeviceGetPriorityLevels. Otherwise the range is {1, -1}, and -1 maps to
  // ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH instead of a priority level.
  bool HasLevels;
};

// Makes the queue priority range from the {lowest, highest} levels reported by
// zeDeviceGetPriorityLevels, if any. The driver levels only cover the context
// group, while the low priority class uses a separate context below all of
// them, so it's exposed as an extra lowest level. Without at least two levels
// around the default priority 0, the range is made of the low, normal and high
// priority classes instead.
inline ze_queue_priority_range makeQueuePriorityRange(
    std::optional<std::pair<int32_t, int32_t>> DriverLevels) {
  if (!DriverLevels)
    return {-1, 1, false};
  const auto [Lowest, Highest] = *DriverLevels;
  if (Highest >= Lowest || Highest > 0 || Lowest < 0)
    return {-1, 1, false};
  return {Highest, Lowest + 1, true};
}

// The Level Zero priority class and level of a queue.
struct ze_queue_priority {
  ze_command_queue_priority_t Class;
  std::optional<int32_t> Level;
};

// Returns the Level Zero priority of a queue created with the given flags or,
// if set, the given numeric priority.
inline ze_queue_priority
getZeQueuePriority(const ze_queue_priority_range &Range, ur_queue_flags_t Flags,
                   std::optional<int32_t> Priority) {
  if (!Priority) {
    if (Flags & UR_QUEUE_FLAG_PRIORITY_LOW)
      return {ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW, std::nullopt};
    if (!(Flags & UR_QUEUE_FLAG_PRIORITY_HIGH))
      return {ZE_COMMAND_QUEUE_PRIORITY_NORMAL, std::nullopt};
    // The high priority class alone gets the driver's default priority of high
    // priority queues, which may be below the highest priority level.
    if (Range.HasLevels)
      return {ZE_COMMAND_QUEUE_PRIORITY_NORMAL, Range.Highest};
    return {ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH, std::nullopt};
  }
  // Clamp here rather than relying on the driver, so that values mapping to
  // the same priority also share cached command lists.
  const int32_t Level = std::clamp(*Priority, Range.Highest, Range.Lowest);
  // The driver derives the priority class from a priority level, so the
  // lowest level can only be expressed by the low class without a level.
  if (Level == Range.Lowest)
    return {ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW, std::nullopt};
  if (Range.HasLevels)
    return {ZE_COMMAND_QUEUE_PRIORITY_NORMAL, Level};
  return {Level < 0 ? ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH
                    : ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
          std::nullopt};
}

enum ur_ze_external_memory_desc_type {
  UR_ZE_EXTERNAL_OPAQUE_FD,
  UR_ZE_EXTERNAL_WIN32,
};

struct ur_ze_external_memory_data {
  void *importExtensionDesc;
  enum ur_ze_external_memory_desc_type type;
  size_t size;
  // Owns the Win32 NT name referenced by importExtensionDesc. L0 reads it at
  // map time (zeImageCreate/zeMemAllocDevice), after the import call returns.
  std::wstring win32NameStorage;
};

struct ur_device_handle_t_ : ur::level_zero::ur_object_t {
  ur_device_handle_t_(ze_device_handle_t Device, ur_platform_handle_t Plt,
                      ur_device_handle_t ParentDevice = nullptr)
      : ZeDevice{Device}, Platform{Plt}, RootDevice{ParentDevice},
        ZeDeviceProperties{}, ZeDeviceComputeProperties{}, Id(std::nullopt) {
    ddi_table = ddiTableOf(Plt);
  }

  // The helper structure that keeps info about a command queue groups of the
  // device. It is not changed after it is initialized.
  struct queue_group_info_t {
    enum type {
      MainCopy,
      LinkCopy,
      Compute,
      Size // must be last
    };

    // Keep the ordinal of the commands group as returned by
    // zeDeviceGetCommandQueueGroupProperties. A value of "-1" means that
    // there is no such queue group available in the Level Zero runtime.
    int32_t ZeOrdinal{-1};

    // Keep the index of the specific queue in this queue group where
    // all the command enqueues of the corresponding type should go to.
    // The value of "-1" means that no hard binding is defined and
    // implementation can choose specific queue index on its own.
    int32_t ZeIndex{-1};

    // Keeps the queue group properties.
    ZeStruct<ze_command_queue_group_properties_t> ZeProperties;
  };

  std::vector<queue_group_info_t> QueueGroup =
      std::vector<queue_group_info_t>(queue_group_info_t::Size);

  // This returns "true" if a main copy engine is available for use.
  bool hasMainCopyEngine() const {
    return QueueGroup[queue_group_info_t::MainCopy].ZeOrdinal >= 0;
  }

  // This returns "true" if a link copy engine is available for use.
  bool hasLinkCopyEngine() const {
    return QueueGroup[queue_group_info_t::LinkCopy].ZeOrdinal >= 0;
  }

  // This returns "true" if a main or link copy engine is available for use.
  bool hasCopyEngine() const {
    return hasMainCopyEngine() || hasLinkCopyEngine();
  }

  // Initialize the entire UR device.
  // Optional param `SubSubDeviceOrdinal` `SubSubDeviceIndex` are the compute
  // command queue ordinal and index respectively, used to initialize
  // sub-sub-devices.
  ur_result_t initialize(int SubSubDeviceOrdinal = -1,
                         int SubSubDeviceIndex = -1);

  // Level Zero device handle.
  // This field is only set at _ur_device_handle_t creation time, and cannot
  // change. Therefore it can be accessed without holding a lock on this
  // _ur_device_handle_t.
  const ze_device_handle_t ZeDevice;

  SysmanMemoryScopeCache SysmanMemoryScope;

  // Keep the subdevices that are partitioned from this ur_device_handle_t for
  // reuse The order of sub-devices in this vector is repeated from the
  // ze_device_handle_t array that are returned from zeDeviceGetSubDevices()
  // call, which will always return sub-devices in the fixed same order.
  std::vector<ur_device_handle_t> SubDevices;

  // If this device is a subdevice, this variable contains the properties that
  // were used during its creation.
  std::optional<ur_device_partition_property_t> SubDeviceCreationProperty;

  // PI platform to which this device belongs.
  // This field is only set at _ur_device_handle_t creation time, and cannot
  // change. Therefore it can be accessed without holding a lock on this
  // _ur_device_handle_t.
  ur_platform_handle_t Platform;

  // Root-device of a sub-device, null if this is not a sub-device.
  // This field is only set at _ur_device_handle_t creation time, and cannot
  // change. Therefore it can be accessed without holding a lock on this
  // _ur_device_handle_t.
  const ur_device_handle_t RootDevice;

  enum ImmCmdlistMode {
    // Immediate commandlists are not used.
    NotUsed = 0,
    // One set of compute and copy immediate commandlists per queue.
    PerQueue,
    // One set of compute and copy immediate commandlists per host thread that
    // accesses the queue.
    PerThreadPerQueue
  };
  // Read env settings to select immediate commandlist mode.
  ImmCmdlistMode useImmediateCommandLists();

  // Whether Adapter uses driver's implementation of counter-based events or not
  bool useDriverCounterBasedEvents();

  // Returns whether immediate command lists are used on this device.
  ImmCmdlistMode ImmCommandListUsed{};

  // Returns whether large allocations are being used
  // or not to have a consistent behavior throughout
  // the adapter between the creation of large allocations
  // and the compilation of kernels into stateful and
  // stateless modes.
  // With stateful mode, kernels are compiled with
  // pointer-arithmetic optimizations for optimized
  // access of allocations smaller than 4GB.
  // In stateless mode, such optimizations are not
  // applied.
  // Even if a GPU supports both modes, L0 driver may
  // provide support for only one, like for Intel(R)
  // Data Center GPU Max, for which L0 driver only
  // supports stateless.
  bool useRelaxedAllocationLimits();

  bool isSubDevice() { return RootDevice != nullptr; }

  bool isPVC() {
    return (ZeDeviceProperties->deviceId & 0xff0) == 0xbd0 ||
           (ZeDeviceProperties->deviceId & 0xff0) == 0xb60;
  }

  // Checks if this GPU is an Intel Flex GPU or Intel Arc Alchemist
  bool isDG2() { return (ZeDeviceProperties->deviceId & 0xff00) == 0x5600; }

  bool isIntelMTL() {
    return (ZeDeviceProperties->vendorId == 0x8086 &&
            ZeDeviceIpVersionExt->ipVersion >= 0x03118000 &&
            ZeDeviceIpVersionExt->ipVersion <= 0x0311c004);
  }

  bool isIntelARL() {
    return (ZeDeviceProperties->vendorId == 0x8086 &&
            ZeDeviceIpVersionExt->ipVersion >= 0x03128000 &&
            ZeDeviceIpVersionExt->ipVersion <= 0x03128004);
  }

  bool isIntelDG2OrNewer() {
    return (ZeDeviceProperties->vendorId == 0x8086 &&
            ZeDeviceIpVersionExt->ipVersion >= 0x030dc000);
  }

  bool isNewerThanIntelDG2() {
    return (ZeDeviceProperties->vendorId == 0x8086 &&
            ZeDeviceIpVersionExt->ipVersion >= 0x030f0000);
  }

  bool isBMGOrNewer() {
    return (ZeDeviceProperties->vendorId == 0x8086 &&
            ZeDeviceIpVersionExt->ipVersion >= 0x05004000);
  }

  // USM pooling in the adapter is disabled on Xe2 or newer devices with
  // Intel L0 driver build UR_L0_USM_POOLING_DISABLED_MIN_DRIVER_BUILD or
  // newer.
  bool isUsmPoolingDisabled();

  bool isIntegrated() {
    return (ZeDeviceProperties->flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
  }

  // Does this device represent a single compute slice?
  bool isCCS() const {
    return QueueGroup[ur_device_handle_t_::queue_group_info_t::Compute]
               .ZeIndex >= 0;
  }

  uint64_t getTimestampMask() {
    auto ValidBits = ZeDeviceProperties->kernelTimestampValidBits;
    assert(ValidBits <= 64);
    return ValidBits == 64 ? ~0ULL : (1ULL << ValidBits) - 1ULL;
  }

  // Get timer resolution in nanoseconds.
  // With ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2, timerResolution is in
  // cycles/sec, so we convert to nanoseconds.
  double getTimerResolution() {
    return 1000000000.0 / ZeDeviceProperties->timerResolution;
  }

  struct ZeDevicePitchedAllocInfo {
    ZeStruct<ze_device_pitched_alloc_exp_properties_t> AllocProps;
    ZeStruct<ze_pitched_alloc_2dimage_linear_pitch_exp_info_t> PitchInfo;
  };

  struct ZeDeviceSrgbInfo {
    bool BindlessSupported = false;
  };

  // Cache of the immutable device properties.
  ZeCache<ZeStruct<ze_device_properties_t>> ZeDeviceProperties;
  ZeCache<ZeStruct<ze_device_compute_properties_t>> ZeDeviceComputeProperties;
  ZeCache<ZeStruct<ze_device_image_properties_t>> ZeDeviceImageProperties;
  ZeCache<ZeDevicePitchedAllocInfo> ZeDevicePitchedAllocProperties;
  ZeCache<ZeDeviceSrgbInfo> ZeDeviceSrgbProperties;
  ZeCache<ZeStruct<ze_device_module_properties_t>> ZeDeviceModuleProperties;
  ZeCache<ZeStruct<ze_float_atomic_ext_properties_t>>
      ZeDeviceFloatAtomicExtProperties;
  ZeCache<ZexStruct<ur_ze_device_igca_target_ext_properties_t>>
      ZeDeviceIgcaTargetProperties;
  ZeCache<std::pair<std::vector<ZeStruct<ze_device_memory_properties_t>>,
                    std::vector<ZeStruct<ze_device_memory_ext_properties_t>>>>
      ZeDeviceMemoryProperties;
  ZeCache<ZeStruct<ze_device_memory_access_properties_t>>
      ZeDeviceMemoryAccessProperties;
  ZeCache<ZeStruct<ze_device_external_memory_properties_t>>
      ZeDeviceExternalMemoryProperties;
  ZeCache<ZexStruct<ur_ze_intel_device_mem_range_handle_exp_properties_t>>
      ZeDeviceMemRangeHandleProperties;
  ZeCache<ZeStruct<ze_device_cache_properties_t>> ZeDeviceCacheProperties;
  ZeCache<ZeStruct<ze_device_cache_line_size_ext_t>>
      ZeDeviceCacheLinePropertiesExt;
  ZeCache<ZeStruct<ze_device_ip_version_ext_t>> ZeDeviceIpVersionExt;
  ZeCache<struct ze_global_memsize> ZeGlobalMemSize;
  ZeCache<struct ze_queue_priority_range> ZeQueuePriorityRange;
  ZeCache<ZeStruct<ze_mutable_command_list_exp_properties_t>>
      ZeDeviceMutableCmdListsProperties;
  ZeCache<ZexStruct<ur_ze_intel_device_block_array_exp_properties_t>>
      ZeDeviceBlockArrayProperties;
  ZeCache<ZeStruct<ze_device_vector_width_properties_ext_t>>
      ZeDeviceVectorWidthPropertiesExt;
  ZeCache<ZexStruct<ur_ze_intel_xe_device_exp_properties_t>>
      ZeXEDeviceProperties;

  // Map device bindless image offset to corresponding host image handle.
  std::unordered_map<ur_exp_image_native_handle_t, ze_image_handle_t>
      ZeOffsetToImageHandleMap;

  // Devices which user enabled p2p access by
  // urUsmP2P(Enable|Disable)PeerAccessExp. Devices are indexed by device id.
  enum class PeerStatus : char { ENABLED, DISABLED, NO_CONNECTION };
  std::vector<PeerStatus>
      peers; // info if our device can access given peer device allocations

  // unique ephemeral identifier of the device in the adapter
  std::optional<DeviceId> Id;

  ur::RefCount RefCount;
};

std::ostream &operator<<(std::ostream &os,
                         ur_device_handle_t_ const &device_handle);
std::ostream &operator<<(std::ostream &os,
                         ur_device_handle_t_::PeerStatus peer_status);

// Collects a flat vector of unique devices for USM memory pool creation.
// Traverses the input devices and their sub-devices, ensuring each Level Zero
// device handle appears only once in the result.
inline std::vector<ur_device_handle_t> CollectDevicesForUsmPoolCreation(
    const std::vector<ur_device_handle_t> &Devices) {

  std::vector<ur_device_handle_t> DevicesAndSubDevices;
  std::unordered_set<ze_device_handle_t> Seen;

  std::function<void(const std::vector<ur_device_handle_t> &)>
      CollectDevicesAndSubDevicesRec =
          [&](const std::vector<ur_device_handle_t> &Devices) {
            for (auto &Device : Devices) {
              // Only add device if ZeDevice has not been seen before.
              if (Seen.insert(Device->ZeDevice).second) {
                DevicesAndSubDevices.push_back(Device);
                CollectDevicesAndSubDevicesRec(Device->SubDevices);
              }
            }
          };
  CollectDevicesAndSubDevicesRec(Devices);

  return DevicesAndSubDevices;
}

// Returns true if USM pooling is disabled for memory of the given Device in
// Context. A null Device denotes host memory, which is not associated with any
// device, so its pooling is disabled only if it is disabled for all devices in
// the context.
bool isUsmPoolingDisabled(const ur_context_common_t *Context,
                          ur_device_handle_t Device);

// Same as above for the pool described by Desc.
bool isUsmPoolingDisabled(const usm::pool_descriptor &Desc);

} // namespace ur::level_zero
