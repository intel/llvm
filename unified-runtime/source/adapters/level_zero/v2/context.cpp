//===--------- context.cpp - Level Zero Adapter --------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/device.hpp"
#include "../common/platform.hpp"

#include "context.hpp"
#include "event_provider_counter.hpp"
#include "event_provider_normal.hpp"

#include <unordered_set>

namespace ur::level_zero::v2 {

template <typename T> static void sortAndUnique(std::vector<T> &values) {
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
}

// Removes duplicates but keeps the caller's order, e.g. first device is used as
// the owning device of images and some buffers
static std::vector<ur_device_handle_t>
uniqueDevices(uint32_t numDevices, const ur_device_handle_t *phDevices) {
  std::vector<ur_device_handle_t> devices;
  devices.reserve(numDevices);
  std::unordered_set<ur_device_handle_t> seen;
  for (uint32_t i = 0; i < numDevices; ++i) {
    if (seen.insert(phDevices[i]).second)
      devices.push_back(phDevices[i]);
  }
  return devices;
}

static bool isCompletePlatformDeviceList(uint32_t deviceCount,
                                         const ur_device_handle_t *phDevices) {
  ur_platform_handle_t hPlatform = phDevices[0]->Platform;

  std::vector<ur_device_handle_t> requestedDevices;
  requestedDevices.reserve(deviceCount);
  for (uint32_t i = 0; i < deviceCount; ++i) {
    requestedDevices.push_back(phDevices[i]);
  }

  sortAndUnique(requestedDevices);

  uint32_t platformDeviceCount = 0;
  ur_result_t result =
      ur::level_zero::urDeviceGet(common_cast(hPlatform), UR_DEVICE_TYPE_ALL, 0,
                                  nullptr, &platformDeviceCount);
  if (result != UR_RESULT_SUCCESS || platformDeviceCount == 0) {
    return false;
  }

  std::vector<ur_device_handle_t> platformDevices(platformDeviceCount);
  result = ur::level_zero::urDeviceGet(
      common_cast(hPlatform), UR_DEVICE_TYPE_ALL, platformDeviceCount,
      common_cast(platformDevices.data()), nullptr);
  if (result != UR_RESULT_SUCCESS) {
    return false;
  }

  if (platformDevices.empty()) {
    return false;
  }

  sortAndUnique(platformDevices);

  return requestedDevices == platformDevices;
}

ur_context_handle_t_::ur_context_handle_t_(ze_context_handle_t hContext,
                                           uint32_t numDevices,
                                           const ur_device_handle_t *phDevices,
                                           bool ownZeContext)
    : ur_context_common_t(hContext, uniqueDevices(numDevices, phDevices),
                          phDevices[0]->Platform),
      hContext(hContext, ownZeContext),
      commandListCache(
          hContext, {phDevices[0]->Platform->ZeMutableCmdListExt.Supported,
                     phDevices[0]->Platform->ZeCopyOffloadQueueFlagSupported,
                     phDevices[0]->Platform->ZeCopyOffloadListFlagSupported}),
      eventPoolCacheImmediate(
          this, phDevices[0]->Platform->getNumDevices(),
          [context = this, platform = phDevices[0]->Platform](
              DeviceId deviceId,
              v2::event_flags_t flags) -> std::unique_ptr<v2::event_provider> {
            auto device = platform->getDeviceById(deviceId);

            // TODO: just use per-context id?
            return v2::createProvider(platform, context, v2::QUEUE_IMMEDIATE,
                                      device, flags);
          }),
      eventPoolCacheRegular(
          this, phDevices[0]->Platform->getNumDevices(),
          [context = this, platform = phDevices[0]->Platform](
              DeviceId deviceId,
              event_flags_t flags) -> std::unique_ptr<v2::event_provider> {
            auto device = platform->getDeviceById(deviceId);

            // TODO: just use per-context id?
            return v2::createProvider(platform, context, v2::QUEUE_REGULAR,
                                      device, flags);
          }),
      reusableEventPoolCache(
          this, phDevices[0]->Platform->getNumDevices(),
          [context = this, platform = phDevices[0]->Platform](
              DeviceId deviceId, v2::event_flags_t flags) {
            auto device = platform->getDeviceById(deviceId);
            return std::make_unique<v2::provider_counter>(
                platform, context, v2::QUEUE_IMMEDIATE, device, flags);
          }),
      nativeEventsPool(this, std::make_unique<v2::provider_normal>(
                                 this, v2::QUEUE_IMMEDIATE,
                                 v2::EVENT_FLAGS_PROFILING_ENABLED)),
      defaultUSMPool(this, nullptr), asyncPool(this, nullptr) {
  bool relaxedLimits = false;
  for (auto *device : getDevices()) {
    relaxedLimits |= device->useRelaxedAllocationLimits();
    maxHostAllocSize = std::max<uint64_t>(
        maxHostAllocSize, device->ZeDeviceProperties->maxMemAllocSize);
  }
  if (relaxedLimits)
    maxHostAllocSize = 0;

  UR_LOG(INFO, "UR context created with {} devices", numDevices);
}

ur_result_t ur_context_handle_t_::retain() {
  RefCount.retain();
  return UR_RESULT_SUCCESS;
}

ur_usm_pool_handle_t ur_context_handle_t_::getDefaultUSMPool() {
  return &defaultUSMPool;
}

ur_usm_pool_handle_t ur_context_handle_t_::getAsyncPool() { return &asyncPool; }

void ur_context_handle_t_::addUsmPool(ur_usm_pool_handle_t hPool) {
  UR_LOG(INFO, "Adding USM pool {} to context:{}", hPool, this);
  std::scoped_lock<ur_shared_mutex> lock(Mutex);
  usmPoolHandles.push_back(hPool);
}

void ur_context_handle_t_::removeUsmPool(ur_usm_pool_handle_t hPool) {
  UR_LOG(INFO, "Removing USM pool {} from context:{}", hPool, this)
  std::scoped_lock<ur_shared_mutex> lock(Mutex);
  usmPoolHandles.remove(hPool);
}

void ur_context_handle_t_::changeResidentDevice(ur_device_handle_t hDevice,
                                                ur_device_handle_t peerDevice,
                                                bool isAdding) {
  if (!isValidDevice(hDevice)) {
    UR_LOG(INFO,
           "skipped changing peer device in context:{} because "
           "commandDevice ptr:{} is invalid in this context",
           (void *)this, (void *)hDevice);
    return;
  }

  if (!isValidDevice(peerDevice)) {
    UR_LOG(INFO,
           "skipped changing peer device in context:{} because "
           "peerDevice ptr:{} is invalid in this context",
           (void *)this, (void *)peerDevice);
    return;
  }

  std::shared_lock<ur_shared_mutex> lock(Mutex);
  UR_LOG(INFO, "{} peerDevice:{} in the default pools and {} usmPools",
         isAdding ? "adding" : "removing", peerDevice->Id.value(),
         usmPoolHandles.size())
  defaultUSMPool.changeResidentDevice(hDevice, peerDevice, isAdding);
  asyncPool.changeResidentDevice(hDevice, peerDevice, isAdding);
  for (const auto &hPool : usmPoolHandles) {
    hPool->changeResidentDevice(hDevice, peerDevice, isAdding);
  }
}

std::vector<ur_device_handle_t>
ur_context_handle_t_::getDevicesWhoseAllocationsCanBeAccessedFrom(
    ur_device_handle_t hDevice) {
  UR_FASSERT(hDevice != nullptr && hDevice->Id.has_value(),
             "invalid device handle");

  std::vector<ur_device_handle_t_::PeerStatus> peers;
  {
    std::shared_lock<ur_shared_mutex> lock(hDevice->Mutex);
    peers = hDevice->peers;
  }

  std::vector<ur_device_handle_t> retVal;
  std::copy_if(
      std::begin(hDevices), std::end(hDevices), std::back_inserter(retVal),
      [&](ur_device_handle_t peerCandidateDevice) {
        const auto candidateId = peerCandidateDevice->Id.value();
        UR_FASSERT(candidateId < peers.size(),
                   "there is no device:"
                       << candidateId << " in peers table, number of devices:"
                       << peers.size());
        return peers[candidateId] !=
               ur_device_handle_t_::PeerStatus::NO_CONNECTION;
      });

  return retVal;
}

std::vector<ur_device_handle_t>
ur_context_handle_t_::getDevicesWhichCanAccessAllocationsPresentOn(
    ur_device_handle_t hDevice) {
  UR_FASSERT(hDevice != nullptr && hDevice->Id.has_value(),
             "invalid device handle");

  const auto hDeviceId = hDevice->Id.value();
  std::vector<ur_device_handle_t> retVal;
  std::copy_if(
      std::begin(hDevices), std::end(hDevices), std::back_inserter(retVal),
      [&](ur_device_handle_t peerCandidateDevice) {
        const auto candidateId = peerCandidateDevice->Id.value();
        std::shared_lock<ur_shared_mutex> lock(peerCandidateDevice->Mutex);
        UR_FASSERT(
            hDeviceId < peerCandidateDevice->peers.size(),
            "there is no device:"
                << hDeviceId << " in peers table of device:" << candidateId
                << ", number of devices:" << peerCandidateDevice->peers.size());
        return peerCandidateDevice->peers[hDeviceId] ==
               ur_device_handle_t_::PeerStatus::ENABLED;
      });

  return retVal;
}

ur_result_t urContextCreate(uint32_t deviceCount,
                            const ::ur_device_handle_t *phDevicesOpque,
                            const ur_context_properties_t * /*pProperties*/,
                            ::ur_context_handle_t *phContextOpque) try {
  auto phContext = v2_cast(phContextOpque);
  auto phDevices = common_cast(phDevicesOpque);
  *phContext = nullptr;
  for (uint32_t i = 0; i < deviceCount; ++i) {
    UR_ASSERT(phDevices[i], UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  }

  ur_platform_handle_t hPlatform = phDevices[0]->Platform;
  ZeStruct<ze_context_desc_t> contextDesc{};

  if (isCompletePlatformDeviceList(deviceCount, phDevices)) {
    if (auto zeContext = zeDriverGetDefaultContext(hPlatform->ZeDriver)) {
      *phContext = new v2::ur_context_handle_t_(zeContext, deviceCount,
                                                phDevices, false);
      {
        std::scoped_lock<ur_shared_mutex> Lock(hPlatform->ContextsMutex);
        hPlatform->Contexts.push_back(v2_cast(*phContext));
      }
      return UR_RESULT_SUCCESS;
    }
  }

  ze_context_handle_t rawZeContext{};
  ZE2UR_CALL(zeContextCreate,
             (hPlatform->ZeDriver, &contextDesc, &rawZeContext));
  UR_LOG(INFO, "ZE context created with {} devices", deviceCount);

  // Wrap immediately so any exception thrown by the ur_context_handle_t_
  // constructor (after hContext member is initialised) does not double-free
  // the Level Zero context handle.
  *phContext =
      new v2::ur_context_handle_t_(rawZeContext, deviceCount, phDevices, true);
  {
    std::scoped_lock<ur_shared_mutex> Lock(hPlatform->ContextsMutex);
    hPlatform->Contexts.push_back(v2_cast(*phContext));
  }
  return UR_RESULT_SUCCESS;
} catch (...) {
  if (phContextOpque) {
    delete v2_cast(*phContextOpque);
    *phContextOpque = nullptr;
  }
  return exceptionToResult(std::current_exception());
}

ur_result_t
urContextGetNativeHandle(::ur_context_handle_t hContextOpque,
                         ::ur_native_handle_t *phNativeContext) try {
  *phNativeContext = reinterpret_cast<ur_native_handle_t>(
      v2_cast(hContextOpque)->getZeHandle());
  return UR_RESULT_SUCCESS;
} catch (...) {
  return exceptionToResult(std::current_exception());
}

ur_result_t urContextCreateWithNativeHandle(
    ::ur_native_handle_t hNativeContext, ::ur_adapter_handle_t,
    uint32_t numDevices, const ::ur_device_handle_t *phDevicesOpque,
    const ur_context_native_properties_t *pProperties,
    ::ur_context_handle_t *phContextOpque) try {
  auto phContext = v2_cast(phContextOpque);
  auto phDevices = common_cast(phDevicesOpque);
  *phContext = nullptr;

  auto zeContext = reinterpret_cast<ze_context_handle_t>(hNativeContext);

  auto ownZeHandle = pProperties ? pProperties->isNativeHandleOwned : false;

  *phContext = new v2::ur_context_handle_t_(zeContext, numDevices, phDevices,
                                            ownZeHandle);
  {
    auto hPlatform = phDevices[0]->Platform;
    std::scoped_lock<ur_shared_mutex> Lock(hPlatform->ContextsMutex);
    hPlatform->Contexts.push_back(v2_cast(*phContext));
  }
  return UR_RESULT_SUCCESS;
} catch (...) {
  return exceptionToResult(std::current_exception());
}

ur_result_t urContextRetain(::ur_context_handle_t hContextOpque) try {
  return v2_cast(hContextOpque)->retain();
} catch (...) {
  return exceptionToResult(std::current_exception());
}

ur_result_t urContextRelease(::ur_context_handle_t hContextOpque) try {
  auto hContext = v2_cast(hContextOpque);
  if (!hContext->RefCount.release())
    return UR_RESULT_SUCCESS;

  auto Platform = hContext->getPlatform();
  {
    std::scoped_lock<ur_shared_mutex> Lock(Platform->ContextsMutex);
    auto &Contexts = Platform->Contexts;
    auto It = std::find(Contexts.begin(), Contexts.end(), hContextOpque);
    if (It != Contexts.end()) {
      Contexts.erase(It);
    }
  }
  delete hContext;
  return UR_RESULT_SUCCESS;
} catch (...) {
  return exceptionToResult(std::current_exception());
}

ur_result_t urContextGetInfo(::ur_context_handle_t hContextOpque,
                             ur_context_info_t contextInfoType, size_t propSize,
                             void *pContextInfo, size_t *pPropSizeRet) try {
  auto hContext = v2_cast(hContextOpque);
  UrReturnHelper ReturnValue(propSize, pContextInfo, pPropSizeRet);
  switch (
      (uint32_t)contextInfoType) { // cast to avoid warnings on EXT enum values
  case UR_CONTEXT_INFO_DEVICES:
    return ReturnValue(hContext->getDevices().data(),
                       hContext->getDevices().size());
  case UR_CONTEXT_INFO_NUM_DEVICES:
    return ReturnValue(uint32_t(hContext->getDevices().size()));
  case UR_CONTEXT_INFO_REFERENCE_COUNT:
    return ReturnValue(uint32_t{hContext->RefCount.getCount()});
  case UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT:
    // TODO: this is currently not implemented
    return ReturnValue(uint8_t{false});
  case UR_CONTEXT_INFO_USM_FILL2D_SUPPORT:
    // 2D USM fill is not supported.
    return ReturnValue(uint8_t{false});
  default:
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
} catch (...) {
  return exceptionToResult(std::current_exception());
}
} // namespace ur::level_zero::v2
