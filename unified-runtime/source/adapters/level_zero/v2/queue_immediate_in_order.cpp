//===--------- queue_immediate_in_order.cpp - Level Zero Adapter ---------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "queue_immediate_in_order.hpp"
#include "command_buffer.hpp"
#include "kernel.hpp"
#include "memory.hpp"
#include "ur.hpp"

#include "../common/helpers/kernel_helpers.hpp"
#include "../common/image_common.hpp"
#include "../common/latency_tracker.hpp"

#include "../program.hpp"
#include "ur_interface_loader.hpp"

namespace ur::level_zero::v2 {

// Copy offload corrupts DG2 2D region copies.
static bool copyOffloadEnabledFor(ur_device_handle_t hDevice) {
  if (hDevice->isDG2()) {
    UR_LOG(INFO, "Copy offload disabled for DG2.");
    return false;
  }
  return true;
}

ur_queue_immediate_in_order_t::ur_queue_immediate_in_order_t(
    ur_context_handle_t hContext, ur_device_handle_t hDevice, uint32_t ordinal,
    ze_command_queue_priority_t priority, std::optional<int32_t> index,
    std::optional<int32_t> priorityLevel, event_flags_t eventFlags,
    ur_queue_flags_t flags)
    : hContext(hContext), hDevice(hDevice),
      commandListManager(
          hContext, hDevice,
          hContext->getCommandListCache().getImmediateCommandList(
              hDevice->ZeDevice,
              {true, ordinal, copyOffloadEnabledFor(hDevice)},
              ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, priority, index,
              priorityLevel)),
      flags(flags),
      eventPool(hContext->getEventPoolCache(PoolCacheType::Immediate)
                    .borrow(hDevice->Id.value(), eventFlags)) {}

ur_queue_immediate_in_order_t::ur_queue_immediate_in_order_t(
    ur_context_handle_t hContext, ur_device_handle_t hDevice,
    raii::command_list_unique_handle commandListHandle,
    event_flags_t eventFlags, ur_queue_flags_t flags)
    : hContext(hContext), hDevice(hDevice),
      commandListManager(hContext, hDevice, std::move(commandListHandle)),
      flags(flags),
      eventPool(hContext->getEventPoolCache(PoolCacheType::Immediate)
                    .borrow(hDevice->Id.value(), eventFlags)) {}

ur_result_t
ur_queue_immediate_in_order_t::queueGetInfo(ur_queue_info_t propName,
                                            size_t propSize, void *pPropValue,
                                            size_t *pPropSizeRet) {
  UrReturnHelper ReturnValue(propSize, pPropValue, pPropSizeRet);
  // TODO: consider support for queue properties and size
  switch ((uint32_t)propName) { // cast to avoid warnings on EXT enum values
  case UR_QUEUE_INFO_CONTEXT:
    return ReturnValue(hContext);
  case UR_QUEUE_INFO_DEVICE:
    return ReturnValue(hDevice);
  case UR_QUEUE_INFO_REFERENCE_COUNT:
    return ReturnValue(uint32_t{RefCount.getCount()});
  case UR_QUEUE_INFO_FLAGS:
    return ReturnValue(flags);
  case UR_QUEUE_INFO_SIZE:
  case UR_QUEUE_INFO_DEVICE_DEFAULT:
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  case UR_QUEUE_INFO_EMPTY: {
    auto status = ZE_CALL_NOCHECK(
        zeCommandListHostSynchronize,
        (commandListManager.get_no_lock()->getZeCommandList(), 0));
    if (status == ZE_RESULT_SUCCESS) {
      return ReturnValue(true);
    } else if (status == ZE_RESULT_NOT_READY) {
      return ReturnValue(false);
    } else {
      return ze2urResult(status);
    }
  }
  default:
    UR_LOG(ERR,
           "Unsupported ParamName in urQueueGetInfo: "
           "ParamName=ParamName={}(0x{})",
           propName, logger::toHex(propName));
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_queue_immediate_in_order_t::queueGetNativeHandle(
    ur_queue_native_desc_t *pDesc, ur_native_handle_t *phNativeQueue) {
  *phNativeQueue = reinterpret_cast<ur_native_handle_t>(
      commandListManager.get_no_lock()->getZeCommandList());
  if (pDesc && pDesc->pNativeData) {
    // pNativeData == isImmediateQueue
    *(reinterpret_cast<int32_t *>(pDesc->pNativeData)) = 1;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t ur_queue_immediate_in_order_t::queueFinish() {
  TRACK_SCOPE_LATENCY("ur_queue_immediate_in_order_t::queueFinish");

  auto lockedCommandListManager = commandListManager.lock();

  {
    TRACK_SCOPE_LATENCY("ur_queue_immediate_in_order_t::hostSynchronize");
    ZE2UR_CALL(zeCommandListHostSynchronize,
               (lockedCommandListManager->getZeCommandList(), UINT64_MAX));
  }

  {
    TRACK_SCOPE_LATENCY("ur_queue_immediate_in_order_t::asyncPools");
    hContext->getAsyncPool()->cleanupPoolsForQueue(this);
    hContext->forEachUsmPool([this](ur_usm_pool_handle_t hPool) {
      hPool->cleanupPoolsForQueue(this);
      return true;
    });
  }

  {
    TRACK_SCOPE_LATENCY(
        "ur_queue_immediate_in_order_t::releaseSubmittedKernels");
    UR_CALL(lockedCommandListManager->releaseSubmittedKernels());
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_queue_immediate_in_order_t::queueFlush() {
  return UR_RESULT_SUCCESS;
}

ur_queue_immediate_in_order_t::~ur_queue_immediate_in_order_t() {
  try {
    UR_CALL_THROWS(queueFinish());
  } catch (...) {
    // Ignore errors during destruction
  }
}

ur_result_t ur_queue_immediate_in_order_t::enqueueEventsWaitWithBarrier(
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_queue_immediate_in_order_t::enqueueEventsWaitWithBarrier");
  if (phEvent)
    *phEvent = nullptr;
  return enqueueEventsWaitWithBarrierExt(nullptr, numEventsInWaitList,
                                         phEventWaitList, phEvent);
}

ur_result_t ur_queue_immediate_in_order_t::enqueueEventsWaitWithBarrierExt(
    const ur_exp_enqueue_ext_properties_t *pProperties,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_queue_immediate_in_order_t::enqueueEventsWaitWithBarrierExt");

  const bool graphExternal =
      pProperties &&
      (pProperties->flags & UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL);
  if (graphExternal &&
      !hDevice->Platform->isGraphExternalEventsSupported(hDevice))
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;

  wait_list_view waitListView =
      wait_list_view(phEventWaitList, numEventsInWaitList);

  if (phEvent && *phEvent && !(*phEvent)->isCounter())
    return UR_RESULT_ERROR_INVALID_ARGUMENT;

  // A graph-external signal needs a reusable event: a new one would come from
  // the event pool, while the graph keeps referring to it.
  if (graphExternal && phEvent && !*phEvent)
    return UR_RESULT_ERROR_INVALID_VALUE;

  auto &&cmdListMan = commandListManager.lock();

  if (graphExternal) {
    bool captureActive = false;
    UR_CALL(cmdListMan->queryGraphCaptureActive(&captureActive));
    if (!captureActive)
      return UR_RESULT_ERROR_COMMAND_LIST_NOT_CAPTURING;
  }

  ur_event_handle_t event =
      createEventOrReuseIfRequested(eventPool.get(), phEvent, this);

  // zeCommandListAppendBarrier takes no pNext, so a graph-external barrier
  // always becomes a wait and a signal, also on profiling queues.
  if (graphExternal)
    return cmdListMan->appendEventsWait(waitListView, event, true);

  if (flags & UR_QUEUE_FLAG_PROFILING_ENABLE)
    return cmdListMan->appendEventsWaitWithBarrier(waitListView, event);

  return cmdListMan->appendEventsWait(waitListView, event);
}
} // namespace ur::level_zero::v2
