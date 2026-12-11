//===--------- queue_immediate_in_order.cpp - Level Zero Adapter ---------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "queue_immediate_out_of_order.hpp"
#include "../common/latency_tracker.hpp"
#include "../common/platform.hpp"
#include "command_list_manager.hpp"
#include "ur.hpp"

#include <tuple>

namespace ur::level_zero::v2 {

template <size_t N>
std::array<ur_command_list_manager, N> createCommandListManagers(
    ur_context_handle_t hContext, ur_device_handle_t hDevice, uint32_t ordinal,
    ze_command_queue_priority_t priority, std::optional<int32_t> index,
    std::optional<int32_t> priorityLevel) {
  return createArrayOf<ur_command_list_manager, N>([&](size_t) {
    return ur_command_list_manager(
        hContext, hDevice,
        hContext->getCommandListCache().getImmediateCommandList(
            hDevice->ZeDevice,
            {true, ordinal, true /* always enable copy offload */},
            ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, priority, index,
            priorityLevel));
  });
}

ur_queue_immediate_out_of_order_t::locked_command_lists
ur_queue_immediate_out_of_order_t::lockAllCommandLists() {
  auto listLocks =
      createArrayOf<std::unique_lock<ur_mutex>, numCommandLists>([&](size_t i) {
        return std::unique_lock(commandListMutexes[i], std::defer_lock);
      });
  std::apply([](auto &...locks) { std::lock(locks...); }, listLocks);
  std::unique_lock submissionLock(submissionMutex);
  return {&commandListManagers, std::move(listLocks),
          std::move(submissionLock)};
}

ur_queue_immediate_out_of_order_t::ur_queue_immediate_out_of_order_t(
    ur_context_handle_t hContext, ur_device_handle_t hDevice, uint32_t ordinal,
    ze_command_queue_priority_t priority, std::optional<int32_t> index,
    std::optional<int32_t> priorityLevel, event_flags_t eventFlags,
    ur_queue_flags_t flags)
    : hContext(hContext), hDevice(hDevice),
      eventPool(hContext->getEventPoolCache(PoolCacheType::Immediate)
                    .borrow(hDevice->Id.value(), eventFlags)),
      commandListManagers(createCommandListManagers<numCommandLists>(
          hContext, hDevice, ordinal, priority, index, priorityLevel)),
      flags(flags) {
  for (size_t i = 0; i < numCommandLists; i++) {
    barrierEvents[i] = eventPool->allocate();
  }
}

ur_result_t ur_queue_immediate_out_of_order_t::queueGetInfo(
    ur_queue_info_t propName, size_t propSize, void *pPropValue,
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
    auto isCmdListEmpty = [](ze_command_list_handle_t cmdList) {
      auto status = ZE_CALL_NOCHECK(zeCommandListHostSynchronize, (cmdList, 0));
      if (status == ZE_RESULT_SUCCESS) {
        return true;
      } else if (status == ZE_RESULT_NOT_READY) {
        return false;
      } else {
        UR_DFAILURE("getting queue info failed with: " << status);
        throw ze2urResult(status);
      }
    };

    auto locks = lockAllCommandLists();
    bool empty =
        std::all_of(commandListManagers.begin(), commandListManagers.end(),
                    [&](auto &manager) {
                      return isCmdListEmpty(manager.getZeCommandList());
                    });

    return ReturnValue(empty);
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

ur_result_t ur_queue_immediate_out_of_order_t::queueGetNativeHandle(
    ur_queue_native_desc_t *pDesc, ur_native_handle_t *phNativeQueue) {
  // This list is stable across capture transitions. Do not take the submission
  // lock, which may be held while waiting for a host-signalled event.
  *phNativeQueue = reinterpret_cast<ur_native_handle_t>(
      commandListManagers[captureCmdListManagerIdx].getZeCommandList());
  if (pDesc && pDesc->pNativeData) {
    // pNativeData == isImmediateQueue
    *(reinterpret_cast<int32_t *>(pDesc->pNativeData)) = 1;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t ur_queue_immediate_out_of_order_t::queueFinish() {
  TRACK_SCOPE_LATENCY("ur_queue_immediate_out_of_order_t::queueFinish");

  for (size_t i = 0; i < numCommandLists; i++) {
    std::unique_lock listLock(commandListMutexes[i]);
    ZE2UR_CALL(zeCommandListHostSynchronize,
               (commandListManagers[i].getZeCommandList(), UINT64_MAX));
    UR_CALL(commandListManagers[i].releaseSubmittedKernels());
  }

  std::unique_lock submissionLock(submissionMutex);
  // A previously synchronized list may have accepted new work while we waited
  // on another list. Only recycle frees whose completion events are signalled.
  hContext->getAsyncPool()->cleanupPoolsForQueue(this, true);
  hContext->forEachUsmPool([this](ur_usm_pool_handle_t hPool) {
    hPool->cleanupPoolsForQueue(this, true);
    return true;
  });

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_queue_immediate_out_of_order_t::queueFlush() {
  return UR_RESULT_SUCCESS;
}

ur_queue_immediate_out_of_order_t::~ur_queue_immediate_out_of_order_t() {
  try {
    UR_CALL_THROWS(queueFinish());

    for (size_t i = 0; i < numCommandLists; i++) {
      barrierEvents[i]->release();
    }
  } catch (...) {
    // Ignore errors during destruction
  }
}

ur_result_t ur_queue_immediate_out_of_order_t::enqueueEventsWaitWithBarrier(
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_queue_immediate_out_of_order_t::enqueueEventsWaitWithBarrier");
  if (phEvent)
    *phEvent = nullptr;
  return enqueueEventsWaitWithBarrierExt(nullptr, numEventsInWaitList,
                                         phEventWaitList, phEvent);
}

ur_result_t ur_queue_immediate_out_of_order_t::enqueueEventsWaitWithBarrierExt(
    const ur_exp_enqueue_ext_properties_t *pProperties,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_queue_immediate_out_of_order_t::enqueueEventsWaitWithBarrierExt");

  const bool graphExternal =
      pProperties &&
      (pProperties->flags & UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL);
  if (graphExternal &&
      !hDevice->Platform->isGraphExternalEventsSupported(hDevice))
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;

  if (phEvent && *phEvent && !(*phEvent)->isCounter())
    return UR_RESULT_ERROR_INVALID_ARGUMENT;

  // A graph-external signal needs a reusable event: a new one would come from
  // the event pool, while the graph keeps referring to it.
  if (graphExternal && phEvent && !*phEvent)
    return UR_RESULT_ERROR_INVALID_VALUE;

  wait_list_view waitListView =
      wait_list_view(phEventWaitList, numEventsInWaitList);

  bool needsRealBarrier = (flags & UR_QUEUE_FLAG_PROFILING_ENABLE) != 0;
  auto barrierFn = [needsRealBarrier](ur_command_list_manager &cmdListManager,
                                      wait_list_view &waitList,
                                      ur_event_handle_t hEvent) {
    return needsRealBarrier
               ? cmdListManager.appendEventsWaitWithBarrier(waitList, hEvent)
               : cmdListManager.appendEventsWait(waitList, hEvent);
  };

  auto commandListManagersLocked = lockAllCommandLists();
  bool captureActive = false;
  commandListManagersLocked[captureCmdListManagerIdx].queryGraphCaptureActive(
      &captureActive);
  if (graphExternal) {
    if (!captureActive)
      return UR_RESULT_ERROR_COMMAND_LIST_NOT_CAPTURING;

    // zeCommandListAppendBarrier takes no pNext, so a graph-external barrier
    // always becomes a wait and a signal, also on profiling queues.
    return commandListManagersLocked[captureCmdListManagerIdx].appendEventsWait(
        waitListView,
        createEventOrReuseIfRequested(eventPool.get(), phEvent, this), true);
  }
  if (captureActive) {
    return std::invoke(
        barrierFn, commandListManagersLocked[captureCmdListManagerIdx],
        waitListView,
        createEventOrReuseIfRequested(eventPool.get(), phEvent, this));
  }

  // Enqueue wait for the user-provider events on the first command list.
  UR_CALL(commandListManagersLocked[0].appendEventsWait(waitListView,
                                                        barrierEvents[0]));

  wait_list_view emptyWaitlist = wait_list_view(nullptr, 0);

  // Request barrierEvents[id] to be signaled on remaining command lists.
  for (size_t id = 1; id < numCommandLists; id++) {
    UR_CALL(commandListManagersLocked[id].appendEventsWait(emptyWaitlist,
                                                           barrierEvents[id]));
  }

  // Enqueue barriers on all command lists by waiting on barrierEvents.
  wait_list_view barrierEventsWaitList =
      wait_list_view(barrierEvents.data(), numCommandLists);

  if (phEvent) {
    ur_event_handle_t event =
        createEventOrReuseIfRequested(eventPool.get(), phEvent, this);

    UR_CALL(std::invoke(barrierFn, commandListManagersLocked[0],
                        barrierEventsWaitList, event));
  }

  for (size_t id = phEvent ? 1 : 0; id < numCommandLists; id++) {
    UR_CALL(std::invoke(barrierFn, commandListManagersLocked[id],
                        barrierEventsWaitList, nullptr));
  }

  return UR_RESULT_SUCCESS;
}

} // namespace ur::level_zero::v2
