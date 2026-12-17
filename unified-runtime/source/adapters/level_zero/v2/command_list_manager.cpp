//===--------- command_list_manager.cpp - Level Zero Adapter --------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "command_list_manager.hpp"
#include "../common/helpers/kernel_helpers.hpp"
#include "../common/helpers/memory_helpers.hpp"
#include "../common/sampler.hpp"
#include "command_buffer.hpp"
#include "common.hpp"
#include "context.hpp"
#include "graph.hpp"
#include "kernel.hpp"
#include "memory.hpp"
#include "ur_interface_loader.hpp"
#include "ur_util.hpp"

#include <charconv>

namespace ur::level_zero::v2 {

const size_t ur_command_list_manager::maxSubmittedKernels = [] {
  constexpr size_t defaultLimit = 10000;
  // Only create a logger when there is something to report. Static adapters
  // share the loader's singleton, which urLoaderInit has not configured yet,
  // and a second logger would reopen the same output file.
  // Destroying a stderr sink marks logging as torn down for the whole library.
  auto warn = [](auto &&...args) {
    static auto log = logger::create_logger("level_zero");
    UR_LOG_L(log, WARN, args...);
  };

  std::optional<std::string> value;
  try {
    value = ur_getenv("UR_L0_V2_MAX_SUBMITTED_KERNELS");
  } catch (const std::invalid_argument &) {
    // Windows ur_getenv rejects values of 1024 bytes or longer.
    warn("UR_L0_V2_MAX_SUBMITTED_KERNELS value too long; using {}",
         defaultLimit);
    return defaultLimit;
  }
  if (!value)
    return defaultLimit;

  size_t limit = 0;
  auto [end, error] =
      std::from_chars(value->data(), value->data() + value->size(), limit);
  if (error == std::errc{} && end == value->data() + value->size() && limit > 0)
    return limit;

  warn("Invalid UR_L0_V2_MAX_SUBMITTED_KERNELS value '{}'; using {}", *value,
       defaultLimit);
  return defaultLimit;
}();

thread_local std::vector<ze_event_handle_t> waitList;
// The wait_list_view is a wrapper for eventsWaitLists, which:
// -  enables passing a ze_event_handle_t buffer created from events as an
// argument for the driver API;
// - handles enqueueing operations associated with given events if these
// operations have not already been set for execution.
//
// Previously, it only stored the waitlist and the corresponding event count in
// a single container. Currently, the constructor also ensures that all
// associated operations will eventually be executed, which is required for
// batched queues in L0v2.
//
// Wait events might have been created in batched queues, which use regular
// command lists (batches). Since regular command lists are not executed
// immediately, but only after enqueueing on immediate lists, it is necessary to
// enqueue the regular command list associated with the given event. Otherwise,
// the event would never be signalled. The enqueueing is performed in
// onWaitListUse().
//
// In the case of batched queues, the function onWaitListUse() is not called if
// the current queue created the given event. The operation associated with the
// given wait_list_view is added to the current batch of the queue. The entire
// batch is then enqueued for execution, i.e., as part of queueFinish or
// queueFlush. For the same queue, events from the given eventsWaitList are
// enqueued before the associated operation is executed.

template <bool HasBatchedQueue>
void getZeHandlesBuffer(const ur_event_handle_t *phWaitEvents,
                        uint32_t numWaitEvents,
                        ur_queue_t_ *currentBatchedQueue) {
  for (uint32_t i = 0; i < numWaitEvents; i++) {
    // checking if the current queue has created the given event applies only
    // to batched queues
    if constexpr (HasBatchedQueue) {
      if (currentBatchedQueue != phWaitEvents[i]->getQueue()) {
        phWaitEvents[i]->onWaitListUse();
      }
    }
    waitList[i] = phWaitEvents[i]->getZeEvent();
  }
}

void wait_list_view::init(uint32_t numWaitEvents) {
  num = numWaitEvents;
  max_size = num + 1;

  waitList.resize(max_size);
}

void wait_list_view::setHandles(const ur_event_handle_t *phWaitEvents) {
  // vector.data() does not guarantee the null being returned in case of an
  // empty vector.
  // Explicit handling nullptr prevents passing uninitialized buffer to the
  // driver
  handles = phWaitEvents == nullptr ? nullptr : waitList.data();
}

wait_list_view::wait_list_view(const ur_event_handle_t *phWaitEvents,
                               uint32_t numWaitEvents) {
  init(numWaitEvents);
  getZeHandlesBuffer<false>(phWaitEvents, numWaitEvents, nullptr);
  setHandles(phWaitEvents);
}

wait_list_view::wait_list_view(const ur_event_handle_t *phWaitEvents,
                               uint32_t numWaitEvents,
                               ur_queue_t_ *currentBatchedQueue) {

  init(numWaitEvents);
  getZeHandlesBuffer<true>(phWaitEvents, numWaitEvents, currentBatchedQueue);
  setHandles(phWaitEvents);
}

// At most one additional event might be added after creating the given waitlist
void wait_list_view::addEvent(ur_event_handle_t phEvent) {
  if (!phEvent) {
    return;
  }

  if (handles) {
    assert(num != max_size);
    handles[num] = phEvent->getZeEvent();
    num++;
  } else {
    waitList.resize(0);
    waitList.emplace_back(phEvent->getZeEvent());
    num++;
    handles = waitList.data();
  }
}

ur_command_list_manager::ur_command_list_manager(
    ur_context_handle_t hContext, ur_device_handle_t hDevice,
    v2::raii::command_list_unique_handle &&commandList, bool isImmediate)
    : hContext(hContext), hDevice(hDevice),
      zeCommandList(std::move(commandList)), isImmediate(isImmediate) {}

ur_command_list_manager::~ur_command_list_manager() {
  // Moved-from managers own no command list.
  if (zeCommandList && hContext.get() && tracksGraphCapture())
    hContext.get()->releaseCapturedKernels(getZeCommandList(),
                                           true /* listDestroyed */);
}

bool ur_command_list_manager::tracksGraphCapture() {
  return isImmediate && checkGraphExtensionSupport(hContext.get());
}

v2::raii::command_list_unique_handle &&
ur_command_list_manager::releaseCommandList() {
  return std::move(zeCommandList);
}

void ur_command_list_manager::replaceCommandList(
    v2::raii::command_list_unique_handle &&cmdlist) {
  zeCommandList = std::move(cmdlist);
}

ur_result_t ur_command_list_manager::appendGenericFillUnlocked(
    ur_mem_buffer_t *dst, size_t offset, size_t patternSize,
    const void *pPattern, size_t size, wait_list_view &waitListView,
    ur_event_handle_t phEvent, ur_command_t commandType) {

  auto zeSignalEvent = getSignalEvent(phEvent, commandType);

  auto pDst = ur_cast<char *>(dst->getDevicePtr(
      hDevice.get(), ur_mem_buffer_t::device_access_mode_t::read_only, offset,
      size, zeCommandList.get(), waitListView));

  // PatternSize must be a power of two for zeCommandListAppendMemoryFill.
  // When it's not, the fill is emulated with zeCommandListAppendMemoryCopy.
  if (isPowerOf2(patternSize)) {
    ZE2UR_CALL(zeCommandListAppendMemoryFill,
               (zeCommandList.get(), pDst, pPattern, patternSize, size,
                zeSignalEvent, waitListView.num, waitListView.handles));
  } else {
    // Copy pattern into every entry in memory array pointed by Ptr.
    uint32_t numOfCopySteps = size / patternSize;
    const void *src = pPattern;

    for (uint32_t step = 0; step < numOfCopySteps; ++step) {
      void *pStepDst = reinterpret_cast<void *>(
          reinterpret_cast<uint8_t *>(pDst) + step * patternSize);
      ZE2UR_CALL(zeCommandListAppendMemoryCopy,
                 (zeCommandList.get(), pStepDst, src, patternSize,
                  step == numOfCopySteps - 1 ? zeSignalEvent : nullptr,
                  waitListView.num, waitListView.handles));
      waitListView.clear();
    }
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendGenericCopyUnlocked(
    ur_mem_buffer_t *src, ur_mem_buffer_t *dst, bool blocking, size_t srcOffset,
    size_t dstOffset, size_t size, wait_list_view &waitListView,
    ur_event_handle_t phEvent, ur_command_t commandType) {
  auto zeSignalEvent = getSignalEvent(phEvent, commandType);

  auto pSrc = ur_cast<char *>(src->getDevicePtr(
      hDevice.get(), ur_mem_buffer_t::device_access_mode_t::read_only,
      srcOffset, size, zeCommandList.get(), waitListView));

  auto pDst = ur_cast<char *>(dst->getDevicePtr(
      hDevice.get(), ur_mem_buffer_t::device_access_mode_t::write_only,
      dstOffset, size, zeCommandList.get(), waitListView));

  ZE2UR_CALL(zeCommandListAppendMemoryCopy,
             (zeCommandList.get(), pDst, pSrc, size, zeSignalEvent,
              waitListView.num, waitListView.handles));

  if (blocking) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (zeCommandList.get(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendRegionCopyUnlocked(
    ur_mem_buffer_t *src, ur_mem_buffer_t *dst, bool blocking,
    ur_rect_offset_t srcOrigin, ur_rect_offset_t dstOrigin,
    ur_rect_region_t region, size_t srcRowPitch, size_t srcSlicePitch,
    size_t dstRowPitch, size_t dstSlicePitch, wait_list_view &waitListView,
    ur_event_handle_t phEvent, ur_command_t commandType) {
  auto zeParams = ur2zeRegionParams(srcOrigin, dstOrigin, region, srcRowPitch,
                                    dstRowPitch, srcSlicePitch, dstSlicePitch);

  auto zeSignalEvent = getSignalEvent(phEvent, commandType);

  auto pSrc = ur_cast<char *>(src->getDevicePtr(
      hDevice.get(), ur_mem_buffer_t::device_access_mode_t::read_only, 0,
      src->getSize(), zeCommandList.get(), waitListView));
  auto pDst = ur_cast<char *>(dst->getDevicePtr(
      hDevice.get(), ur_mem_buffer_t::device_access_mode_t::write_only, 0,
      dst->getSize(), zeCommandList.get(), waitListView));

  ZE2UR_CALL(zeCommandListAppendMemoryCopyRegion,
             (zeCommandList.get(), pDst, &zeParams.dstRegion, zeParams.dstPitch,
              zeParams.dstSlicePitch, pSrc, &zeParams.srcRegion,
              zeParams.srcPitch, zeParams.srcSlicePitch, zeSignalEvent,
              waitListView.num, waitListView.handles));

  if (blocking) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (zeCommandList.get(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ze_event_handle_t
ur_command_list_manager::getSignalEvent(ur_event_handle_t hUserEvent,
                                        ur_command_t commandType) {
  if (hUserEvent) {
    hUserEvent->setCommandType(commandType);
    return hUserEvent->getZeEvent();
  } else {
    return nullptr;
  }
}

// must be called with hKernel->Mutex held
ur_result_t ur_command_list_manager::appendKernelLaunchLocked(
    ur_kernel_handle_t hKernel, ze_kernel_handle_t hZeKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, wait_list_view &waitListView,
    ur_event_handle_t phEvent, bool cooperative, bool callWithArgs,
    void *pNext) {

  ze_group_count_t zeThreadGroupDimensions{1, 1, 1};
  uint32_t WG[3]{};
  UR_CALL(calculateKernelWorkDimensions(hZeKernel, hDevice.get(),
                                        zeThreadGroupDimensions, WG, workDim,
                                        pGlobalWorkSize, pLocalWorkSize));

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_KERNEL_LAUNCH);

  UR_CALL(hKernel->prepareForSubmission(
      hContext.get(), hDevice.get(), pGlobalWorkOffset, workDim, WG[0], WG[1],
      WG[2], getZeCommandList(), waitListView));

  // Hold GraphMapMutex from the append until the kernel is recorded, so that
  // ending a capture (which can also end forks on other lists) cannot happen
  // in between and leave a captured kernel without a graph reference. The
  // lock is shared, so launches do not wait for each other. An append that
  // blocks delays capture ends and graph creation or destruction, and, if a
  // waiting writer blocks new readers (not so with glibc's default rwlock),
  // other launches too.
  std::shared_lock captureLock(hContext.get()->GraphMapMutex, std::defer_lock);
  if (tracksGraphCapture())
    captureLock.lock();

  if (callWithArgs) {
    // zeCommandListAppendLaunchKernelWithArguments
    TRACK_SCOPE_LATENCY("ur_command_list_manager::"
                        "zeCommandListAppendLaunchKernelWithArguments");
    ze_group_size_t groupSize = {WG[0], WG[1], WG[2]};
    ZE2UR_CALL(zeCommandListAppendLaunchKernelWithArguments,
               (getZeCommandList(), hZeKernel, zeThreadGroupDimensions,
                groupSize, hKernel->kernelArgs.data(), pNext, zeSignalEvent,
                waitListView.num, waitListView.handles));
  } else if (cooperative) {
    // zeCommandListAppendLaunchCooperativeKernel
    TRACK_SCOPE_LATENCY("ur_command_list_manager::"
                        "zeCommandListAppendLaunchCooperativeKernel");
    ZE2UR_CALL(zeCommandListAppendLaunchCooperativeKernel,
               (getZeCommandList(), hZeKernel, &zeThreadGroupDimensions,
                zeSignalEvent, waitListView.num, waitListView.handles));
  } else {
    // zeCommandListAppendLaunchKernel
    TRACK_SCOPE_LATENCY("ur_command_list_manager::"
                        "zeCommandListAppendLaunchKernel");
    ZE2UR_CALL(zeCommandListAppendLaunchKernel,
               (getZeCommandList(), hZeKernel, &zeThreadGroupDimensions,
                zeSignalEvent, waitListView.num, waitListView.handles));
  }

  recordSubmittedKernel(hKernel);

  postSubmit(hZeKernel, pGlobalWorkOffset);

  return UR_RESULT_SUCCESS;
}

static ur_result_t kernelLaunchChecks(ur_kernel_handle_t hKernel,
                                      uint32_t workDim) {
  UR_ASSERT(hKernel, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(hKernel->getProgramHandle(), UR_RESULT_ERROR_INVALID_NULL_POINTER);
  UR_ASSERT(workDim > 0, UR_RESULT_ERROR_INVALID_WORK_DIMENSION);
  UR_ASSERT(workDim < 4, UR_RESULT_ERROR_INVALID_WORK_DIMENSION);

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendKernelLaunchUnlocked(
    ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, wait_list_view &waitListView,
    ur_event_handle_t phEvent, bool cooperative) {

  ur_result_t checkResult = kernelLaunchChecks(hKernel, workDim);
  if (checkResult != UR_RESULT_SUCCESS) {
    return checkResult;
  }

  ze_kernel_handle_t hZeKernel = hKernel->getZeHandle(hDevice.get());

  std::scoped_lock<ur_shared_mutex> Lock(hKernel->Mutex);

  return appendKernelLaunchLocked(
      hKernel, hZeKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize,
      pLocalWorkSize, waitListView, phEvent, cooperative);
}

ur_result_t ur_command_list_manager::appendKernelLaunch(
    ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendKernelLaunch");

  ur_kernel_launch_ext_properties_t *_launchPropList =
      const_cast<ur_kernel_launch_ext_properties_t *>(launchPropList);
  if (_launchPropList &&
      _launchPropList->flags & UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    UR_CALL(appendKernelLaunchUnlocked(
        hKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize, pLocalWorkSize,
        waitListView, phEvent, true /* cooperative */));
    return UR_RESULT_SUCCESS;
  }

  if (_launchPropList &&
      _launchPropList->flags & ~UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    // We don't support any other flags.
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  while (_launchPropList != nullptr) {
    if (_launchPropList->stype !=
        as_stype<ur_kernel_launch_ext_properties_t>()) {
      // We don't support any other properties.
      return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    _launchPropList = static_cast<ur_kernel_launch_ext_properties_t *>(
        _launchPropList->pNext);
  }

  UR_CALL(appendKernelLaunchUnlocked(
      hKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize, pLocalWorkSize,
      waitListView, phEvent, false /* cooperative */));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendUSMMemcpy(
    bool blocking, void *pDst, const void *pSrc, size_t size,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMMemcpy");

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_USM_MEMCPY);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  ZE2UR_CALL(zeCommandListAppendMemoryCopy,
             (zeCommandList.get(), pDst, pSrc, size, zeSignalEvent,
              numWaitEvents, pWaitEvents));

  if (blocking) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (zeCommandList.get(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemBufferFill(
    ur_mem_handle_t hMem, const void *pPattern, size_t patternSize,
    size_t offset, size_t size, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferFill");

  auto hBuffer = hMem->getBuffer();
  UR_ASSERT(offset + size <= hBuffer->getSize(), UR_RESULT_ERROR_INVALID_SIZE);

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  return appendGenericFillUnlocked(hBuffer, offset, patternSize, pPattern, size,
                                   waitListView, phEvent,
                                   UR_COMMAND_MEM_BUFFER_FILL);
}

ur_result_t ur_command_list_manager::appendUSMFill(
    void *pMem, size_t patternSize, const void *pPattern, size_t size,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMFill");

  ur_usm_handle_t dstHandle(hContext.get(), size, pMem);
  return appendGenericFillUnlocked(&dstHandle, 0, patternSize, pPattern, size,
                                   waitListView, phEvent, UR_COMMAND_USM_FILL);
}

ur_result_t ur_command_list_manager::appendUSMPrefetch(
    const void *pMem, size_t size, ur_usm_migration_flags_t flags,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMPrefetch");

  switch (flags) {
  case UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE:
    break;
  case UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST:
    UR_LOG(WARN,
           "appendUSMPrefetch: L0v2 does not support prefetch to host yet");
    break;
  default:
    UR_LOG(ERR, "appendUSMPrefetch: invalid USM migration flag");
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_USM_PREFETCH);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  if (pWaitEvents) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (zeCommandList.get(), numWaitEvents, pWaitEvents));
  }
  // TODO: Support migration flags after L0 backend support is added
  if (flags == UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE) {
    ZE2UR_CALL(zeCommandListAppendMemoryPrefetch,
               (zeCommandList.get(), pMem, size));
  }
  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (zeCommandList.get(), zeSignalEvent));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendUSMAdvise(
    const void *pMem, size_t size, ur_usm_advice_flags_t advice,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMAdvise");

  auto zeAdvice = ur_cast<ze_memory_advice_t>(advice);

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_USM_ADVISE);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  if (pWaitEvents) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (zeCommandList.get(), numWaitEvents, pWaitEvents));
  }

  ZE2UR_CALL(
      zeCommandListAppendMemAdvise,
      (zeCommandList.get(), hDevice.get()->ZeDevice, pMem, size, zeAdvice));

  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (zeCommandList.get(), zeSignalEvent));
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemBufferRead(
    ur_mem_handle_t hMem, bool blockingRead, size_t offset, size_t size,
    void *pDst, wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferRead");

  auto hBuffer = hMem->getBuffer();
  UR_ASSERT(offset + size <= hBuffer->getSize(), UR_RESULT_ERROR_INVALID_SIZE);

  ur_usm_handle_t dstHandle(hContext.get(), size, pDst);

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  return appendGenericCopyUnlocked(hBuffer, &dstHandle, blockingRead, offset, 0,
                                   size, waitListView, phEvent,
                                   UR_COMMAND_MEM_BUFFER_READ);
}

ur_result_t ur_command_list_manager::appendMemBufferWrite(
    ur_mem_handle_t hMem, bool blockingWrite, size_t offset, size_t size,
    const void *pSrc, wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferWrite");

  auto hBuffer = hMem->getBuffer();
  UR_ASSERT(offset + size <= hBuffer->getSize(), UR_RESULT_ERROR_INVALID_SIZE);

  ur_usm_handle_t srcHandle(hContext.get(), size, pSrc);

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  return appendGenericCopyUnlocked(&srcHandle, hBuffer, blockingWrite, 0,
                                   offset, size, waitListView, phEvent,
                                   UR_COMMAND_MEM_BUFFER_WRITE);
}

ur_result_t ur_command_list_manager::appendMemBufferCopy(
    ur_mem_handle_t hSrc, ur_mem_handle_t hDst, size_t srcOffset,
    size_t dstOffset, size_t size, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferCopy");

  auto hBufferSrc = hSrc->getBuffer();
  auto hBufferDst = hDst->getBuffer();

  UR_ASSERT(srcOffset + size <= hBufferSrc->getSize(),
            UR_RESULT_ERROR_INVALID_SIZE);
  UR_ASSERT(dstOffset + size <= hBufferDst->getSize(),
            UR_RESULT_ERROR_INVALID_SIZE);

  std::scoped_lock<ur_shared_mutex, ur_shared_mutex> lock(
      hBufferSrc->getMutex(), hBufferDst->getMutex());

  return appendGenericCopyUnlocked(hBufferSrc, hBufferDst, false, srcOffset,
                                   dstOffset, size, waitListView, phEvent,
                                   UR_COMMAND_MEM_BUFFER_COPY);
}

ur_result_t ur_command_list_manager::appendMemBufferReadRect(
    ur_mem_handle_t hMem, bool blockingRead, ur_rect_offset_t bufferOrigin,
    ur_rect_offset_t hostOrigin, ur_rect_region_t region, size_t bufferRowPitch,
    size_t bufferSlicePitch, size_t hostRowPitch, size_t hostSlicePitch,
    void *pDst, wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferReadRect");

  auto hBuffer = hMem->getBuffer();
  ur_usm_handle_t dstHandle(hContext.get(), 0, pDst);

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  return appendRegionCopyUnlocked(
      hBuffer, &dstHandle, blockingRead, bufferOrigin, hostOrigin, region,
      bufferRowPitch, bufferSlicePitch, hostRowPitch, hostSlicePitch,
      waitListView, phEvent, UR_COMMAND_MEM_BUFFER_READ_RECT);
}

ur_result_t ur_command_list_manager::appendMemBufferWriteRect(
    ur_mem_handle_t hMem, bool blockingWrite, ur_rect_offset_t bufferOrigin,
    ur_rect_offset_t hostOrigin, ur_rect_region_t region, size_t bufferRowPitch,
    size_t bufferSlicePitch, size_t hostRowPitch, size_t hostSlicePitch,
    void *pSrc, wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferWriteRect");

  auto hBuffer = hMem->getBuffer();
  ur_usm_handle_t srcHandle(hContext.get(), 0, pSrc);

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  return appendRegionCopyUnlocked(
      &srcHandle, hBuffer, blockingWrite, hostOrigin, bufferOrigin, region,
      hostRowPitch, hostSlicePitch, bufferRowPitch, bufferSlicePitch,
      waitListView, phEvent, UR_COMMAND_MEM_BUFFER_WRITE_RECT);
}

ur_result_t ur_command_list_manager::appendMemBufferCopyRect(
    ur_mem_handle_t hSrc, ur_mem_handle_t hDst, ur_rect_offset_t srcOrigin,
    ur_rect_offset_t dstOrigin, ur_rect_region_t region, size_t srcRowPitch,
    size_t srcSlicePitch, size_t dstRowPitch, size_t dstSlicePitch,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferCopyRect");

  auto hBufferSrc = hSrc->getBuffer();
  auto hBufferDst = hDst->getBuffer();

  std::scoped_lock<ur_shared_mutex, ur_shared_mutex> lock(
      hBufferSrc->getMutex(), hBufferDst->getMutex());

  return appendRegionCopyUnlocked(hBufferSrc, hBufferDst, false, srcOrigin,
                                  dstOrigin, region, srcRowPitch, srcSlicePitch,
                                  dstRowPitch, dstSlicePitch, waitListView,
                                  phEvent, UR_COMMAND_MEM_BUFFER_COPY_RECT);
}

ur_result_t ur_command_list_manager::appendUSMMemcpy2D(
    bool blocking, void *pDst, size_t dstPitch, const void *pSrc,
    size_t srcPitch, size_t width, size_t height, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMMemcpy2D");

  ur_rect_offset_t zeroOffset{0, 0, 0};
  ur_rect_region_t region{width, height, 0};

  auto hContextInternal = hContext.get();
  ur_usm_handle_t srcHandle(hContextInternal, 0, pSrc);
  ur_usm_handle_t dstHandle(hContextInternal, 0, pDst);

  return appendRegionCopyUnlocked(&srcHandle, &dstHandle, blocking, zeroOffset,
                                  zeroOffset, region, srcPitch, 0, dstPitch, 0,
                                  waitListView, phEvent,
                                  UR_COMMAND_USM_MEMCPY_2D);
}

ur_result_t ur_command_list_manager::appendTimestampRecordingExp(
    bool blocking, wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendTimestampRecordingExp");

  if (!phEvent) {
    return UR_RESULT_ERROR_INVALID_NULL_HANDLE;
  }

  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  phEvent->initTimestampRecording();

  auto [timestampPtr, zeSignalEvent] = phEvent->getEventEndTimestampAndHandle();

  ZE2UR_CALL(zeCommandListAppendWriteGlobalTimestamp,
             (getZeCommandList(), timestampPtr, zeSignalEvent, numWaitEvents,
              pWaitEvents));

  if (blocking) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (getZeCommandList(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendGenericCommandListsExp(
    uint32_t numCommandLists, ze_command_list_handle_t *phCommandLists,
    ur_event_handle_t phEvent, wait_list_view &waitListView,
    ur_command_t callerCommand) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendGenericCommandListsExp");

  auto zeSignalEvent = getSignalEvent(phEvent, callerCommand);

  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  ZE2UR_CALL(zeCommandListImmediateAppendCommandListsExp,
             (getZeCommandList(), numCommandLists, phCommandLists,
              zeSignalEvent, numWaitEvents, pWaitEvents));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendCommandBufferExp(
    ur_exp_command_buffer_handle_t hCommandBuffer, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {

  auto bufferCommandListLocked = hCommandBuffer->commandListManager.lock();
  ze_command_list_handle_t commandBufferCommandList =
      bufferCommandListLocked->zeCommandList.get();

  assert(phEvent);

  ur_event_handle_t executionEvent =
      hCommandBuffer->getExecutionEventUnlocked();

  if (executionEvent != nullptr) {
    ZE2UR_CALL(zeEventHostSynchronize,
               (executionEvent->getZeEvent(), UINT64_MAX));
  }

  UR_CALL(appendGenericCommandListsExp(1, &commandBufferCommandList, phEvent,
                                       waitListView,
                                       UR_COMMAND_ENQUEUE_COMMAND_BUFFER_EXP));
  UR_CALL(hCommandBuffer->registerExecutionEventUnlocked(phEvent));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemImageRead(
    ur_mem_handle_t hMem, bool blockingRead, ur_rect_offset_t origin,
    ur_rect_region_t region, size_t rowPitch, size_t slicePitch, void *pDst,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemImageRead");

  auto hImage = hMem->getImage();

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_IMAGE_READ);

  auto [zeImage, zeRegion] =
      hImage->getRWRegion(origin, region, rowPitch, slicePitch);

  ZE2UR_CALL(zeCommandListAppendImageCopyToMemory,
             (getZeCommandList(), pDst, zeImage, &zeRegion, zeSignalEvent,
              waitListView.num, waitListView.handles));

  if (blockingRead) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (getZeCommandList(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemImageWrite(
    ur_mem_handle_t hMem, bool blockingWrite, ur_rect_offset_t origin,
    ur_rect_region_t region, size_t rowPitch, size_t slicePitch, void *pSrc,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemImageWrite");

  auto hImage = hMem->getImage();

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_IMAGE_WRITE);

  auto [zeImage, zeRegion] =
      hImage->getRWRegion(origin, region, rowPitch, slicePitch);

  ZE2UR_CALL(zeCommandListAppendImageCopyFromMemory,
             (getZeCommandList(), zeImage, pSrc, &zeRegion, zeSignalEvent,
              waitListView.num, waitListView.handles));

  if (blockingWrite) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (getZeCommandList(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemImageCopy(
    ur_mem_handle_t hSrc, ur_mem_handle_t hDst, ur_rect_offset_t srcOrigin,
    ur_rect_offset_t dstOrigin, ur_rect_region_t region,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemImageWrite");

  auto hImageSrc = hSrc->getImage();
  auto hImageDst = hDst->getImage();

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_IMAGE_COPY);

  auto desc = ur_mem_image_t::getCopyRegions(*hImageSrc, *hImageDst, srcOrigin,
                                             dstOrigin, region);

  auto [zeImageSrc, zeRegionSrc] = desc.src;
  auto [zeImageDst, zeRegionDst] = desc.dst;

  ZE2UR_CALL(zeCommandListAppendImageCopyRegion,
             (getZeCommandList(), zeImageDst, zeImageSrc, &zeRegionDst,
              &zeRegionSrc, zeSignalEvent, waitListView.num,
              waitListView.handles));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendMemBufferMap(
    ur_mem_handle_t hMem, bool blockingMap, ur_map_flags_t mapFlags,
    size_t offset, size_t size, wait_list_view &waitListView,
    ur_event_handle_t phEvent, void **ppRetMap) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemBufferMap");

  auto hBuffer = hMem->getBuffer();

  std::scoped_lock<ur_shared_mutex> lock(hBuffer->getMutex());

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_BUFFER_MAP);

  if (waitListView) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (getZeCommandList(), waitListView.num, waitListView.handles));
    waitListView.clear();
  }

  auto pDst = ur_cast<char *>(hBuffer->mapHostPtr(
      mapFlags, offset, size, zeCommandList.get(), waitListView));
  *ppRetMap = pDst;

  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (getZeCommandList(), zeSignalEvent));
  }

  if (blockingMap) {
    ZE2UR_CALL(zeCommandListHostSynchronize, (getZeCommandList(), UINT64_MAX));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t
ur_command_list_manager::appendMemUnmap(ur_mem_handle_t hMem, void *pMappedPtr,
                                        wait_list_view &waitListView,
                                        ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendMemUnmap");

  auto hBuffer = hMem->getBuffer();

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_UNMAP);

  // TODO: currently unmapHostPtr deallocates memory immediately,
  // since the memory might be used by the user, we need to make sure
  // all dependencies are completed.
  if (waitListView) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (getZeCommandList(), waitListView.num, waitListView.handles));
    waitListView.clear();
  }

  hBuffer->unmapHostPtr(pMappedPtr, zeCommandList.get(), waitListView);
  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (getZeCommandList(), zeSignalEvent));
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendUSMFill2D(
    void * /*pMem*/, size_t /*pitch*/, size_t /*patternSize*/,
    const void * /*pPattern*/, size_t /*width*/, size_t /*height*/,
    wait_list_view & /* waitListView */, ur_event_handle_t /*phEvent*/) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

static void *getGlobalPointerFromModule(ze_module_handle_t hModule,
                                        size_t offset, size_t count,
                                        const char *name) {
  // Find global variable pointer
  size_t globalVarSize = 0;
  void *globalVarPtr = nullptr;
  ZE2UR_CALL_THROWS(zeModuleGetGlobalPointer,
                    (hModule, name, &globalVarSize, &globalVarPtr));
  if (globalVarSize < offset + count) {
    UR_DFAILURE("Write device global variable is out of range");
    setErrorMessage("Write device global variable is out of range.",
                    UR_RESULT_ERROR_INVALID_VALUE,
                    static_cast<int32_t>(ZE_RESULT_ERROR_INVALID_ARGUMENT));
    throw UR_RESULT_ERROR_ADAPTER_SPECIFIC;
  }
  return globalVarPtr;
}

ur_result_t ur_command_list_manager::appendDeviceGlobalVariableWrite(
    ur_program_handle_t hProgram, const char *name, bool blockingWrite,
    size_t count, size_t offset, const void *pSrc, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_command_list_manager::appendDeviceGlobalVariableWrite");

  // TODO: make getZeModuleHandle thread-safe
  ze_module_handle_t zeModule =
      hProgram->getZeModuleHandle(this->hDevice.get()->ZeDevice);

  // Find global variable pointer
  auto globalVarPtr = getGlobalPointerFromModule(zeModule, offset, count, name);

  // Locking is done inside appendUSMMemcpy
  return appendUSMMemcpy(blockingWrite, ur_cast<char *>(globalVarPtr) + offset,
                         pSrc, count, waitListView, phEvent);
}

ur_result_t ur_command_list_manager::appendDeviceGlobalVariableRead(
    ur_program_handle_t hProgram, const char *name, bool blockingRead,
    size_t count, size_t offset, void *pDst, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_command_list_manager::appendDeviceGlobalVariableRead");

  // TODO: make getZeModuleHandle thread-safe
  ze_module_handle_t zeModule =
      hProgram->getZeModuleHandle(this->hDevice.get()->ZeDevice);

  // Find global variable pointer
  auto globalVarPtr = getGlobalPointerFromModule(zeModule, offset, count, name);

  // Locking is done inside appendUSMMemcpy
  return appendUSMMemcpy(blockingRead, pDst,
                         ur_cast<char *>(globalVarPtr) + offset, count,
                         waitListView, phEvent);
}

ur_result_t ur_command_list_manager::appendReadHostPipe(
    ur_program_handle_t /*hProgram*/, const char * /*pipe_symbol*/,
    bool /*blocking*/, void * /*pDst*/, size_t /*size*/,
    wait_list_view & /* waitListView */, ur_event_handle_t /*phEvent*/) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

ur_result_t ur_command_list_manager::appendWriteHostPipe(
    ur_program_handle_t /*hProgram*/, const char * /*pipe_symbol*/,
    bool /*blocking*/, void * /*pSrc*/, size_t /*size*/,
    wait_list_view & /* waitListView */, ur_event_handle_t /*phEvent*/) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

ur_result_t ur_command_list_manager::appendUSMAllocHelper(
    ur_queue_t_ *Queue, ur_usm_pool_handle_t pPool, const size_t size,
    const ur_exp_async_usm_alloc_properties_t *, wait_list_view &waitListView,
    void **ppMem, ur_event_handle_t phEvent, ur_usm_type_t type) {
  auto hContextInternal = hContext.get();
  if (!pPool) {
    pPool = hContextInternal->getAsyncPool();
  }

  auto device = (type == UR_USM_TYPE_HOST) ? nullptr : hDevice.get();

  ur_event_handle_t originAllocEvent = nullptr;
  auto asyncAlloc = pPool->allocateEnqueued(
      hContextInternal, Queue, Queue->isInOrder(), device, type, size);
  if (!asyncAlloc) {
    auto Ret =
        pPool->allocate(hContextInternal, device, nullptr, type, size, ppMem);
    if (Ret) {
      return Ret;
    }
  } else {
    std::tie(*ppMem, originAllocEvent) = *asyncAlloc;
  }

  if (originAllocEvent) {
    waitListView.addEvent(originAllocEvent);
  }

  ur_command_t commandType = UR_COMMAND_FORCE_UINT32;
  switch (type) {
  case UR_USM_TYPE_HOST:
    commandType = UR_COMMAND_ENQUEUE_USM_HOST_ALLOC_EXP;
    break;
  case UR_USM_TYPE_DEVICE:
    commandType = UR_COMMAND_ENQUEUE_USM_DEVICE_ALLOC_EXP;
    break;
  case UR_USM_TYPE_SHARED:
    commandType = UR_COMMAND_ENQUEUE_USM_SHARED_ALLOC_EXP;
    break;
  default:
    UR_FFAILURE("enqueueUSMAllocHelper: unsupported USM type:" << type);
  }

  auto zeSignalEvent = getSignalEvent(phEvent, commandType);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  if (numWaitEvents > 0) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (getZeCommandList(), numWaitEvents, pWaitEvents));
  }
  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (getZeCommandList(), zeSignalEvent));
  }
  if (originAllocEvent) {
    originAllocEvent->release();
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendUSMFreeExp(
    ur_queue_t_ *Queue, ur_usm_pool_handle_t, void *pMem,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendUSMFreeExp");
  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_ENQUEUE_USM_FREE_EXP);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  umf_memory_pool_handle_t hPool = nullptr;
  auto umfRet = umfPoolByPtr(pMem, &hPool);
  if (umfRet != UMF_RESULT_SUCCESS || !hPool) {
    return UR_RESULT_ERROR_INVALID_MEM_OBJECT;
  }

  v2::UsmPool *usmPool = nullptr;
  umfRet = umfPoolGetTag(hPool, (void **)&usmPool);
  if (umfRet != UMF_RESULT_SUCCESS || !usmPool) {
    // This should never happen
    UR_LOG(ERR, "enqueueUSMFreeExp: invalid pool tag");
    return UR_RESULT_ERROR_UNKNOWN;
  }

  size_t size = 0;
  if (usmPool->isProxy) {
    // Proxy pools (used when USM pooling is disabled) do not track allocation
    // sizes, so query the size from the driver instead. Otherwise the
    // allocation would be inserted into the async pool with size 0 and never
    // be reused. zeMemGetAddressRange returns the size of the whole
    // allocation, which is correct here because a USM free must be given the
    // base pointer of an allocation.
    ZE2UR_CALL(zeMemGetAddressRange,
               (hContext->getZeHandle(), pMem, nullptr, &size));
  } else {
    umfRet = umfPoolMallocUsableSize(hPool, pMem, &size);
    if (umfRet != UMF_RESULT_SUCCESS) {
      UR_LOG(ERR, "enqueueUSMFreeExp: failed to retrieve usable malloc size");
      return UR_RESULT_ERROR_UNKNOWN;
    }
  }

  if (numWaitEvents > 0) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (getZeCommandList(), numWaitEvents, pWaitEvents));
  }

  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (getZeCommandList(), zeSignalEvent));
  }

  // If event is specified, it's also going to be inserted
  // into the async pool, so it needs to be retained.
  if (phEvent) {
    phEvent->retain();
  }

  // Insert must be done after the signal event is appended.
  usmPool->asyncPool.insert(pMem, size, v2_cast(phEvent), Queue);

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::bindlessImagesImageCopyExp(
    const void *pSrc, void *pDst, const ur_image_desc_t *pSrcImageDesc,
    const ur_image_desc_t *pDstImageDesc,
    const ur_image_format_t *pSrcImageFormat,
    const ur_image_format_t *pDstImageFormat,
    ur_exp_image_copy_region_t *pCopyRegion,
    ur_exp_image_copy_flags_t imageCopyFlags,
    ur_exp_image_copy_input_types_t imageCopyInputTypes,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_MEM_IMAGE_COPY);

  return bindlessImagesHandleCopyFlags(
      pSrc, pDst, pSrcImageDesc, pDstImageDesc, pSrcImageFormat,
      pDstImageFormat, pCopyRegion, imageCopyFlags, imageCopyInputTypes,
      getZeCommandList(), zeSignalEvent, waitListView.num,
      waitListView.handles);
}

ur_result_t ur_command_list_manager::bindlessImagesWaitExternalSemaphoreExp(
    ur_exp_external_semaphore_handle_t hSemaphore, bool hasWaitValue,
    uint64_t waitValue, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  auto hPlatform = hContext.get()->getPlatform();
  if (hPlatform->ZeExternalSemaphoreExt.Supported == false) {
    UR_LOG_LEGACY(ERR,
                  logger::LegacyMessage("[UR][L0] {} function not supported!"),
                  "{} function not supported!", __FUNCTION__);
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  auto zeSignalEvent =
      getSignalEvent(phEvent, UR_COMMAND_EXTERNAL_SEMAPHORE_WAIT_EXP);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  ze_external_semaphore_wait_params_ext_t waitParams = {
      ZE_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_WAIT_PARAMS_EXT, nullptr, 0};
  waitParams.value = hasWaitValue ? waitValue : 0;
  ze_external_semaphore_ext_handle_t hExtSemaphore =
      reinterpret_cast<ze_external_semaphore_ext_handle_t>(hSemaphore);
  ZE2UR_CALL(hPlatform->ZeExternalSemaphoreExt
                 .zexCommandListAppendWaitExternalSemaphoresExp,
             (zeCommandList.get(), 1, &hExtSemaphore, &waitParams,
              zeSignalEvent, numWaitEvents, pWaitEvents));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::bindlessImagesSignalExternalSemaphoreExp(
    ur_exp_external_semaphore_handle_t hSemaphore, bool hasSignalValue,
    uint64_t signalValue, wait_list_view &waitListView,
    ur_event_handle_t phEvent) {
  auto hPlatform = hContext.get()->getPlatform();
  if (hPlatform->ZeExternalSemaphoreExt.Supported == false) {
    UR_LOG_LEGACY(ERR,
                  logger::LegacyMessage("[UR][L0] {} function not supported!"),
                  "{} function not supported!", __FUNCTION__);
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  auto zeSignalEvent =
      getSignalEvent(phEvent, UR_COMMAND_EXTERNAL_SEMAPHORE_SIGNAL_EXP);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  ze_external_semaphore_signal_params_ext_t signalParams = {
      ZE_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_EXT, nullptr, 0};
  signalParams.value = hasSignalValue ? signalValue : 0;
  ze_external_semaphore_ext_handle_t hExtSemaphore =
      reinterpret_cast<ze_external_semaphore_ext_handle_t>(hSemaphore);

  ZE2UR_CALL(hPlatform->ZeExternalSemaphoreExt
                 .zexCommandListAppendSignalExternalSemaphoresExp,
             (zeCommandList.get(), 1, &hExtSemaphore, &signalParams,
              zeSignalEvent, numWaitEvents, pWaitEvents));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendNativeCommandExp(
    ur_exp_enqueue_native_command_function_t, void *, uint32_t,
    const ur_mem_handle_t *, const ur_exp_enqueue_native_command_properties_t *,
    wait_list_view &, ur_event_handle_t) {
  UR_LOG_LEGACY(
      ERR, logger::LegacyMessage("[UR][L0_v2] {} function not implemented!"),
      "{} function not implemented!", __FUNCTION__);

  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

void ur_command_list_manager::recordSubmittedKernel(
    ur_kernel_handle_t hKernel) {
  // Query after the append: appending work that depends on a capturing event
  // makes this list join (fork from) that capture. The driver is asked on
  // every launch because a capture can also be started on the native command
  // list, bypassing UR, so UR cannot tell on its own that none is active.
  if (tracksGraphCapture()) {
    auto ZeResult = hContext.get()->queryGraphCaptureState(getZeCommandList());
    if (ZeResult != ZE_RESULT_QUERY_FALSE) {
      // The kernel belongs to the graph being recorded. If the query failed,
      // keep it alive conservatively: it is either handed to the next graph
      // whose capture ends or released when this list is finished.
      if (ZeResult != ZE_RESULT_QUERY_TRUE)
        UR_LOG(WARN,
               "Graph capture query failed after kernel append ({}); "
               "retaining the kernel for a possible graph",
               ZeResult);
      capturedKernelCount =
          hContext.get()->retainCapturedKernel(getZeCommandList(), hKernel);
      return;
    }
  }

  auto [_, inserted] = submittedKernels.insert(hKernel);
  if (inserted) {
    hKernel->RefCount.retain();
  }
}

ze_command_list_handle_t ur_command_list_manager::getZeCommandList() {
  return zeCommandList.get();
}

ur_result_t
ur_command_list_manager::appendEventsWait(wait_list_view &waitListView,
                                          ur_event_handle_t phEvent,
                                          bool graphExternal) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendEventsWait");

  auto zeSignalEvent = getSignalEvent(phEvent, UR_COMMAND_EVENTS_WAIT);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  if (graphExternal) {
    // Applies to the events of these two appends only.
    ZeStruct<ze_event_ext_flags_desc_t> graphExternalDesc;
    graphExternalDesc.flags = ZE_EVENT_EXT_FLAG_APPEND_GRAPH_EXTERNAL;

    if (numWaitEvents > 0) {
      ZE2UR_CALL(zeCommandListAppendWaitOnEventsWithParameters,
                 (zeCommandList.get(), &graphExternalDesc, numWaitEvents,
                  pWaitEvents));
    }

    if (zeSignalEvent) {
      ZE2UR_CALL(zeCommandListAppendSignalEventWithParameters,
                 (zeCommandList.get(), &graphExternalDesc, zeSignalEvent));
    }

    return UR_RESULT_SUCCESS;
  }

  if (numWaitEvents > 0) {
    ZE2UR_CALL(zeCommandListAppendWaitOnEvents,
               (zeCommandList.get(), numWaitEvents, pWaitEvents));
  }

  if (zeSignalEvent) {
    ZE2UR_CALL(zeCommandListAppendSignalEvent,
               (zeCommandList.get(), zeSignalEvent));
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendEventsWaitWithBarrier(
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY("ur_command_list_manager::appendEventsWaitWithBarrier");

  auto zeSignalEvent =
      getSignalEvent(phEvent, UR_COMMAND_EVENTS_WAIT_WITH_BARRIER);
  auto [pWaitEvents, numWaitEvents, _] = waitListView;

  ZE2UR_CALL(zeCommandListAppendBarrier,
             (zeCommandList.get(), zeSignalEvent, numWaitEvents, pWaitEvents));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::releaseSubmittedKernels() {
  if (tracksGraphCapture())
    capturedKernelCount = hContext.get()->releaseCapturedKernels(
        getZeCommandList(), false /* listDestroyed */);

  // Free deferred kernels. Release all of them even if one fails, so that
  // none is released twice by a later call.
  ur_result_t result = UR_RESULT_SUCCESS;
  for (auto &hKernel : submittedKernels) {
    ur_result_t releaseResult;
    try {
      releaseResult = hKernel->release();
    } catch (...) {
      releaseResult = exceptionToResult(std::current_exception());
    }
    if (releaseResult != UR_RESULT_SUCCESS && result == UR_RESULT_SUCCESS)
      result = releaseResult;
  }
  submittedKernels.clear();
  return result;
}

ur_result_t ur_command_list_manager::releaseSubmittedKernelsOnLimit() {
  // Kernels the context keeps for this list after its capture (e.g. as a
  // possible fork) count too: they are released by the same reclamation.
  if (submittedKernels.size() + capturedKernelCount < maxSubmittedKernels)
    return UR_RESULT_SUCCESS;

  // Reclamation is opportunistic: if the list is capturing or still busy, keep
  // the kernels and retry on the next launch. Do not wait here; the list may
  // depend on work (host tasks, external semaphores, user events) that needs
  // the caller's queue lock to make progress. Synchronizing a capturing list
  // does not wait for the work submitted before the capture, so reclaim only
  // if the list is known not to be capturing (a failed query counts as
  // capturing).
  if (tracksGraphCapture() && hContext.get()->queryGraphCaptureState(
                                  getZeCommandList()) != ZE_RESULT_QUERY_FALSE)
    return UR_RESULT_SUCCESS;
  if (ZE_CALL_NOCHECK(zeCommandListHostSynchronize, (getZeCommandList(), 0)) !=
      ZE_RESULT_SUCCESS)
    return UR_RESULT_SUCCESS;

  // The kernels belong to earlier launches; failing to release one must not
  // fail the launch that triggered the reclamation.
  ur_result_t result = releaseSubmittedKernels();
  if (result != UR_RESULT_SUCCESS)
    UR_LOG(WARN, "Failed to release submitted kernels at the limit: {}",
           result);
  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendKernelLaunchWithArgsExpOld(
    ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, uint32_t numArgs,
    const ur_exp_kernel_arg_properties_t *pArgs,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  {
    std::scoped_lock<ur_shared_mutex> guard(hKernel->Mutex);
    ur_device_handle_t hRawDevice = this->hDevice.get();
    for (uint32_t argIndex = 0; argIndex < numArgs; argIndex++) {
      switch (pArgs[argIndex].type) {
      case UR_EXP_KERNEL_ARG_TYPE_LOCAL:
        UR_CALL(hKernel->setArgValue(hRawDevice, pArgs[argIndex].index,
                                     pArgs[argIndex].size, nullptr, nullptr));
        break;
      case UR_EXP_KERNEL_ARG_TYPE_VALUE:
        UR_CALL(hKernel->setArgValue(hRawDevice, pArgs[argIndex].index,
                                     pArgs[argIndex].size, nullptr,
                                     pArgs[argIndex].value.value));
        break;
      case UR_EXP_KERNEL_ARG_TYPE_POINTER:
        UR_CALL(hKernel->setArgPointer(hRawDevice, pArgs[argIndex].index,
                                       nullptr, pArgs[argIndex].value.pointer));
        break;
      case UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ:
        // TODO: import helper for converting ur flags to internal equivalent
        UR_CALL(hKernel->addPendingMemoryAllocation(
            {v2_cast(pArgs[argIndex].value.memObjTuple.hMem),
             ur_mem_buffer_t::device_access_mode_t::read_write,
             pArgs[argIndex].index}));
        break;
      case UR_EXP_KERNEL_ARG_TYPE_SAMPLER: {
        UR_CALL(hKernel->setArgValue(
            hRawDevice, argIndex, sizeof(void *), nullptr,
            &ur::level_zero::common_cast(pArgs[argIndex].value.sampler)
                 ->ZeSampler));
        break;
      }
      default:
        return UR_RESULT_ERROR_INVALID_ENUMERATION;
      }
    }
  }

  UR_CALL(appendKernelLaunch(hKernel, workDim, pGlobalWorkOffset,
                             pGlobalWorkSize, pLocalWorkSize, launchPropList,
                             waitListView, phEvent));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendKernelLaunchWithArgsExpNew(
    ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, uint32_t numArgs,
    const ur_exp_kernel_arg_properties_t *pArgs,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {

  ur_result_t checkResult = kernelLaunchChecks(hKernel, workDim);
  if (checkResult != UR_RESULT_SUCCESS) {
    return checkResult;
  }

  if (numArgs != hKernel->getCommonProperties().numKernelArgs) {
    setErrorMessage("Wrong number of kernel arguments",
                    UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX,
                    static_cast<int32_t>(ZE_RESULT_ERROR_INVALID_ARGUMENT));
    return UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX;
  }

  // It is needed in case of UR_KERNEL_LAUNCH_PROPERTY_ID_COOPERATIVE
  // to launch the cooperative kernel.
  ZeStruct<ze_command_list_append_launch_kernel_param_cooperative_desc_t>
      cooperativeDesc;
  cooperativeDesc.isCooperative = static_cast<ze_bool_t>(true);
  void *pNext = nullptr;
  bool cooperativeKernelLaunchRequested = false;

  ur_kernel_launch_ext_properties_t *_launchPropList =
      const_cast<ur_kernel_launch_ext_properties_t *>(launchPropList);
  if (_launchPropList &&
      _launchPropList->flags & UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    cooperativeKernelLaunchRequested = true;
    pNext = &cooperativeDesc;
  }

  if (_launchPropList &&
      _launchPropList->flags & ~UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    // We don't support any other flags.
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  while (_launchPropList != nullptr) {
    if (_launchPropList->stype !=
        as_stype<ur_kernel_launch_ext_properties_t>()) {
      // We don't support any other properties.
      return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
    }
    _launchPropList = static_cast<ur_kernel_launch_ext_properties_t *>(
        _launchPropList->pNext);
  }

  ze_kernel_handle_t hZeKernel = hKernel->getZeHandle(hDevice.get());

  std::scoped_lock<ur_shared_mutex> Lock(hKernel->Mutex);

  // kernelMemObj contains kernel memory objects that
  // UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ kernelArgs pointers point to
  hKernel->kernelMemObj.resize(numArgs, 0);
  hKernel->kernelArgs.resize(numArgs, 0);

  for (uint32_t argIndex = 0; argIndex < numArgs; argIndex++) {
    if (pArgs[argIndex].index != argIndex) {
      setErrorMessage("Missing kernel argument",
                      UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX,
                      static_cast<int32_t>(ZE_RESULT_ERROR_INVALID_ARGUMENT));
      return UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX;
    }

    switch (pArgs[argIndex].type) {
    case UR_EXP_KERNEL_ARG_TYPE_LOCAL:
      hKernel->kernelArgs[argIndex] =
          reinterpret_cast<void *>(const_cast<size_t *>(&pArgs[argIndex].size));
      break;
    case UR_EXP_KERNEL_ARG_TYPE_VALUE:
      hKernel->kernelArgs[argIndex] =
          const_cast<void *>(pArgs[argIndex].value.value);
      break;
    case UR_EXP_KERNEL_ARG_TYPE_POINTER:
      hKernel->kernelArgs[argIndex] = reinterpret_cast<void *>(
          const_cast<void **>(&pArgs[argIndex].value.pointer));
      break;
    case UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ:
      // compute zePtr for the given memory handle and store it in
      // hKernel->kernelMemObj[argIndex]
      UR_CALL(hKernel->computeZePtr(
          v2_cast(pArgs[argIndex].value.memObjTuple.hMem), hDevice.get(),
          ur_mem_buffer_t::device_access_mode_t::read_write, getZeCommandList(),
          waitListView, &hKernel->kernelMemObj[argIndex]));
      hKernel->kernelArgs[argIndex] = &hKernel->kernelMemObj[argIndex];
      break;
    case UR_EXP_KERNEL_ARG_TYPE_SAMPLER:
      hKernel->kernelArgs[argIndex] =
          &ur::level_zero::common_cast(pArgs[argIndex].value.sampler)
               ->ZeSampler;
      break;
    default:
      return UR_RESULT_ERROR_INVALID_ENUMERATION;
    }
  }

  return appendKernelLaunchLocked(
      hKernel, hZeKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize,
      pLocalWorkSize, waitListView, phEvent, cooperativeKernelLaunchRequested,
      true /* callWithArgs */, pNext);
}

ur_result_t ur_command_list_manager::appendKernelLaunchWithArgsExp(
    ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, uint32_t numArgs,
    const ur_exp_kernel_arg_properties_t *pArgs,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {
  TRACK_SCOPE_LATENCY(
      "ur_queue_immediate_in_order_t::enqueueKernelLaunchWithArgsExp");

  bool cooperativeKernelLaunchRequested = false;

  ur_kernel_launch_ext_properties_t *_launchPropList =
      const_cast<ur_kernel_launch_ext_properties_t *>(launchPropList);

  if (_launchPropList &&
      _launchPropList->flags & UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    cooperativeKernelLaunchRequested = true;
  }

  ur_platform_handle_t hPlatform = hContext.get()->getPlatform();
  bool KernelWithArgsSupported =
      hPlatform->ZeCommandListAppendLaunchKernelWithArgumentsExt.Supported;
  bool CooperativeCompatible =
      hPlatform->ZeCommandListAppendLaunchKernelWithArgumentsExt
          .DriverSupportsCooperativeKernelLaunchWithArgs;
  bool DisableZeLaunchKernelWithArgs =
      hPlatform->ZeCommandListAppendLaunchKernelWithArgumentsExt
          .DisableZeLaunchKernelWithArgs;
  bool RunNewPath =
      !DisableZeLaunchKernelWithArgs && KernelWithArgsSupported &&
      (!cooperativeKernelLaunchRequested ||
       (cooperativeKernelLaunchRequested && CooperativeCompatible));
  if (RunNewPath) {
    return appendKernelLaunchWithArgsExpNew(
        hKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize, pLocalWorkSize,
        numArgs, pArgs, launchPropList, waitListView, phEvent);
  } else {
    // We cannot pass cooperativeKernelLaunchRequested to
    // appendKernelLaunchWithArgsExpOld() because appendKernelLaunch() must
    // check it on its own since it is called from other kernel launch paths.
    return appendKernelLaunchWithArgsExpOld(
        hKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize, pLocalWorkSize,
        numArgs, pArgs, launchPropList, waitListView, phEvent);
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::beginGraphCapture() {
  auto hContextInternal = hContext.get();
  if (!checkGraphExtensionSupport(hContextInternal)) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  if (!hContextInternal->getPlatform()
           ->ZeGraphExt.zeCommandListBeginGraphCaptureExp) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  ZE2UR_CALL(hContextInternal->getPlatform()
                 ->ZeGraphExt.zeCommandListBeginGraphCaptureExp,
             (getZeCommandList(), nullptr));

  return UR_RESULT_SUCCESS;
}

ur_result_t
ur_command_list_manager::beginCaptureIntoGraph(ur_exp_graph_handle_t hGraph) {
  auto hContextInternal = hContext.get();
  if (!checkGraphExtensionSupport(hContextInternal)) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  if (!hContextInternal->getPlatform()
           ->ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  ZE2UR_CALL(hContextInternal->getPlatform()
                 ->ZeGraphExt.zeCommandListBeginCaptureIntoGraphExp,
             (getZeCommandList(), hGraph->getZeHandle(), nullptr));

  return UR_RESULT_SUCCESS;
}

ur_result_t
ur_command_list_manager::endGraphCapture(ur_exp_graph_handle_t *phGraph) {
  auto hContextInternal = hContext.get();
  if (!checkGraphExtensionSupport(hContextInternal)) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  if (!hContextInternal->getPlatform()->ZeGraphExt.hasEndGraphCapture()) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  // Hold GraphMapMutex from ending the capture until the captured kernels are
  // transferred to the graph, see appendKernelLaunchLocked.
  std::scoped_lock<ur_shared_mutex> lock(hContextInternal->GraphMapMutex);
  ze_graph_handle_t zeGraph = nullptr;
  ze_result_t ZeResult =
      ZE_CALL_NOCHECK(hContext.get()->getPlatform()->ZeGraphExt.endGraphCapture,
                      (getZeCommandList(), nullptr, &zeGraph));
  // With unjoined forks the driver still ends the capture and hands back the
  // (invalid) recorded graph. Wrap it so the caller can destroy it instead of
  // leaking the native handle.
  const bool endedWithUnjoinedForks =
      ZeResult == ZE_RESULT_ERROR_GRAPH_UNJOINED_FORKS && zeGraph != nullptr;
  if (ZeResult != ZE_RESULT_SUCCESS && !endedWithUnjoinedForks) {
    // No graph to hand the kernels to. If the capture is over anyway, no
    // graph can need them; otherwise they stay for a later capture end.
    capturedKernelCount = hContextInternal->releaseCapturedKernelsLocked(
        getZeCommandList(), false /* listDestroyed */);
    return ze2urResult(ZeResult);
  }

  auto hUrGraph = hContextInternal->getGraphFromZeHandle(zeGraph);
  if (!hUrGraph) {
    hUrGraph = new ur_exp_graph_handle_t_(hContextInternal, zeGraph);
    hContextInternal->registerGraph(zeGraph, hUrGraph);
  }
  hContextInternal->transferCapturedKernels(hUrGraph, getZeCommandList());
  *phGraph = hUrGraph;

  return ze2urResult(ZeResult);
}

ur_result_t
ur_command_list_manager::appendGraph(ur_exp_executable_graph_handle_t hGraph,
                                     wait_list_view &waitListView,
                                     ur_event_handle_t hEvent) {
  auto hContextInternal = hContext.get();
  if (!checkGraphExtensionSupport(hContextInternal)) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  if (!hContextInternal->getPlatform()
           ->ZeGraphExt.zeCommandListAppendGraphExp) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  auto zeSignalEvent = getSignalEvent(hEvent, UR_COMMAND_ENQUEUE_GRAPH_EXP);
  ZE2UR_CALL(
      hContextInternal->getPlatform()->ZeGraphExt.zeCommandListAppendGraphExp,
      (getZeCommandList(), hGraph->getZeHandle(), nullptr, zeSignalEvent,
       waitListView.num, waitListView.handles));

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::queryGraphCaptureActive(bool *pResult) {
  auto hContextInternal = hContext.get();
  if (!checkGraphExtensionSupport(hContextInternal)) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  auto &ZeGraphExt = hContext.get()->getPlatform()->ZeGraphExt;
  if (!ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  ze_result_t ZeResult = ZeGraphExt.normalizeGraphQueryResult(ZE_CALL_NOCHECK(
      ZeGraphExt.zeCommandListIsGraphCaptureEnabledExp, (getZeCommandList())));

  *pResult = (ZeResult == ZE_RESULT_QUERY_TRUE);

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::getGraph(ur_exp_graph_handle_t *phGraph) {
  auto hContextInternal = hContext.get();
  auto zeGetGraph =
      hContextInternal->getPlatform()->ZeGraphExt.zeCommandListGetGraphExp;
  if (!checkGraphExtensionSupport(hContextInternal) || !zeGetGraph) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  ze_graph_handle_t hZeGraph = nullptr;
  ze_result_t ZeResult =
      ZE_CALL_NOCHECK(zeGetGraph, (getZeCommandList(), &hZeGraph));
  if (ZeResult != ZE_RESULT_SUCCESS || !hZeGraph) {
    *phGraph = nullptr;
    return UR_RESULT_ERROR_INVALID_OPERATION;
  }

  {
    std::scoped_lock<ur_shared_mutex> lock(hContextInternal->GraphMapMutex);
    auto hUrGraph = hContextInternal->getGraphFromZeHandle(hZeGraph);
    if (!hUrGraph) {
      hUrGraph = new ur_exp_graph_handle_t_(hContextInternal, hZeGraph);
      hContextInternal->registerGraph(hZeGraph, hUrGraph);
    }

    *phGraph = hUrGraph;
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t ur_command_list_manager::appendHostTaskExp(
    ur_exp_host_task_function_t pfnHostTask, void *data,
    const ur_exp_host_task_properties_t *pProperties,
    wait_list_view &waitListView, ur_event_handle_t phEvent) {

  ur_platform_handle_t hPlatform = hContext.get()->getPlatform();

  if (!hPlatform->ZeHostTaskExt.Supported) {
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }

  ZE2UR_CALL(hPlatform->ZeHostTaskExt.zeCommandListAppendHostFunction,
             (getZeCommandList(),
              reinterpret_cast<ze_host_function_callback_t>(pfnHostTask), data,
              const_cast<void *>(reinterpret_cast<const void *>(pProperties)),
              getSignalEvent(phEvent, UR_COMMAND_HOST_TASK_EXP),
              waitListView.num, waitListView.handles));

  return UR_RESULT_SUCCESS;
}
} // namespace ur::level_zero::v2
