//===------- queue_immediate_out_of_order.hpp - Level Zero Adapter --------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include "../common.hpp"
#include "../common/device.hpp"
#include "common/ur_ref_count.hpp"

#include "context.hpp"
#include "event.hpp"
#include "event_pool_cache.hpp"
#include "queue_api.hpp"

#include "command_list_manager.hpp"
#include "ur/ur.hpp"

#include <atomic>
#include <mutex>

namespace ur::level_zero::v2 {

struct ur_queue_immediate_out_of_order_t : ur_object_t, ur_queue_t_ {
private:
  // Number of command lists was chosen experimentally as a compromise
  // between number of allowed concurrent launches and overhead of
  // iterating over the command lists to synchronize them.
  // This might need to be changed for future hardware.
  static constexpr size_t numCommandLists = 4;

  // The out of order queue always uses just the first command list manager
  // to capture commands when the graph capture is active.
  static constexpr uint32_t captureCmdListManagerIdx = 0;

  ur_context_handle_t hContext;
  ur_device_handle_t hDevice;

  v2::raii::cache_borrowed_event_pool eventPool;

  std::atomic<uint32_t> commandListIndex = 0;
  std::array<ur_command_list_manager, numCommandLists> commandListManagers;
  std::array<ur_mutex, numCommandLists> commandListMutexes;
  ur_mutex submissionMutex;

  ur_queue_flags_t flags;

  std::array<ur_event_handle_t, numCommandLists> barrierEvents;

  struct locked_command_list {
    ur_command_list_manager *manager;
    size_t index;
    std::unique_lock<ur_mutex> listLock;
    std::unique_lock<ur_mutex> submissionLock;

    ur_command_list_manager *operator->() { return manager; }
  };

  struct locked_command_lists {
    std::array<ur_command_list_manager, numCommandLists> *managers;
    std::array<std::unique_lock<ur_mutex>, numCommandLists> listLocks;
    std::unique_lock<ur_mutex> submissionLock;

    ur_command_list_manager &operator[](size_t index) {
      return (*managers)[index];
    }
  };

  locked_command_lists lockAllCommandLists();

  bool needsCaptureList(const ur_event_handle_t *phWaitEvents,
                        uint32_t numWaitEvents) {
    bool captureActive = false;
    auto result =
        commandListManagers[captureCmdListManagerIdx].queryGraphCaptureActive(
            &captureActive);
    if (result != UR_RESULT_ERROR_UNSUPPORTED_FEATURE) {
      UR_CALL_THROWS(result);
      if (captureActive) {
        return true;
      }

      // Use event provenance rather than locking the producer, which may be
      // synchronizing while waiting for work submitted here.
      for (uint32_t i = 0; i < numWaitEvents; i++) {
        if (phWaitEvents[i]->mayCarryGraphCapture()) {
          return true;
        }
      }
    }

    return false;
  }

  locked_command_list lockCommandList(size_t index) {
    std::unique_lock listLock(commandListMutexes[index]);
    std::unique_lock submissionLock(submissionMutex);
    return {&commandListManagers[index], index, std::move(listLock),
            std::move(submissionLock)};
  }

  locked_command_list
  getNextCommandList(const ur_event_handle_t *phWaitEvents = nullptr,
                     uint32_t numWaitEvents = 0) {
    std::unique_lock submissionLock(submissionMutex);
    size_t index =
        needsCaptureList(phWaitEvents, numWaitEvents)
            ? captureCmdListManagerIdx
            : commandListIndex.fetch_add(1, std::memory_order_relaxed) %
                  numCommandLists;
    std::unique_lock listLock(commandListMutexes[index], std::try_to_lock);
    if (!listLock.owns_lock()) {
      // Never wait for a list while preventing submissions to the other lists.
      submissionLock.unlock();
      listLock.lock();
      submissionLock.lock();
      if (index != captureCmdListManagerIdx &&
          needsCaptureList(phWaitEvents, numWaitEvents)) {
        submissionLock.unlock();
        listLock.unlock();
        return lockCommandList(captureCmdListManagerIdx);
      }
    }
    return {&commandListManagers[index], index, std::move(listLock),
            std::move(submissionLock)};
  }

  ur_result_t prepareForKernelLaunch(locked_command_list &commandList,
                                     const ur_event_handle_t *phWaitEvents,
                                     uint32_t numWaitEvents) {
    while (commandList->hasReachedKernelLimit()) {
      // Keep the selected list protected, but allow another list to submit the
      // work needed to unblock its synchronization.
      commandList.submissionLock.unlock();
      auto result = commandList->releaseSubmittedKernelsOnLimit();
      commandList.submissionLock.lock();
      UR_CALL(result);
      if (commandList.index == captureCmdListManagerIdx ||
          !needsCaptureList(phWaitEvents, numWaitEvents))
        break;

      // Capture may have started while synchronization released the queue lock.
      commandList.submissionLock.unlock();
      commandList.listLock.unlock();
      commandList = lockCommandList(captureCmdListManagerIdx);
    }
    return UR_RESULT_SUCCESS;
  }

public:
  ur_queue_immediate_out_of_order_t(ur_context_handle_t, ur_device_handle_t,
                                    uint32_t ordinal,
                                    ze_command_queue_priority_t priority,
                                    std::optional<int32_t> index,
                                    std::optional<int32_t> priorityLevel,
                                    event_flags_t eventFlags,
                                    ur_queue_flags_t flags);

  ~ur_queue_immediate_out_of_order_t();

  ur_result_t queueGetInfo(ur_queue_info_t propName, size_t propSize,
                           void *pPropValue, size_t *pPropSizeRet) override;
  ur_result_t queueGetNativeHandle(ur_queue_native_desc_t *pDesc,
                                   ur_native_handle_t *phNativeQueue) override;
  ur_result_t queueFinish() override;
  ur_result_t queueFlush() override;
  ur_result_t
  enqueueEventsWaitWithBarrier(uint32_t numEventsInWaitList,
                               const ur_event_handle_t *phEventWaitList,
                               ur_event_handle_t *phEvent) override;

  ur_result_t enqueueEventsWait(uint32_t numEventsInWaitList,
                                const ur_event_handle_t *phEventWaitList,
                                ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendEventsWait(
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t
  enqueueEventsWaitWithBarrierExt(const ur_exp_enqueue_ext_properties_t *,
                                  uint32_t numEventsInWaitList,
                                  const ur_event_handle_t *phEventWaitList,
                                  ur_event_handle_t *phEvent) override;

  ur_result_t enqueueMemBufferRead(ur_mem_handle_t hBuffer, bool blockingRead,
                                   size_t offset, size_t size, void *pDst,
                                   uint32_t numEventsInWaitList,
                                   const ur_event_handle_t *phEventWaitList,
                                   ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferRead(
        hBuffer, blockingRead, offset, size, pDst, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferWrite(ur_mem_handle_t hBuffer, bool blockingWrite,
                                    size_t offset, size_t size,
                                    const void *pSrc,
                                    uint32_t numEventsInWaitList,
                                    const ur_event_handle_t *phEventWaitList,
                                    ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferWrite(
        hBuffer, blockingWrite, offset, size, pSrc, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferReadRect(
      ur_mem_handle_t hBuffer, bool blockingRead, ur_rect_offset_t bufferOrigin,
      ur_rect_offset_t hostOrigin, ur_rect_region_t region,
      size_t bufferRowPitch, size_t bufferSlicePitch, size_t hostRowPitch,
      size_t hostSlicePitch, void *pDst, uint32_t numEventsInWaitList,
      const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferReadRect(
        hBuffer, blockingRead, bufferOrigin, hostOrigin, region, bufferRowPitch,
        bufferSlicePitch, hostRowPitch, hostSlicePitch, pDst, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferWriteRect(
      ur_mem_handle_t hBuffer, bool blockingWrite,
      ur_rect_offset_t bufferOrigin, ur_rect_offset_t hostOrigin,
      ur_rect_region_t region, size_t bufferRowPitch, size_t bufferSlicePitch,
      size_t hostRowPitch, size_t hostSlicePitch, void *pSrc,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferWriteRect(
        hBuffer, blockingWrite, bufferOrigin, hostOrigin, region,
        bufferRowPitch, bufferSlicePitch, hostRowPitch, hostSlicePitch, pSrc,
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferCopy(ur_mem_handle_t hBufferSrc,
                                   ur_mem_handle_t hBufferDst, size_t srcOffset,
                                   size_t dstOffset, size_t size,
                                   uint32_t numEventsInWaitList,
                                   const ur_event_handle_t *phEventWaitList,
                                   ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferCopy(
        hBufferSrc, hBufferDst, srcOffset, dstOffset, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferCopyRect(
      ur_mem_handle_t hBufferSrc, ur_mem_handle_t hBufferDst,
      ur_rect_offset_t srcOrigin, ur_rect_offset_t dstOrigin,
      ur_rect_region_t region, size_t srcRowPitch, size_t srcSlicePitch,
      size_t dstRowPitch, size_t dstSlicePitch, uint32_t numEventsInWaitList,
      const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferCopyRect(
        hBufferSrc, hBufferDst, srcOrigin, dstOrigin, region, srcRowPitch,
        srcSlicePitch, dstRowPitch, dstSlicePitch, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferFill(ur_mem_handle_t hBuffer,
                                   const void *pPattern, size_t patternSize,
                                   size_t offset, size_t size,
                                   uint32_t numEventsInWaitList,
                                   const ur_event_handle_t *phEventWaitList,
                                   ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferFill(
        hBuffer, pPattern, patternSize, offset, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemImageRead(ur_mem_handle_t hImage, bool blockingRead,
                                  ur_rect_offset_t origin,
                                  ur_rect_region_t region, size_t rowPitch,
                                  size_t slicePitch, void *pDst,
                                  uint32_t numEventsInWaitList,
                                  const ur_event_handle_t *phEventWaitList,
                                  ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemImageRead(
        hImage, blockingRead, origin, region, rowPitch, slicePitch, pDst,
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemImageWrite(ur_mem_handle_t hImage, bool blockingWrite,
                                   ur_rect_offset_t origin,
                                   ur_rect_region_t region, size_t rowPitch,
                                   size_t slicePitch, void *pSrc,
                                   uint32_t numEventsInWaitList,
                                   const ur_event_handle_t *phEventWaitList,
                                   ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemImageWrite(
        hImage, blockingWrite, origin, region, rowPitch, slicePitch, pSrc,
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t
  enqueueMemImageCopy(ur_mem_handle_t hImageSrc, ur_mem_handle_t hImageDst,
                      ur_rect_offset_t srcOrigin, ur_rect_offset_t dstOrigin,
                      ur_rect_region_t region, uint32_t numEventsInWaitList,
                      const ur_event_handle_t *phEventWaitList,
                      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemImageCopy(
        hImageSrc, hImageDst, srcOrigin, dstOrigin, region, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueMemBufferMap(ur_mem_handle_t hBuffer, bool blockingMap,
                                  ur_map_flags_t mapFlags, size_t offset,
                                  size_t size, uint32_t numEventsInWaitList,
                                  const ur_event_handle_t *phEventWaitList,
                                  ur_event_handle_t *phEvent,
                                  void **ppRetMap) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemBufferMap(
        hBuffer, blockingMap, mapFlags, offset, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this), ppRetMap);
  }

  ur_result_t enqueueMemUnmap(ur_mem_handle_t hMem, void *pMappedPtr,
                              uint32_t numEventsInWaitList,
                              const ur_event_handle_t *phEventWaitList,
                              ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendMemUnmap(
        hMem, pMappedPtr, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMFill(void *pMem, size_t patternSize,
                             const void *pPattern, size_t size,
                             uint32_t numEventsInWaitList,
                             const ur_event_handle_t *phEventWaitList,
                             ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMFill(
        pMem, patternSize, pPattern, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMMemcpy(bool blocking, void *pDst, const void *pSrc,
                               size_t size, uint32_t numEventsInWaitList,
                               const ur_event_handle_t *phEventWaitList,
                               ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMMemcpy(
        blocking, pDst, pSrc, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMFill2D(void *pMem, size_t pitch, size_t patternSize,
                               const void *pPattern, size_t width,
                               size_t height, uint32_t numEventsInWaitList,
                               const ur_event_handle_t *phEventWaitList,
                               ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMFill2D(
        pMem, pitch, patternSize, pPattern, width, height, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMMemcpy2D(bool blocking, void *pDst, size_t dstPitch,
                                 const void *pSrc, size_t srcPitch,
                                 size_t width, size_t height,
                                 uint32_t numEventsInWaitList,
                                 const ur_event_handle_t *phEventWaitList,
                                 ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMMemcpy2D(
        blocking, pDst, dstPitch, pSrc, srcPitch, width, height, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMPrefetch(const void *pMem, size_t size,
                                 ur_usm_migration_flags_t migrationFlags,
                                 uint32_t numEventsInWaitList,
                                 const ur_event_handle_t *phEventWaitList,
                                 ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMPrefetch(
        pMem, size, migrationFlags, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMAdvise(const void *pMem, size_t size,
                               ur_usm_advice_flags_t advice,
                               ur_event_handle_t *phEvent) override {
    wait_list_view emptyWaitList = wait_list_view(nullptr, 0);

    auto commandList = getNextCommandList();
    return commandList->appendUSMAdvise(
        pMem, size, advice, emptyWaitList, /* 0, nullptr, */
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueDeviceGlobalVariableWrite(
      ur_program_handle_t hProgram, const char *name, bool blockingWrite,
      size_t count, size_t offset, const void *pSrc,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendDeviceGlobalVariableWrite(
        hProgram, name, blockingWrite, count, offset, pSrc, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueDeviceGlobalVariableRead(
      ur_program_handle_t hProgram, const char *name, bool blockingRead,
      size_t count, size_t offset, void *pDst, uint32_t numEventsInWaitList,
      const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendDeviceGlobalVariableRead(
        hProgram, name, blockingRead, count, offset, pDst, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueReadHostPipe(ur_program_handle_t hProgram,
                                  const char *pipe_symbol, bool blocking,
                                  void *pDst, size_t size,
                                  uint32_t numEventsInWaitList,
                                  const ur_event_handle_t *phEventWaitList,
                                  ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendReadHostPipe(
        hProgram, pipe_symbol, blocking, pDst, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueWriteHostPipe(ur_program_handle_t hProgram,
                                   const char *pipe_symbol, bool blocking,
                                   void *pSrc, size_t size,
                                   uint32_t numEventsInWaitList,
                                   const ur_event_handle_t *phEventWaitList,
                                   ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendWriteHostPipe(
        hProgram, pipe_symbol, blocking, pSrc, size, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueUSMDeviceAllocExp(
      ur_usm_pool_handle_t pPool, const size_t size,
      const ur_exp_async_usm_alloc_properties_t *pProperties,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      void **ppMem, ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMAllocHelper(
        this, pPool, size, pProperties, waitListView, ppMem,
        createEventIfRequested(eventPool.get(), phEvent, this),
        UR_USM_TYPE_DEVICE);
  }

  ur_result_t enqueueUSMSharedAllocExp(
      ur_usm_pool_handle_t pPool, const size_t size,
      const ur_exp_async_usm_alloc_properties_t *pProperties,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      void **ppMem, ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMAllocHelper(
        this, pPool, size, pProperties, waitListView, ppMem,
        createEventIfRequested(eventPool.get(), phEvent, this),
        UR_USM_TYPE_SHARED);
  }

  ur_result_t
  enqueueUSMHostAllocExp(ur_usm_pool_handle_t pPool, const size_t size,
                         const ur_exp_async_usm_alloc_properties_t *pProperties,
                         uint32_t numEventsInWaitList,
                         const ur_event_handle_t *phEventWaitList, void **ppMem,
                         ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMAllocHelper(
        this, pPool, size, pProperties, waitListView, ppMem,
        createEventIfRequested(eventPool.get(), phEvent, this),
        UR_USM_TYPE_HOST);
  }

  ur_result_t enqueueUSMFreeExp(ur_usm_pool_handle_t pPool, void *pMem,
                                uint32_t numEventsInWaitList,
                                const ur_event_handle_t *phEventWaitList,
                                ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendUSMFreeExp(
        this, pPool, pMem, waitListView,
        createEvent(eventPool.get(), phEvent, this));
  }

  ur_result_t bindlessImagesImageCopyExp(
      const void *pSrc, void *pDst, const ur_image_desc_t *pSrcImageDesc,
      const ur_image_desc_t *pDstImageDesc,
      const ur_image_format_t *pSrcImageFormat,
      const ur_image_format_t *pDstImageFormat,
      ur_exp_image_copy_region_t *pCopyRegion,
      ur_exp_image_copy_flags_t imageCopyFlags,
      ur_exp_image_copy_input_types_t imageCopyInputTypes,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->bindlessImagesImageCopyExp(
        pSrc, pDst, pSrcImageDesc, pDstImageDesc, pSrcImageFormat,
        pDstImageFormat, pCopyRegion, imageCopyFlags, imageCopyInputTypes,
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t bindlessImagesWaitExternalSemaphoreExp(
      ur_exp_external_semaphore_handle_t hSemaphore, bool hasWaitValue,
      uint64_t waitValue, uint32_t numEventsInWaitList,
      const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->bindlessImagesWaitExternalSemaphoreExp(
        hSemaphore, hasWaitValue, waitValue, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t bindlessImagesSignalExternalSemaphoreExp(
      ur_exp_external_semaphore_handle_t hSemaphore, bool hasSignalValue,
      uint64_t signalValue, uint32_t numEventsInWaitList,
      const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->bindlessImagesSignalExternalSemaphoreExp(
        hSemaphore, hasSignalValue, signalValue, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t
  enqueueTimestampRecordingExp(bool blocking, uint32_t numEventsInWaitList,
                               const ur_event_handle_t *phEventWaitList,
                               ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendTimestampRecordingExp(
        blocking, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t
  enqueueCommandBufferExp(ur_exp_command_buffer_handle_t hCommandBuffer,
                          uint32_t numEventsInWaitList,
                          const ur_event_handle_t *phEventWaitList,
                          ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendCommandBufferExp(
        hCommandBuffer, waitListView,
        createEventAndRetain(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueNativeCommandExp(
      ur_exp_enqueue_native_command_function_t pfnNativeEnqueue, void *data,
      uint32_t numMemsInMemList, const ur_mem_handle_t *phMemList,
      const ur_exp_enqueue_native_command_properties_t *pProperties,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendNativeCommandExp(
        pfnNativeEnqueue, data, numMemsInMemList, phMemList, pProperties,
        waitListView, createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t enqueueKernelLaunchWithArgsExp(
      ur_kernel_handle_t hKernel, uint32_t workDim,
      const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
      const size_t *pLocalWorkSize, uint32_t numArgs,
      const ur_exp_kernel_arg_properties_t *pArgs,
      const ur_kernel_launch_ext_properties_t *launchPropList,
      uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
      ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    ur_result_t result = prepareForKernelLaunch(commandList, phEventWaitList,
                                                numEventsInWaitList);
    if (result != UR_RESULT_SUCCESS) {
      return result;
    }
    return commandList->appendKernelLaunchWithArgsExp(
        hKernel, workDim, pGlobalWorkOffset, pGlobalWorkSize, pLocalWorkSize,
        numArgs, pArgs, launchPropList, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t queueBeginGraphCapteExp() override {
    return lockCommandList(captureCmdListManagerIdx)->beginGraphCapture();
  }

  ur_result_t
  queueBeginCapteIntoGraphExp(ur_exp_graph_handle_t hGraph) override {
    return lockCommandList(captureCmdListManagerIdx)
        ->beginCaptureIntoGraph(hGraph);
  }

  ur_result_t queueEndGraphCapteExp(ur_exp_graph_handle_t *phGraph) override {
    return lockCommandList(captureCmdListManagerIdx)->endGraphCapture(phGraph);
  }

  ur_result_t enqueueGraphExp(ur_exp_executable_graph_handle_t hGraph,
                              uint32_t numEventsInWaitList,
                              const ur_event_handle_t *phEventWaitList,
                              ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendGraph(
        hGraph, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  ur_result_t queueIsGraphCapteEnabledExp(bool *pResult) override {
    return lockCommandList(captureCmdListManagerIdx)
        ->queryGraphCaptureActive(pResult);
  }

  ur_result_t queueGetGraphExp(ur_exp_graph_handle_t *phGraph) override {
    return lockCommandList(captureCmdListManagerIdx)->getGraph(phGraph);
  }

  ur_result_t
  enqueueHostTaskExp(ur_exp_host_task_function_t pfnHostTask, void *data,
                     const ur_exp_host_task_properties_t *pProperties,
                     uint32_t numEventsInWaitList,
                     const ur_event_handle_t *phEventWaitList,
                     ur_event_handle_t *phEvent) override {
    wait_list_view waitListView =
        wait_list_view(phEventWaitList, numEventsInWaitList);

    auto commandList = getNextCommandList(phEventWaitList, numEventsInWaitList);
    return commandList->appendHostTaskExp(
        pfnHostTask, data, pProperties, waitListView,
        createEventIfRequested(eventPool.get(), phEvent, this));
  }

  bool isInOrder() override { return false; }

  ur::RefCount RefCount;
};

} // namespace ur::level_zero::v2
