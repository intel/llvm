//===----------- enqueue.cpp - LLVM Offload Adapter  ----------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <OffloadAPI.h>
#include <assert.h>
#include <unified-runtime/ur_api.h>

#include "context.hpp"
#include "event.hpp"
#include "kernel.hpp"
#include "memory.hpp"
#include "platform.hpp"
#include "queue.hpp"
#include "ur2offload.hpp"

namespace {
/// Makes \p Queue wait on \p UrEvents, skipping those with no offload event.
ol_result_t waitOnEvents(ol_queue_handle_t Queue,
                         const ur_event_handle_t *UrEvents, size_t NumEvents) {
  if (NumEvents) {
    std::vector<ol_event_handle_t> OlEvents;
    OlEvents.reserve(NumEvents);
    size_t RealEventCount = 0;
    for (size_t I = 0; I < NumEvents; I++) {
      if (UrEvents[I]->OffloadEvent) {
        RealEventCount++;
        OlEvents.push_back(UrEvents[I]->OffloadEvent);
      }
    }

    return olWaitEvents(Queue, OlEvents.data(), RealEventCount);
  }
  return OL_SUCCESS;
}

/// If \p UrEvent is non-null, stores in it a new event recorded on \p OlQueue.
ol_result_t makeEvent(ur_command_t Type, ol_queue_handle_t OlQueue,
                      ur_queue_handle_t UrQueue, ur_event_handle_t *UrEvent) {
  if (UrEvent) {
    auto *Event = new ur_event_handle_t_(Type, UrQueue);
    if (auto Res =
            olCreateEvent(OlQueue, OL_EVENT_FLAGS_NONE, &Event->OffloadEvent)) {
      delete Event;
      return Res;
    };
    *UrEvent = Event;
  }
  return OL_SUCCESS;
}

/// Shared implementation of urEnqueueEventsWait and
/// urEnqueueEventsWaitWithBarrier. If \p Barrier is true, all later work on
/// \p hQueue also waits for the wait to complete.
template <bool Barrier>
ur_result_t doWait(ur_queue_handle_t hQueue, uint32_t numEventsInWaitList,
                   const ur_event_handle_t *phEventWaitList,
                   ur_event_handle_t *phEvent) {
  std::lock_guard<std::mutex> Lock(hQueue->OooMutex);
  constexpr ur_command_t TYPE =
      Barrier ? UR_COMMAND_EVENTS_WAIT_WITH_BARRIER : UR_COMMAND_EVENTS_WAIT;
  ol_queue_handle_t TargetQueue;
  if (!numEventsInWaitList && hQueue->isInOrder()) {
    // In order queue so all work is done in submission order, so it's a
    // no-op
    if (phEvent) {
      OL_RETURN_ON_ERR(hQueue->nextQueueNoLock(TargetQueue));
      OL_RETURN_ON_ERR(makeEvent(TYPE, TargetQueue, hQueue, phEvent));
    }
    return UR_RESULT_SUCCESS;
  }
  OL_RETURN_ON_ERR(hQueue->nextQueueNoLock(TargetQueue));

  if (!numEventsInWaitList) {
    // "If the event list is empty, it waits for all previously enqueued
    // commands to complete."

    // Create events on each active queue for an arbitrary thread to block on
    // TODO: Can we efficiently check if each thread is "finished" rather than
    // creating an event?
    std::vector<ol_event_handle_t> OffloadHandles{};
    for (auto *Q : hQueue->OffloadQueues) {
      if (Q == nullptr) {
        break;
      }
      if (Q == TargetQueue) {
        continue;
      }
      OL_RETURN_ON_ERR(olCreateEvent(Q, OL_EVENT_FLAGS_NONE,
                                     &OffloadHandles.emplace_back()));
    }
    OL_RETURN_ON_ERR(olWaitEvents(TargetQueue, OffloadHandles.data(),
                                  OffloadHandles.size()));
  } else {
    OL_RETURN_ON_ERR(
        waitOnEvents(TargetQueue, phEventWaitList, numEventsInWaitList));
  }

  OL_RETURN_ON_ERR(makeEvent(TYPE, TargetQueue, hQueue, phEvent));

  if constexpr (Barrier) {
    ur_event_handle_t BarrierEvent;
    if (phEvent) {
      BarrierEvent = *phEvent;
      urEventRetain(BarrierEvent);
    } else {
      OL_RETURN_ON_ERR(makeEvent(TYPE, TargetQueue, hQueue, &BarrierEvent));
    }

    // Ensure any newly created work waits on this barrier
    if (hQueue->Barrier) {
      if (auto Err = urEventRelease(hQueue->Barrier)) {
        return Err;
      }
    }
    hQueue->Barrier = BarrierEvent;

    // Block all existing threads on the barrier
    for (auto *Q : hQueue->OffloadQueues) {
      if (Q == nullptr) {
        break;
      }
      if (Q == TargetQueue) {
        continue;
      }
      OL_RETURN_ON_ERR(olWaitEvents(Q, &BarrierEvent->OffloadEvent, 1));
    }
  }

  return UR_RESULT_SUCCESS;
}
} // namespace

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueEventsWait(
    ur_queue_handle_t hQueue, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  return doWait<false>(hQueue, numEventsInWaitList, phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueEventsWaitWithBarrier(
    ur_queue_handle_t hQueue, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  return doWait<true>(hQueue, numEventsInWaitList, phEventWaitList, phEvent);
}

// This function only makes sense for level_zero, the flag in properties is
// ignored
UR_APIEXPORT ur_result_t urEnqueueEventsWaitWithBarrierExt(
    ur_queue_handle_t hQueue, const ur_exp_enqueue_ext_properties_t *,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  return urEnqueueEventsWaitWithBarrier(hQueue, numEventsInWaitList,
                                        phEventWaitList, phEvent);
}

static ol_platform_backend_t getBackend(ur_queue_handle_t hQueue) {
  return hQueue->UrContext->Device->Platform->Backend;
}

static ur_result_t urEnqueueKernelLaunch(
    ur_queue_handle_t hQueue, ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  UR_ASSERT(workDim > 0, UR_RESULT_ERROR_INVALID_WORK_DIMENSION);
  UR_ASSERT(workDim < 4, UR_RESULT_ERROR_INVALID_WORK_DIMENSION);

  // SYCL passes the size of get_work_group_scratch_memory as a launch property
  // to kernels that do not take it as a local memory argument.
  size_t WorkGroupMemory = 0;
  for (auto *Prop =
           reinterpret_cast<const ur_base_properties_t *>(launchPropList);
       Prop; Prop = static_cast<const ur_base_properties_t *>(Prop->pNext)) {
    if (Prop->stype == UR_STRUCTURE_TYPE_KERNEL_LAUNCH_WORKGROUP_PROPERTY)
      WorkGroupMemory =
          reinterpret_cast<const ur_kernel_launch_workgroup_property_t *>(Prop)
              ->workgroup_mem_size;
  }

  size_t DynSharedMemory = 0;
  switch (getBackend(hQueue)) {
  case OL_PLATFORM_BACKEND_CUDA:
  case OL_PLATFORM_BACKEND_AMDGPU:
    // DPC++ places the work-group memory at the start of the dynamic shared
    // memory, followed by the local memory arguments.
    DynSharedMemory = hKernel->Args.layOutLocalOffsetArgs(WorkGroupMemory);
    break;
  default:
    // SPIR-V kernels take work-group memory as a local memory argument.
    if (WorkGroupMemory)
      return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
    break;
  }

  ol_queue_handle_t Queue;
  OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
  OL_RETURN_ON_ERR(waitOnEvents(Queue, phEventWaitList, numEventsInWaitList));

  (void)pGlobalWorkOffset;

  size_t GlobalSize[3] = {1, 1, 1};
  for (uint32_t I = 0; I < workDim; I++) {
    GlobalSize[I] = pGlobalWorkSize[I];
  }

  // TODO: We default to 1, 1, 1 here. In future if pLocalWorkSize is not
  // specified, we should pick the "best" one
  size_t GroupSize[3] = {1, 1, 1};
  if (pLocalWorkSize) {
    for (uint32_t I = 0; I < workDim; I++) {
      GroupSize[I] = pLocalWorkSize[I];
    }
  }

  if (GroupSize[0] > GlobalSize[0] || GroupSize[1] > GlobalSize[1] ||
      GroupSize[2] > GlobalSize[2] ||
      GroupSize[0] > std::numeric_limits<uint32_t>::max() ||
      GroupSize[1] > std::numeric_limits<uint32_t>::max() ||
      GroupSize[2] > std::numeric_limits<uint32_t>::max() ||
      GlobalSize[0] / GroupSize[0] > std::numeric_limits<uint32_t>::max() ||
      GlobalSize[1] / GroupSize[1] > std::numeric_limits<uint32_t>::max() ||
      GlobalSize[2] / GroupSize[2] > std::numeric_limits<uint32_t>::max()) {
    return UR_RESULT_ERROR_INVALID_WORK_GROUP_SIZE;
  }

  ol_kernel_launch_size_args_t LaunchArgs;
  LaunchArgs.Dimensions = workDim;
  LaunchArgs.NumGroups.x = GlobalSize[0] / GroupSize[0];
  LaunchArgs.NumGroups.y = GlobalSize[1] / GroupSize[1];
  LaunchArgs.NumGroups.z = GlobalSize[2] / GroupSize[2];
  LaunchArgs.GroupSize.x = GroupSize[0];
  LaunchArgs.GroupSize.y = GroupSize[1];
  LaunchArgs.GroupSize.z = GroupSize[2];
  LaunchArgs.DynSharedMemory = DynSharedMemory;

  OL_RETURN_ON_ERR(olLaunchKernel(
      Queue, hQueue->OffloadDevice, hKernel->OffloadKernel, &LaunchArgs,
      /*Properties=*/nullptr, hKernel->Args.Pointers.size(),
      hKernel->Args.Pointers.data(), hKernel->Args.ParamSizes.data()));

  OL_RETURN_ON_ERR(makeEvent(UR_COMMAND_KERNEL_LAUNCH, Queue, hQueue, phEvent));
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMFill(
    ur_queue_handle_t hQueue, void *pMem, size_t patternSize,
    const void *pPattern, size_t size, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  ol_queue_handle_t Queue;
  OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
  OL_RETURN_ON_ERR(waitOnEvents(Queue, phEventWaitList, numEventsInWaitList));

  OL_RETURN_ON_ERR(
      olMemFill(Queue, pMem, patternSize, const_cast<void *>(pPattern), size));
  OL_RETURN_ON_ERR(makeEvent(UR_COMMAND_USM_FILL, Queue, hQueue, phEvent));

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMFill2D(
    ur_queue_handle_t, void *, size_t, size_t, const void *, size_t, size_t,
    uint32_t, const ur_event_handle_t *, ur_event_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMMemcpy2D(
    ur_queue_handle_t, bool, void *, size_t, const void *, size_t, size_t,
    size_t, uint32_t, const ur_event_handle_t *, ur_event_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

namespace {
/// Copies \p size bytes from \p SrcPtr to \p DestPtr on \p hQueue, or
/// synchronously if \p blocking is true.
ur_result_t doMemcpy(ur_command_t Command, ur_queue_handle_t hQueue,
                     void *DestPtr, ol_device_handle_t DestDevice,
                     const void *SrcPtr, ol_device_handle_t SrcDevice,
                     size_t size, bool blocking, uint32_t numEventsInWaitList,
                     const ur_event_handle_t *phEventWaitList,
                     ur_event_handle_t *phEvent) {
  ol_queue_handle_t Queue;
  OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
  OL_RETURN_ON_ERR(waitOnEvents(Queue, phEventWaitList, numEventsInWaitList));

  if (blocking) {
    // Ensure all work in the queue is complete
    OL_RETURN_ON_ERR(olSyncQueue(Queue));
    OL_RETURN_ON_ERR(
        olMemcpy(nullptr, DestPtr, DestDevice, SrcPtr, SrcDevice, size));
    if (phEvent) {
      *phEvent = ur_event_handle_t_::createEmptyEvent(Command, hQueue);
    }
    return UR_RESULT_SUCCESS;
  }

  OL_RETURN_ON_ERR(
      olMemcpy(Queue, DestPtr, DestDevice, SrcPtr, SrcDevice, size));
  if (phEvent) {
    auto *Event = new ur_event_handle_t_(Command, hQueue);
    if (auto Res =
            olCreateEvent(Queue, OL_EVENT_FLAGS_NONE, &Event->OffloadEvent)) {
      delete Event;
      return offloadResultToUR(Res);
    };
    *phEvent = Event;
  }

  return UR_RESULT_SUCCESS;
}

/// Gets the device owning \p Ptr, or the host device if it isn't device memory.
ol_result_t getDeviceOfAlloc(ur_queue_handle_t Queue, const void *Ptr,
                             ol_device_handle_t &Device) {
  auto Result = olGetMemInfo(Queue->UrContext->OffloadContext, Ptr,
                             OL_MEM_INFO_DEVICE, sizeof(Device), &Device);
  if (Result && (Result->Code == OL_ERRC_NOT_FOUND ||
                 Result->Code == OL_ERRC_INVALID_ARGUMENT)) {
    // Ordinary host pointers are not tracked by liboffload, while tracked host
    // allocations deliberately have no associated device.
    Device = Adapter->HostDevice;
    return OL_SUCCESS;
  }
  return Result;
}

/// Like doMemcpy, but infers the devices from \p DestPtr and \p SrcPtr.
ur_result_t doRoutedMemcpy(ur_command_t Command, ur_queue_handle_t hQueue,
                           void *DestPtr, const void *SrcPtr, size_t Size,
                           bool Blocking, uint32_t NumEventsInWaitList,
                           const ur_event_handle_t *EventWaitList,
                           ur_event_handle_t *Event) {
  ol_device_handle_t DestDevice;
  OL_RETURN_ON_ERR(getDeviceOfAlloc(hQueue, DestPtr, DestDevice));
  ol_device_handle_t SrcDevice;
  OL_RETURN_ON_ERR(getDeviceOfAlloc(hQueue, SrcPtr, SrcDevice));

  return doMemcpy(Command, hQueue, DestPtr, DestDevice, SrcPtr, SrcDevice, Size,
                  Blocking, NumEventsInWaitList, EventWaitList, Event);
}
} // namespace

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemBufferRead(
    ur_queue_handle_t hQueue, ur_mem_handle_t hBuffer, bool blockingRead,
    size_t offset, size_t size, void *pDst, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  char *DevPtr =
      reinterpret_cast<char *>(std::get<BufferMem>(hBuffer->Mem).Ptr);

  return doRoutedMemcpy(UR_COMMAND_MEM_BUFFER_READ, hQueue, pDst,
                        DevPtr + offset, size, blockingRead,
                        numEventsInWaitList, phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemBufferWrite(
    ur_queue_handle_t hQueue, ur_mem_handle_t hBuffer, bool blockingWrite,
    size_t offset, size_t size, const void *pSrc, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  char *DevPtr =
      reinterpret_cast<char *>(std::get<BufferMem>(hBuffer->Mem).Ptr);

  return doRoutedMemcpy(UR_COMMAND_MEM_BUFFER_WRITE, hQueue, DevPtr + offset,
                        pSrc, size, blockingWrite, numEventsInWaitList,
                        phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemBufferCopy(
    ur_queue_handle_t hQueue, ur_mem_handle_t hBufferSrc,
    ur_mem_handle_t hBufferDst, size_t srcOffset, size_t dstOffset, size_t size,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  char *DevPtrSrc =
      reinterpret_cast<char *>(std::get<BufferMem>(hBufferSrc->Mem).Ptr);
  char *DevPtrDst =
      reinterpret_cast<char *>(std::get<BufferMem>(hBufferDst->Mem).Ptr);

  return doRoutedMemcpy(UR_COMMAND_MEM_BUFFER_COPY, hQueue,
                        DevPtrDst + dstOffset, DevPtrSrc + srcOffset, size,
                        false, numEventsInWaitList, phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemBufferFill(
    ur_queue_handle_t hQueue, ur_mem_handle_t hBuffer, const void *pPattern,
    size_t patternSize, size_t offset, size_t size,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  ol_queue_handle_t Queue;
  OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
  OL_RETURN_ON_ERR(waitOnEvents(Queue, phEventWaitList, numEventsInWaitList));

  char *DevPtr =
      reinterpret_cast<char *>(std::get<BufferMem>(hBuffer->Mem).Ptr);

  OL_RETURN_ON_ERR(olMemFill(Queue, DevPtr + offset, patternSize,
                             const_cast<void *>(pPattern), size));
  OL_RETURN_ON_ERR(makeEvent(UR_COMMAND_USM_FILL, Queue, hQueue, phEvent));

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueDeviceGlobalVariableRead(
    ur_queue_handle_t hQueue, ur_program_handle_t hProgram, const char *name,
    bool blockingRead, size_t count, size_t offset, void *pDst,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  void *Ptr;
  if (auto Err = urProgramGetGlobalVariablePointer(nullptr, hProgram, name,
                                                   nullptr, &Ptr)) {
    return Err;
  }

  return doMemcpy(
      UR_COMMAND_DEVICE_GLOBAL_VARIABLE_READ, hQueue, pDst, Adapter->HostDevice,
      reinterpret_cast<const char *>(Ptr) + offset, hQueue->OffloadDevice,
      count, blockingRead, numEventsInWaitList, phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueDeviceGlobalVariableWrite(
    ur_queue_handle_t hQueue, ur_program_handle_t hProgram, const char *name,
    bool blockingWrite, size_t count, size_t offset, const void *pSrc,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  void *Ptr;
  if (auto Err = urProgramGetGlobalVariablePointer(nullptr, hProgram, name,
                                                   nullptr, &Ptr)) {
    return Err;
  }

  return doMemcpy(UR_COMMAND_DEVICE_GLOBAL_VARIABLE_WRITE, hQueue,
                  reinterpret_cast<char *>(Ptr) + offset, hQueue->OffloadDevice,
                  pSrc, Adapter->HostDevice, count, blockingWrite,
                  numEventsInWaitList, phEventWaitList, phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemBufferMap(
    ur_queue_handle_t hQueue, ur_mem_handle_t hBuffer, bool blockingMap,
    ur_map_flags_t mapFlags, size_t offset, size_t size,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent, void **ppRetMap) {

  auto &BufferImpl = std::get<BufferMem>(hBuffer->Mem);
  auto MapPtr = BufferImpl.mapToPtr(size, offset, mapFlags);

  if (!MapPtr) {
    return UR_RESULT_ERROR_INVALID_MEM_OBJECT;
  }

  const bool IsPinned =
      BufferImpl.MemAllocMode == BufferMem::AllocMode::AllocHostPtr;

  ur_result_t Result = UR_RESULT_SUCCESS;
  if (!IsPinned &&
      ((mapFlags & UR_MAP_FLAG_READ) || (mapFlags & UR_MAP_FLAG_WRITE))) {
    // Pinned host memory is already on host so it doesn't need to be read.
    Result = urEnqueueMemBufferRead(hQueue, hBuffer, blockingMap, offset, size,
                                    MapPtr, numEventsInWaitList,
                                    phEventWaitList, phEvent);
  } else if (numEventsInWaitList || phEvent) {
    ol_queue_handle_t Queue;
    OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
    if ((!hQueue->isInOrder() && phEvent) || hQueue->isInOrder()) {
      // Out-of-order queues running no-op work only have side effects if there
      // is an output event
      waitOnEvents(Queue, phEventWaitList, numEventsInWaitList);
    }
    OL_RETURN_ON_ERR(
        makeEvent(UR_COMMAND_MEM_BUFFER_MAP, Queue, hQueue, phEvent));
  }
  *ppRetMap = MapPtr;

  return Result;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueMemUnmap(
    ur_queue_handle_t hQueue, ur_mem_handle_t hMem, void *pMappedPtr,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  auto &BufferImpl = std::get<BufferMem>(hMem->Mem);

  auto *Map = BufferImpl.getMapDetails(pMappedPtr);
  UR_ASSERT(Map != nullptr, UR_RESULT_ERROR_INVALID_MEM_OBJECT);

  const bool IsPinned =
      BufferImpl.MemAllocMode == BufferMem::AllocMode::AllocHostPtr;

  ur_result_t Result = UR_RESULT_SUCCESS;
  if (!IsPinned && ((Map->MapFlags & UR_MAP_FLAG_WRITE) ||
                    (Map->MapFlags & UR_MAP_FLAG_WRITE_INVALIDATE_REGION))) {
    // Pinned host memory is only on host so it doesn't need to be written to.
    Result = urEnqueueMemBufferWrite(
        hQueue, hMem, true, Map->MapOffset, Map->MapSize, pMappedPtr,
        numEventsInWaitList, phEventWaitList, phEvent);
  } else if (numEventsInWaitList || phEvent) {
    ol_queue_handle_t Queue;
    OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
    if ((!hQueue->isInOrder() && phEvent) || hQueue->isInOrder()) {
      // Out-of-order queues running no-op work only have side effects if there
      // is an output event
      waitOnEvents(Queue, phEventWaitList, numEventsInWaitList);
    }
    OL_RETURN_ON_ERR(makeEvent(UR_COMMAND_MEM_UNMAP, Queue, hQueue, phEvent));
  }
  BufferImpl.unmap(pMappedPtr);

  return Result;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMMemcpy(
    ur_queue_handle_t hQueue, bool blocking, void *pDst, const void *pSrc,
    size_t size, uint32_t numEventsInWaitList,
    const ur_event_handle_t *phEventWaitList, ur_event_handle_t *phEvent) {
  return doRoutedMemcpy(UR_COMMAND_USM_MEMCPY, hQueue, pDst, pSrc, size,
                        blocking, numEventsInWaitList, phEventWaitList,
                        phEvent);
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMAdvise(
    ur_queue_handle_t hQueue, [[maybe_unused]] const void *pMem,
    [[maybe_unused]] size_t size, [[maybe_unused]] ur_usm_advice_flags_t advice,
    ur_event_handle_t *phEvent) {
  // Currently not supported - do nothing
  if (phEvent) {
    *phEvent =
        ur_event_handle_t_::createEmptyEvent(UR_COMMAND_USM_ADVISE, hQueue);
  }
  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMPrefetch(
    ur_queue_handle_t hQueue, [[maybe_unused]] const void *pMem,
    [[maybe_unused]] size_t size,
    [[maybe_unused]] ur_usm_migration_flags_t flags,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  // Currently not supported - do nothing
  ol_queue_handle_t Queue;
  OL_RETURN_ON_ERR(hQueue->nextQueue(Queue));
  OL_RETURN_ON_ERR(waitOnEvents(Queue, phEventWaitList, numEventsInWaitList));
  OL_RETURN_ON_ERR(makeEvent(UR_COMMAND_USM_PREFETCH, Queue, hQueue, phEvent));

  return UR_RESULT_SUCCESS;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueKernelLaunchWithArgsExp(
    ur_queue_handle_t hQueue, ur_kernel_handle_t hKernel, uint32_t workDim,
    const size_t *pGlobalWorkOffset, const size_t *pGlobalWorkSize,
    const size_t *pLocalWorkSize, uint32_t numArgs,
    const ur_exp_kernel_arg_properties_t *pArgs,
    const ur_kernel_launch_ext_properties_t *launchPropList,
    uint32_t numEventsInWaitList, const ur_event_handle_t *phEventWaitList,
    ur_event_handle_t *phEvent) {
  for (uint32_t i = 0; i < numArgs; i++) {
    switch (pArgs[i].type) {
    case UR_EXP_KERNEL_ARG_TYPE_POINTER:
      hKernel->Args.addArg(pArgs[i].index, sizeof(pArgs[i].value.pointer),
                           &pArgs[i].value.pointer);
      break;
    case UR_EXP_KERNEL_ARG_TYPE_VALUE:
      hKernel->Args.addArg(pArgs[i].index, pArgs[i].size, pArgs[i].value.value);
      break;
    case UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ:
      hKernel->Args.addMemObjArg(pArgs[i].index,
                                 pArgs[i].value.memObjTuple.hMem,
                                 pArgs[i].value.memObjTuple.flags);
      break;
    case UR_EXP_KERNEL_ARG_TYPE_LOCAL:
      switch (getBackend(hQueue)) {
      case OL_PLATFORM_BACKEND_LEVEL_ZERO:
        hKernel->Args.addLocalArg(pArgs[i].index, pArgs[i].size);
        break;
      case OL_PLATFORM_BACKEND_CUDA:
      case OL_PLATFORM_BACKEND_AMDGPU:
        hKernel->Args.addLocalOffsetArg(pArgs[i].index, pArgs[i].size);
        break;
      default:
        return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
      }
      break;
    case UR_EXP_KERNEL_ARG_TYPE_SAMPLER:
      return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
    default:
      return UR_RESULT_ERROR_INVALID_ENUMERATION;
    }
  }

  return urEnqueueKernelLaunch(hQueue, hKernel, workDim, pGlobalWorkOffset,
                               pGlobalWorkSize, pLocalWorkSize, launchPropList,
                               numEventsInWaitList, phEventWaitList, phEvent);
}
