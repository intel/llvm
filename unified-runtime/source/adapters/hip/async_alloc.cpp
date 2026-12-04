//===--------- async_alloc.cpp - HIP Adapter ------------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <unified-runtime/ur_api.h>

#include "common.hpp"
#include "context.hpp"
#include "enqueue.hpp"
#include "event.hpp"
#include "queue.hpp"
#include "usm.hpp"

// The HIP stream-ordered memory allocator (hipMallocAsync/hipFreeAsync) is
// only available in newer HIP releases.
#if HIP_VERSION >= 50300000
#define UR_HIP_ASYNC_ALLOC_SUPPORTED 1
#endif

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMDeviceAllocExp(
    [[maybe_unused]] ur_queue_handle_t hQueue,
    [[maybe_unused]] ur_usm_pool_handle_t hPool,
    [[maybe_unused]] const size_t size,
    const ur_exp_async_usm_alloc_properties_t *,
    [[maybe_unused]] uint32_t numEventsInWaitList,
    [[maybe_unused]] const ur_event_handle_t *phEventWaitList,
    [[maybe_unused]] void **ppMem,
    [[maybe_unused]] ur_event_handle_t *phEvent) try {
#ifdef UR_HIP_ASYNC_ALLOC_SUPPORTED
  std::unique_ptr<ur_event_handle_t_> RetImplEvent{nullptr};

  ScopedDevice Active(hQueue->getDevice());
  uint32_t StreamToken;
  ur_stream_guard Guard;
  hipStream_t HIPStream = hQueue->getNextComputeStream(
      numEventsInWaitList, phEventWaitList, Guard, &StreamToken);

  UR_CHECK_ERROR(enqueueEventsWait(hQueue, HIPStream, numEventsInWaitList,
                                   phEventWaitList));

  if (phEvent) {
    RetImplEvent = std::make_unique<ur_event_handle_t_>(
        UR_COMMAND_ENQUEUE_USM_DEVICE_ALLOC_EXP, hQueue, HIPStream,
        StreamToken);
    UR_CHECK_ERROR(RetImplEvent->start());
  }

  // Allocate from the device's default stream-ordered memory pool. The HIP
  // adapter does not expose a native pool for ur_usm_pool_handle_t, so any
  // provided pool falls back to the default pool.
  UR_CHECK_ERROR(hipMallocAsync(ppMem, size, HIPStream));

  if (phEvent) {
    UR_CHECK_ERROR(RetImplEvent->record());
    *phEvent = RetImplEvent.release();
  }

  return UR_RESULT_SUCCESS;
#else
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif
} catch (ur_result_t Err) {
  return Err;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMSharedAllocExp(
    ur_queue_handle_t, ur_usm_pool_handle_t, const size_t,
    const ur_exp_async_usm_alloc_properties_t *, uint32_t,
    const ur_event_handle_t *, void **, ur_event_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMHostAllocExp(
    ur_queue_handle_t, ur_usm_pool_handle_t, const size_t,
    const ur_exp_async_usm_alloc_properties_t *, uint32_t,
    const ur_event_handle_t *, void **, ur_event_handle_t *) {
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

UR_APIEXPORT ur_result_t UR_APICALL urEnqueueUSMFreeExp(
    [[maybe_unused]] ur_queue_handle_t hQueue,
    [[maybe_unused]] ur_usm_pool_handle_t hPool, [[maybe_unused]] void *pMem,
    [[maybe_unused]] uint32_t numEventsInWaitList,
    [[maybe_unused]] const ur_event_handle_t *phEventWaitList,
    [[maybe_unused]] ur_event_handle_t *phEvent) try {
#ifdef UR_HIP_ASYNC_ALLOC_SUPPORTED
  std::unique_ptr<ur_event_handle_t_> RetImplEvent{nullptr};

  ScopedDevice Active(hQueue->getDevice());
  uint32_t StreamToken;
  ur_stream_guard Guard;
  hipStream_t HIPStream = hQueue->getNextComputeStream(
      numEventsInWaitList, phEventWaitList, Guard, &StreamToken);

  UR_CHECK_ERROR(enqueueEventsWait(hQueue, HIPStream, numEventsInWaitList,
                                   phEventWaitList));

  if (phEvent) {
    RetImplEvent = std::make_unique<ur_event_handle_t_>(
        UR_COMMAND_ENQUEUE_USM_FREE_EXP, hQueue, HIPStream, StreamToken);
    UR_CHECK_ERROR(RetImplEvent->start());
  }

  UR_CHECK_ERROR(hipFreeAsync(pMem, HIPStream));

  if (phEvent) {
    UR_CHECK_ERROR(RetImplEvent->record());
    *phEvent = RetImplEvent.release();
  }

  return UR_RESULT_SUCCESS;
#else
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif
} catch (ur_result_t Err) {
  return Err;
}
