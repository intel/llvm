// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This test checks that ur_context_handle_t_::finalize() (see context.cpp)
// keeps cleaning up all cached events, event pools and command lists even
// when one of the Level Zero "destroy" calls made while clearing the event
// cache fails with a real (non-ignorable) error.
//
// To force such a failure without touching real driver state, the test uses
// the Level Zero loader's parameter validation layer: it deterministically
// returns ZE_RESULT_ERROR_INVALID_NULL_HANDLE for a null handle. A tracing
// layer prologue is used to null out the handle of chosen zeEventDestroy
// calls right before the real call is made, see OnEnterEventDestroy.
//
// RUN: %with-v1 ZE_ENABLE_TRACING_LAYER=1 ZE_ENABLE_VALIDATION_LAYER=1 ZE_ENABLE_PARAMETER_VALIDATION=1 ./context_destroy_error-test
// UNSUPPORTED: static-link
// UNSUPPORTED: system-windows
// REQUIRES: v1

#include <atomic>

#include "uur/fixtures.h"
#include "uur/raii.h"

#include "ze_tracer_common.hpp"

namespace {
// Number of events that are cached in the context before it is released.
// Using more than one event makes sure that the cleanup loop in finalize()
// does not stop early once it hits a failing destroy call.
constexpr std::size_t NumCachedEvents = 5;

// Tracer callbacks can be invoked from threads other than the test thread,
// so these counters must be atomic to avoid data races.
std::atomic_size_t EventDestroyAttempts = 0;
std::atomic_size_t EventPoolDestroyAttempts = 0;
std::atomic_size_t CommandListDestroyAttempts = 0;

// Number of the next zeEventDestroy calls that should be forced to fail.
std::atomic_size_t FailNextEventDestroyCalls = 0;

void OnEnterEventDestroy(ze_event_destroy_params_t *params, ze_result_t, void *,
                         void **) {
  EventDestroyAttempts.fetch_add(1);
  std::size_t Expected = FailNextEventDestroyCalls.load();
  while (Expected > 0 && !FailNextEventDestroyCalls.compare_exchange_weak(
                             Expected, Expected - 1)) {
  }
  if (Expected > 0) {
    // Destroy the real native event ourselves first: once we null out the
    // handle below, the real zeEventDestroy call never reaches the driver,
    // so nothing else would ever destroy it. The loader's tracing recursion
    // guard means this nested call bypasses our prologue, so it does not
    // get counted again or consume another injected failure.
    zeEventDestroy(*params->phEvent);
    // Null out the handle so that the Level Zero loader's parameter
    // validation layer rejects the call with
    // ZE_RESULT_ERROR_INVALID_NULL_HANDLE, a real, non-ignorable error.
    *params->phEvent = nullptr;
  }
}

void OnEnterEventPoolDestroy(ze_event_pool_destroy_params_t *, ze_result_t,
                             void *, void **) {
  EventPoolDestroyAttempts.fetch_add(1);
}

void OnEnterCommandListDestroy(ze_command_list_destroy_params_t *, ze_result_t,
                               void *, void **) {
  CommandListDestroyAttempts.fetch_add(1);
}
} // namespace

// The return value is unused: the tracer's lifetime (and the side effect of
// installing the callbacks above) is what matters here.
[[maybe_unused]] static std::shared_ptr<_zel_tracer_handle_t> tracer = [] {
  zel_core_callbacks_t prologue_callbacks{};
  prologue_callbacks.Event.pfnDestroyCb = OnEnterEventDestroy;
  prologue_callbacks.EventPool.pfnDestroyCb = OnEnterEventPoolDestroy;
  prologue_callbacks.CommandList.pfnDestroyCb = OnEnterCommandListDestroy;
  return enableTracing(std::move(prologue_callbacks), {});
}();

using urContextDestroyErrorTest = uur::urDeviceTest;
UUR_DEVICE_TEST_SUITE_WITH_DEFAULT_QUEUE(urContextDestroyErrorTest);

TEST_P(urContextDestroyErrorTest, FailingEventDestroyStillCleansUpEverything) {
  ur_context_handle_t context = nullptr;
  ASSERT_SUCCESS(urContextCreate(1, &device, nullptr, &context));
  ASSERT_NE(context, nullptr);

  ur_queue_handle_t queue = nullptr;
  ASSERT_SUCCESS(urQueueCreate(context, device, nullptr, &queue));
  ASSERT_NE(queue, nullptr);

  constexpr size_t size = sizeof(uint32_t) * 16;
  ur_mem_handle_t buffer = nullptr;
  ASSERT_SUCCESS(urMemBufferCreate(context, UR_MEM_FLAG_WRITE_ONLY, size,
                                   nullptr, &buffer));

  std::vector<uint32_t> input(16, 1);

  // Populate the context's event cache with several events that still need
  // to be destroyed when the context is released.
  {
    std::vector<uur::raii::Event> events(NumCachedEvents);
    for (std::size_t i = 0; i < NumCachedEvents; i++) {
      ASSERT_SUCCESS(urEnqueueMemBufferWrite(queue, buffer, false, 0, size,
                                             input.data(), 0, nullptr,
                                             events[i].ptr()));
    }
    ASSERT_SUCCESS(urQueueFinish(queue));
    // Letting `events` go out of scope releases the UR event handles, which
    // (with event caching enabled, the default) returns the events to the
    // context's event cache instead of destroying them immediately. They
    // will only be destroyed later, when the context itself is released.
  }

  ASSERT_SUCCESS(urMemRelease(buffer));
  ASSERT_SUCCESS(urQueueRelease(queue));

  EventDestroyAttempts = 0;
  EventPoolDestroyAttempts = 0;
  CommandListDestroyAttempts = 0;
  // Force the first two zeEventDestroy calls made while the context is
  // cleaning up its event cache to fail.
  FailNextEventDestroyCalls = 2;

  ur_result_t ReleaseResult = urContextRelease(context);

  // All cached events must still have been attempted, the cleanup loop must
  // not stop early just because some of the destroy calls failed.
  ASSERT_GE(EventDestroyAttempts, NumCachedEvents);
  ASSERT_EQ(FailNextEventDestroyCalls, 0u);

  // Cleanup of event pools and command lists must still be attempted after
  // the event destroy failures.
  ASSERT_GE(EventPoolDestroyAttempts, 1u);
  ASSERT_GE(CommandListDestroyAttempts, 1u);

  // The error must be surfaced to the caller instead of being silently
  // dropped. ZE_RESULT_ERROR_INVALID_NULL_HANDLE has no dedicated mapping in
  // ze2urResult, so it is reported as UR_RESULT_ERROR_UNKNOWN. This is
  // unrelated to, and must not be confused with, the (ignored)
  // ZE_RESULT_ERROR_UNKNOWN check inside captureZeDestroyError, which guards
  // against a different situation (the Level Zero loader already being
  // unloaded).
  ASSERT_EQ(ReleaseResult, UR_RESULT_ERROR_UNKNOWN);
}
