//==------- reusable_events.cpp --- SYCL reusable events -------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "detail/context_impl.hpp"
#include "detail/event_impl.hpp"
#include "detail/queue_impl.hpp"
#include <sycl/detail/ur.hpp>
#include <sycl/ext/oneapi/experimental/reusable_events.hpp>

namespace sycl {
inline namespace _V1 {
namespace ext::oneapi::experimental {

namespace detail {

__SYCL_EXPORT sycl::event make_event(const sycl::context &ctxt,
                                     uint32_t Flags) {
  const bool EnableProfiling = Flags & make_event_flag_enable_profiling;
  const bool EnableIPC = Flags & make_event_flag_enable_ipc;
  const bool LowPower = Flags & make_event_flag_low_power;

  // enable_profiling and enable_ipc are mutually exclusive.
  if (EnableProfiling && EnableIPC) {
    throw sycl::exception(
        sycl::make_error_code(errc::invalid),
        "The enable_profiling and enable_ipc properties cannot both be set "
        "when creating an event.");
  }

  detail::context_impl &ContextImpl = *sycl::detail::getSyclObjImpl(ctxt);

  if (EnableProfiling && !ContextImpl.supportsEventProfiling()) {
    throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                          "Context does not support per-event profiling.");
  }

  // enable_ipc requires every device in the context to support IPC events.
  if (EnableIPC && !ContextImpl.supportsIPCEvents()) {
    throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                          "Not all devices in the context support "
                          "aspect::ext_oneapi_ipc_event.");
  }

  sycl::event RetEvent{};
  detail::event_impl &EventImpl = *sycl::detail::getSyclObjImpl(RetEvent);
  EventImpl.setContextImpl(ContextImpl);
  EventImpl.setCreatedWithProfiling(EnableProfiling);
  EventImpl.setIPCEnabled(EnableIPC);
  EventImpl.setLowPower(LowPower);

  // The backend UR event is created lazily on first signal or first
  // ipc::event::get.
  return RetEvent;
}

static void CheckEventAndThrow(detail::event_impl &EventImpl,
                               detail::context_impl &ContextImpl) {
  if (EventImpl.isHost()) {
    throw sycl::exception(sycl::make_error_code(errc::invalid),
                          "Host events cannot be enqueued for waiting.");
  }

  // Current limitation:
  // The queue and an event need to be in the same context. The reason
  // is, that cross-context dependencies use host tasks, and the wait
  // command might be queued in the runtime. This flow is currently
  // not supported by the Reusable Events APIs.
  if (&EventImpl.getContextImpl() != &ContextImpl) {
    throw sycl::exception(sycl::make_error_code(errc::invalid),
                          "Event context must match the queue context.");
  }
}

__SYCL_EXPORT void enqueue_wait_event(sycl::queue q, const event &evt,
                                      uint32_t Flags) {
  const bool IsGraphExternal = Flags & enqueue_event_flag_graph_external;

  detail::queue_impl &QueueImpl = *sycl::detail::getSyclObjImpl(q);
  detail::event_impl &EventImpl = *sycl::detail::getSyclObjImpl(evt);

  CheckEventAndThrow(EventImpl, QueueImpl.getContextImpl());

  if (IsGraphExternal) {
    QueueImpl.submit_barrier_graph_external_direct(
        sycl::span<const event>(&evt, 1),
        /*SignalEvent*/ nullptr);
  } else {
    QueueImpl.submit_barrier_direct_without_event(
        sycl::span<const event>(&evt, 1), detail::CGType::BarrierWaitlist,
        detail::code_location::current());
  }
}

__SYCL_EXPORT void enqueue_wait_events(sycl::queue q,
                                       const std::vector<event> &evts,
                                       uint32_t Flags) {
  const bool IsGraphExternal = Flags & enqueue_event_flag_graph_external;

  detail::queue_impl &QueueImpl = *sycl::detail::getSyclObjImpl(q);

  for (const sycl::event &evt : evts) {
    CheckEventAndThrow(*sycl::detail::getSyclObjImpl(evt),
                       QueueImpl.getContextImpl());
  }

  if (IsGraphExternal) {
    QueueImpl.submit_barrier_graph_external_direct(evts,
                                                   /*SignalEvent*/ nullptr);
  } else {
    QueueImpl.submit_barrier_direct_without_event(
        evts, detail::CGType::BarrierWaitlist,
        detail::code_location::current());
  }
}

__SYCL_EXPORT void enqueue_signal_event(sycl::queue q, event &evt,
                                        uint32_t Flags) {
  const bool IsGraphExternal = Flags & enqueue_event_flag_graph_external;

  detail::queue_impl &QueueImpl = *sycl::detail::getSyclObjImpl(q);
  detail::event_impl &EventImpl = *sycl::detail::getSyclObjImpl(evt);

  if (EventImpl.isInterop()) {
    throw sycl::exception(
        sycl::make_error_code(errc::runtime),
        "Enqueueing an interop event for signaling is not supported.");
  }

  if (QueueImpl.hasCommandGraph()) {
    throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                          "Enqueueing an event for signaling is not supported "
                          "on a queue which is recording a non-native graph.");
  }

  CheckEventAndThrow(EventImpl, QueueImpl.getContextImpl());

  // An IPC event cannot be signaled on a profiling-enabled queue.
  if (EventImpl.isIPCEnabled() && QueueImpl.MIsProfilingEnabled) {
    throw sycl::exception(
        sycl::make_error_code(errc::invalid),
        "An IPC-enabled event cannot be signaled on a queue that has "
        "profiling enabled.");
  }

  // The event is reassociated with a new command and its wait list is
  // replaced. That is only possible once its previous command and its
  // dependencies have been submitted to the backend: until then the lists
  // are the inputs of a command the scheduler still has to submit.
  if (EventImpl.isHeldInRuntime()) {
    throw sycl::exception(
        sycl::make_error_code(errc::invalid),
        "An event cannot be enqueued for signaling while its command or one "
        "of its dependencies is not enqueued in the backend.");
  }

  if (IsGraphExternal) {
    QueueImpl.submit_barrier_graph_external_direct(
        /*WaitEvents*/ {}, sycl::detail::getSyclObjImpl(evt));
  } else {
    QueueImpl.submit_barrier_direct_without_event(
        {}, detail::CGType::Barrier, detail::code_location::current(),
        sycl::detail::getSyclObjImpl(evt));
  }
}

} // namespace detail

#ifndef __INTEL_PREVIEW_BREAKING_CHANGES
// These entry points are kept for backwards compatibility.
__SYCL_EXPORT void enqueue_wait_event(sycl::queue q, const event &evt) {
  detail::enqueue_wait_event(q, evt, /*Flags*/ 0);
}

__SYCL_EXPORT void enqueue_wait_events(sycl::queue q,
                                       const std::vector<event> &evts) {
  detail::enqueue_wait_events(q, evts, /*Flags*/ 0);
}

__SYCL_EXPORT void enqueue_signal_event(sycl::queue q, event &evt) {
  detail::enqueue_signal_event(q, evt, /*Flags*/ 0);
}
#endif // __INTEL_PREVIEW_BREAKING_CHANGES

} // namespace ext::oneapi::experimental
} // namespace _V1
} // namespace sycl
