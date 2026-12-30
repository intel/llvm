//==------------------ queue_impl.cpp - SYCL queue -------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/event_deps.hpp>
#include <detail/event_impl.hpp>
#include <detail/global_handler.hpp>
#include <detail/memory_manager.hpp>
#include <detail/queue_impl.hpp>
#include <detail/scheduler/commands.hpp>
#include <sycl/context.hpp>
#include <sycl/detail/common.hpp>
#include <sycl/detail/ur.hpp>
#include <sycl/device.hpp>
#include <sycl/ext/oneapi/work_group_scratch_memory.hpp>

#include <cstring>
#include <shared_mutex>
#include <utility>

#ifdef XPTI_ENABLE_INSTRUMENTATION
#include <detail/xpti_registry.hpp>
#include <sstream>
#endif

namespace sycl {
inline namespace _V1 {
namespace detail {
// Treat 0 as reserved for host task traces
std::atomic<unsigned long long> queue_impl::MNextAvailableQueueID = 1;

thread_local bool NestedCallsDetector = false;
class NestedCallsTracker {
public:
  NestedCallsTracker() {
    if (NestedCallsDetectorRef)
      throw sycl::exception(
          make_error_code(errc::invalid),
          "Calls to sycl::queue::submit cannot be nested. Command group "
          "function objects should use the sycl::handler API instead.");
    NestedCallsDetectorRef = true;
  }

  ~NestedCallsTracker() { NestedCallsDetectorRef = false; }

private:
  // Cache the TLS location to decrease amount of TLS accesses.
  bool &NestedCallsDetectorRef = NestedCallsDetector;
};

// Appends the UR event of EventImpl, if it has one, and the UR events of
// the events attached to it. An event can stand for more work than its own
// command: the event of an executable graph execution is the event of the
// graph's last partition, with the events of the other final partitions
// attached, and any of them can be a device partition the backend has to
// order the dependent operation behind.
static void appendUrEvents(event_impl &EventImpl,
                           std::vector<ur_event_handle_t> &UrEvents) {
  auto Handle = EventImpl.getHandle();
  if (Handle != nullptr)
    UrEvents.push_back(Handle);
  for (const EventImplPtr &Attached : EventImpl.getPostCompleteEvents())
    appendUrEvents(*Attached, UrEvents);
}

static std::vector<ur_event_handle_t>
getUrEvents(const std::vector<sycl::event> &DepEvents) {
  std::vector<ur_event_handle_t> RetUrEvents;
  for (const sycl::event &Event : DepEvents)
    appendUrEvents(*detail::getSyclObjImpl(Event), RetUrEvents);
  return RetUrEvents;
}

#ifndef __INTEL_PREVIEW_BREAKING_CHANGES
template <>
uint32_t queue_impl::get_info<info::queue::reference_count>() const {
  ur_result_t result = UR_RESULT_SUCCESS;
  getAdapter().call<UrApiKind::urQueueGetInfo>(
      MQueue, UR_QUEUE_INFO_REFERENCE_COUNT, sizeof(result), &result, nullptr);
  return result;
}
#endif // __INTEL_PREVIEW_BREAKING_CHANGES

template <> context queue_impl::get_info<info::queue::context>() const {
  return get_context();
}

template <> device queue_impl::get_info<info::queue::device>() const {
  return get_device();
}

static EventImplPtr
prepareSYCLEventAssociatedWithQueue(detail::queue_impl &QueueImpl) {
  auto EventImpl = detail::event_impl::create_device_event(QueueImpl);
  EventImpl->setContextImpl(QueueImpl.getContextImpl());
  EventImpl->setStateIncomplete();
  return EventImpl;
}

const std::vector<event> &
queue_impl::getExtendDependencyList(const std::vector<event> &DepEvents,
                                    std::vector<event> &MutableVec,
                                    std::unique_lock<std::mutex> &QueueLock) {
  if (!isInOrder())
    return DepEvents;

  QueueLock.lock();
  EventImplPtr ExtraEvent = MGraph.expired() ? MDefaultGraphDeps.LastEventPtr
                                             : MExtGraphDeps.LastEventPtr;
  std::optional<event> ExternalEvent = popExternalEvent();

  if (!ExternalEvent && !ExtraEvent)
    return DepEvents;

  MutableVec = DepEvents;
  if (ExternalEvent)
    MutableVec.push_back(*ExternalEvent);
  if (ExtraEvent)
    MutableVec.push_back(
        detail::createSyclObjFromImpl<event>(std::move(ExtraEvent)));
  return MutableVec;
}

EventImplPtr queue_impl::memset(void *Ptr, int Value, size_t Count,
                                const std::vector<event> &DepEvents,
                                bool CallerNeedsEvent) {
#if XPTI_ENABLE_INSTRUMENTATION
  // We need a code pointer value and we use the object ptr; if code location
  // information is available, we will have function name and source file
  // information
  const char *UserData = "memory_transfer_node::memset", *FuncName = nullptr;
  // We have to get the stashed code location when not available
  detail::tls_code_loc_t Tls;
  auto CodeLocation = Tls.query();
  if (!CodeLocation.functionName())
    // If the code location is not available, we use the user data
    FuncName = UserData;
  else
    FuncName = CodeLocation.functionName();
  xpti::framework::tracepoint_scope_t TP(
      CodeLocation.fileName(), FuncName, CodeLocation.lineNumber(),
      CodeLocation.columnNumber(), (void *)this);
  TP.stream(detail::getActiveXPTIStreamID())
      .traceType(xpti::trace_point_type_t::node_create)
      .parentEvent(detail::GSYCLGraphEvent);

  // This information is necessary for memset, so we will not guard it by debug
  // stream check.
  TP.addMetadata([&](auto TEvent) {
    xpti::addMetadata(TEvent, "memory_size", Count);
    if (detail::GSYCLStreamDetailLevel >=
            xpti::stream_detail_level_t::XPTI_STREAM_DETAIL_LEVEL_NORMAL ||
        isDebugStream(detail::getActiveXPTIStreamID())) {
      xpti::addMetadata(TEvent, "sycl_device",
                        reinterpret_cast<size_t>(MDevice.getHandleRef()));
      xpti::addMetadata(TEvent, "memory_ptr", reinterpret_cast<size_t>(Ptr));
      xpti::addMetadata(TEvent, "value_set", Value);

      xpti::addMetadata(TEvent, "queue_id", MQueueID);
    }
  });

  // Before we notifiy the subscribers, we broadcast the 'queue_id', which was a
  // metadata entry to TLS for use by callback handlers
  xpti::framework::stash_tuple(XPTI_QUEUE_INSTANCE_ID_KEY, MQueueID);
  // Notify XPTI about the memset submission, which will create a memory object
  // node
  TP.notify(UserData);
  // Emit a begin/end scope for this call
  TP.scopedNotify((uint16_t)xpti::trace_point_type_t::task_begin, UserData);
#endif
  const std::vector<unsigned char> Pattern{static_cast<unsigned char>(Value)};
  return submitMemOpHelper(
      DepEvents, CallerNeedsEvent,
      [&](handler &CGH) { CGH.memset(Ptr, Value, Count); },
      MemoryManager::fill_usm, Ptr, *this, Count, Pattern);
}

void report(const code_location &CodeLoc) {
  std::cout << "Exception caught at ";
  if (CodeLoc.fileName())
    std::cout << "File: " << CodeLoc.fileName();
  if (CodeLoc.functionName())
    std::cout << " | Function: " << CodeLoc.functionName();
  if (CodeLoc.lineNumber())
    std::cout << " | Line: " << CodeLoc.lineNumber();
  if (CodeLoc.columnNumber())
    std::cout << " | Column: " << CodeLoc.columnNumber();
  std::cout << '\n';
}

EventImplPtr queue_impl::memcpy(void *Dest, const void *Src, size_t Count,
                                const std::vector<event> &DepEvents,
                                bool CallerNeedsEvent,
                                const code_location &CodeLoc) {
#if XPTI_ENABLE_INSTRUMENTATION
  // We need a code pointer value and we duse the object ptr; If code location
  // is available, we use the source file information along with the object
  // pointer.
  xpti::framework::tracepoint_scope_t TP(
      CodeLoc.fileName(), CodeLoc.functionName(), CodeLoc.lineNumber(),
      CodeLoc.columnNumber(), (void *)this);
  TP.stream(detail::getActiveXPTIStreamID())
      .traceType(xpti::trace_point_type_t::node_create)
      .parentEvent(GSYCLGraphEvent);
  const char *UserData = "memory_transfer_node::memcpy";
  // We will include this metadata information as it is required for memcpy.
  TP.addMetadata([&](auto TEvent) {
    xpti::addMetadata(TEvent, "memory_size", Count);
    if (detail::GSYCLStreamDetailLevel >=
            xpti::stream_detail_level_t::XPTI_STREAM_DETAIL_LEVEL_NORMAL ||
        isDebugStream(detail::getActiveXPTIStreamID())) {
      xpti::addMetadata(TEvent, "sycl_device",
                        reinterpret_cast<size_t>(MDevice.getHandleRef()));
      xpti::addMetadata(TEvent, "src_memory_ptr",
                        reinterpret_cast<size_t>(Src));
      xpti::addMetadata(TEvent, "dest_memory_ptr",
                        reinterpret_cast<size_t>(Dest));
      xpti::addMetadata(TEvent, "queue_id", MQueueID);
    }
  });
  // Before we notify the subscribers, we stash the 'queue_id', which was a
  // metadata entry to TLS for use by callback handlers
  xpti::framework::stash_tuple(XPTI_QUEUE_INSTANCE_ID_KEY, MQueueID);
  // Notify XPTI about the memcpy submission
  TP.notify(UserData);
  // Emit a begin/end scope for this call
  TP.scopedNotify((uint16_t)xpti::trace_point_type_t::task_begin, UserData);
#endif

  if ((!Src || !Dest) && Count != 0) {
    report(CodeLoc);
    throw exception(make_error_code(errc::invalid),
                    "NULL pointer argument in memory copy operation.");
  }
  return submitMemOpHelper(
      DepEvents, CallerNeedsEvent,
      [&](handler &CGH) { CGH.memcpy(Dest, Src, Count); },
      MemoryManager::copy_usm, Src, *this, Count, Dest);
}

EventImplPtr queue_impl::mem_advise(const void *Ptr, size_t Length,
                                    ur_usm_advice_flags_t Advice,
                                    const std::vector<event> &DepEvents,
                                    bool CallerNeedsEvent) {
  return submitMemOpHelper(
      DepEvents, CallerNeedsEvent,
      [&](handler &CGH) { CGH.mem_advise(Ptr, Length, Advice); },
      MemoryManager::advise_usm, Ptr, *this, Length, Advice);
}

EventImplPtr queue_impl::memcpyToDeviceGlobal(
    void *DeviceGlobalPtr, const void *Src, bool IsDeviceImageScope,
    size_t NumBytes, size_t Offset, const std::vector<event> &DepEvents,
    bool CallerNeedsEvent) {
  return submitMemOpHelper(
      DepEvents, CallerNeedsEvent,
      [&](handler &CGH) {
        CGH.memcpyToDeviceGlobal(DeviceGlobalPtr, Src, IsDeviceImageScope,
                                 NumBytes, Offset);
      },
      MemoryManager::copy_to_device_global, DeviceGlobalPtr, IsDeviceImageScope,
      *this, NumBytes, Offset, Src);
}

EventImplPtr queue_impl::memcpyFromDeviceGlobal(
    void *Dest, const void *DeviceGlobalPtr, bool IsDeviceImageScope,
    size_t NumBytes, size_t Offset, const std::vector<event> &DepEvents,
    bool CallerNeedsEvent) {
  return submitMemOpHelper(
      DepEvents, CallerNeedsEvent,
      [&](handler &CGH) {
        CGH.memcpyFromDeviceGlobal(Dest, DeviceGlobalPtr, IsDeviceImageScope,
                                   NumBytes, Offset);
      },
      MemoryManager::copy_from_device_global, DeviceGlobalPtr,
      IsDeviceImageScope, *this, NumBytes, Offset, Dest);
}

sycl::detail::optional<event> queue_impl::getLastEvent() {
  // The external event is required to finish last if set, so it is considered
  // the last event if present.
  if (std::optional<event> ExternalEvent = MInOrderExternalEvent.read())
    return ExternalEvent;

  std::lock_guard<std::mutex> Lock{MMutex};
  if (MEmpty)
    return std::nullopt;
  auto &LastEvent = MGraph.expired() ? MDefaultGraphDeps.LastEventPtr
                                     : MExtGraphDeps.LastEventPtr;
  // If the event comes from a graph, we must return it.
  if (LastEvent)
    return detail::createSyclObjFromImpl<event>(LastEvent);
  // We insert a marker to represent an event at end.
  return detail::createSyclObjFromImpl<event>(insertMarkerEvent());
}

// An event has to be tracked for wait() if the backend cannot be relied on to
// wait for everything it stands for: it is not enqueued yet, it is a host
// task, or it carries completion attachments. The latter is how an executable
// graph reports its host-task partitions: they are attached to the event of
// the last partition, which may well be a device one that is already enqueued.
static bool needsTrackingForWait(event_impl &Event) {
  return (Event.getCommand() != nullptr && Event.getHandle() == nullptr) ||
         Event.hasPostCompleteEvents();
}

// Appends to \p Events the weak references wait() needs for \p EventImpl.
// Completion attachments are tracked on their own as well: nothing keeps the
// event they are attached to alive once the caller drops it (an executable
// graph only holds on to it until its next execution), and the attached work
// can still be running then.
static void
collectEventsToTrackForWait(const EventImplPtr &EventImpl,
                            std::vector<std::weak_ptr<event_impl>> &Events) {
  if (needsTrackingForWait(*EventImpl))
    Events.emplace_back(EventImpl);
  for (const EventImplPtr &Attached : EventImpl->getPostCompleteEvents())
    if (needsTrackingForWait(*Attached))
      Events.emplace_back(Attached);
}

void queue_impl::addEvent(const detail::EventImplPtr &EventImpl) {
  if (!EventImpl)
    return;
  std::vector<std::weak_ptr<event_impl>> Events;
  collectEventsToTrackForWait(EventImpl, Events);
  if (!Events.empty()) {
    std::lock_guard<std::mutex> Lock{MMutex};
    MEventsWeak.insert(MEventsWeak.end(),
                       std::make_move_iterator(Events.begin()),
                       std::make_move_iterator(Events.end()));
  }
}

void queue_impl::addEventUnlocked(const detail::EventImplPtr &EventImpl) {
  if (!EventImpl)
    return;
  collectEventsToTrackForWait(EventImpl, MEventsWeak);
}

detail::EventImplPtr
queue_impl::submit_impl(const detail::type_erased_cgfo_ty &CGF,
                        bool CallerNeedsEvent, const detail::code_location &Loc,
                        bool IsTopCodeLoc,
                        const detail::SubmissionInfo &SubmitInfo) {
  // Only new submissions are refused, commands that are already in flight are
  // left to finish.
  GlobalHandler::throwIfShutdownStarted();

  detail::handler_impl HandlerImplVal(*this, CallerNeedsEvent);
  handler Handler(HandlerImplVal);

#ifdef XPTI_ENABLE_INSTRUMENTATION
  if (xptiTraceEnabled()) {
    Handler.saveCodeLoc(Loc, IsTopCodeLoc);
  }
#endif

  {
    NestedCallsTracker tracker;
    CGF(Handler);
  }

  // We might swap handlers as part of the CGH(Handler) call in the reduction
  // case, so need to retrieve the handler_impl reference after that.
  detail::handler_impl &HandlerImpl = *detail::getSyclObjImpl(Handler);

  // Scheduler will later omit events, that are not required to execute tasks.
  // Host and interop tasks, however, are not submitted to low-level runtimes
  // and require separate dependency management.
  const CGType Type = HandlerImpl.MCGType;
  std::vector<StreamImplPtr> Streams;
  if (Type == CGType::Kernel)
    Streams = std::move(Handler.MStreamStorage);

  HandlerImpl.MEventMode = SubmitInfo.EventMode();

  auto isHostTask = Type == CGType::CodeplayHostTask ||
                    (Type == CGType::ExecCommandBuffer &&
                     HandlerImpl.MExecGraph->containsHostTask());

  auto noLastEventPath = !isHostTask &&
                         MNoLastEventMode.load(std::memory_order_acquire) &&
                         !Streams.size();

  if (noLastEventPath) {
    std::unique_lock<std::mutex> Lock(MMutex);

    // Check if we are still in no last event mode. There could
    // have been a concurrent submit.
    if (MNoLastEventMode.load(std::memory_order_relaxed)) {
      return finalizeHandlerInOrderNoEventsUnlocked(Handler);
    }
  }

  detail::EventImplPtr EventImpl;
  if (!isInOrder()) {
    EventImpl = finalizeHandlerOutOfOrder(Handler);
    addEvent(EventImpl);
  } else {
    if (isHostTask) {
      std::unique_lock<std::mutex> Lock(MMutex);
      EventImpl = finalizeHandlerInOrderHostTaskUnlocked(Handler);
    } else {
      std::unique_lock<std::mutex> Lock(MMutex);

      if (trySwitchingToNoEventsMode()) {
        EventImpl = finalizeHandlerInOrderNoEventsUnlocked(Handler);
      } else {
        EventImpl = finalizeHandlerInOrderWithDepsUnlocked(Handler);
      }
    }
  }

  for (auto &Stream : Streams) {
    // We don't want stream flushing to be blocking operation that is why submit
    // a host task to print stream buffer. It will fire up as soon as the kernel
    // finishes execution.
    auto L = [&](handler &ServiceCGH) {
      Stream->generateFlushCommand(ServiceCGH);
    };
    detail::type_erased_cgfo_ty CGF{L};
    detail::EventImplPtr FlushEvent =
        submit_impl(CGF, /*CallerNeedsEvent*/ true, Loc, IsTopCodeLoc, {});
    if (EventImpl)
      EventImpl->attachEventToCompleteWeak(FlushEvent);
    if (!isInOrder()) {
      // For in-order queue, the dependencies will be tracked by LastEvent
      registerStreamServiceEvent(FlushEvent);
    }
  }

  // TODO Avoid event creation in the first place if it's not needed
  return CallerNeedsEvent ? std::move(EventImpl) : nullptr;
}

EventImplPtr queue_impl::submit_kernel_scheduler_bypass(
    KernelData &KData, std::vector<detail::EventImplPtr> &DepEvents,
    bool EventNeeded, detail::kernel_impl *KernelImplPtr,
    detail::kernel_bundle_impl *KernelBundleImpPtr,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  std::vector<ur_event_handle_t> RawEvents;

  // TODO checking the size of the events vector and avoiding the call is
  // more efficient here at this point
  if (DepEvents.size() > 0) {
    RawEvents = detail::Command::getUrEvents(DepEvents, this, false);
  }

  bool DiscardEvent = !EventNeeded && isInOrder();
  std::shared_ptr<detail::event_impl> ResultEvent =
      DiscardEvent ? nullptr : detail::event_impl::create_device_event(*this);

  auto EnqueueKernel = [&]() {
#ifdef XPTI_ENABLE_INSTRUMENTATION
    XPTIEventPtr CmdTraceEvent;
    uint64_t InstanceID = 0;
    uint8_t StreamID = 0;
    // Only enable instrumentation if there are subscribes to the SYCL
    // stream
    const bool xptiEnabled = xptiTraceEnabled();
    if (xptiEnabled) {
      StreamID = detail::getActiveXPTIStreamID();
      std::tie(CmdTraceEvent, InstanceID) = emitKernelInstrumentationData(
          StreamID, KernelImplPtr, CodeLoc, IsTopCodeLoc,
          *KData.getDeviceKernelInfoPtr(), this, KData.getNDRDesc(),
          KernelBundleImpPtr, KData.getArgs());
      detail::emitInstrumentationGeneral(StreamID, InstanceID,
                                         CmdTraceEvent.get(),
                                         xpti::trace_task_begin, nullptr);
    }
#endif
    const detail::RTDeviceBinaryImage *BinImage = nullptr;
    if (detail::SYCLConfig<detail::SYCL_JIT_AMDGCN_PTX_KERNELS>::get()) {
      BinImage = detail::retrieveKernelBinary(*this, KData.getKernelName());
      assert(BinImage && "Failed to obtain a binary image.");
    }
    enqueueImpKernel(*this, KData.getNDRDesc(), KData.getArgs(),
                     KernelBundleImpPtr, KernelImplPtr,
                     *KData.getDeviceKernelInfoPtr(), RawEvents,
                     ResultEvent.get(), nullptr, KData.getKernelCacheConfig(),
                     KData.isCooperative(), KData.usesClusterLaunch(),
                     KData.getKernelWorkGroupMemorySize(), BinImage,
                     KData.getKernelFuncPtr());
#ifdef XPTI_ENABLE_INSTRUMENTATION
    if (xptiEnabled) {
      // Emit signal only when event is created
      if (!DiscardEvent) {
        detail::emitInstrumentationGeneral(
            StreamID, InstanceID, CmdTraceEvent.get(), xpti::trace_signal,
            static_cast<const void *>(ResultEvent->getHandle()));
      }
      detail::emitInstrumentationGeneral(StreamID, InstanceID,
                                         CmdTraceEvent.get(),
                                         xpti::trace_task_end, nullptr);
    }
#endif
  };

  if (DiscardEvent) {
    EnqueueKernel();
  } else {
    ResultEvent->setWorkerQueue(weak_from_this());
    ResultEvent->setPotentiallyNativeRecorded(
        getContextImpl().isNativeRecordingActive());
    ResultEvent->setStateIncomplete();
    ResultEvent->setSubmissionTime();

    EnqueueKernel();
    ResultEvent->setEnqueued();
    // connect returned event with dependent events
    if (!isInOrder()) {
      ResultEvent->getPreparedDepsEvents() = DepEvents;
      // ResultEvent is local for current thread, no need to lock.
      ResultEvent->cleanDepEventsThroughOneLevelUnlocked();
    }
  }

  return ResultEvent;
}

EventImplPtr queue_impl::submit_barrier_scheduler_bypass(
    std::vector<detail::EventImplPtr> &&DepEvents, detail::CGType BarrierType,
    bool EventNeeded, const EventImplPtr &EventForReuse) {

  // EventForReuse can only be set for BarrierType equal to CGType::Barrier
  // (enqueue_signal_event function)
  assert(!EventForReuse || (EventForReuse && BarrierType == CGType::Barrier));

  if (EventForReuse) {
    // enqueue_signal_event has checked that the previous command of the event
    // is not held by the scheduler, so the lists are no longer its inputs.
    assert((!EventForReuse->getCommand() || EventForReuse->isEnqueued()) &&
           "event of a command held by the scheduler enqueued for signaling");
    // The event moves on to a new command: its wait list is the new
    // command's from now on.
    EventForReuse->cleanupDependencyEvents();
  }

  ur_event_handle_t UREvent =
      EventForReuse ? EventForReuse->getHandleReusable(*this) : nullptr;
  std::vector<ur_event_handle_t> RawDepEvents;

  if (DepEvents.size() > 0) {
    RawDepEvents = detail::Command::getUrEvents(DepEvents, this, false);
  }

  bool DiscardEvent = !EventNeeded && isInOrder();

  EventImplPtr ResEvent = nullptr;

  if (!DiscardEvent || EventForReuse) {
    ResEvent = EventForReuse ? EventForReuse
                             : detail::event_impl::create_device_event(*this);
    if (EventForReuse) {
      ResEvent->setQueue(*this);
    }
    ResEvent->setWorkerQueue(weak_from_this());
    ResEvent->setPotentiallyNativeRecorded(
        getContextImpl().isNativeRecordingActive());
    ResEvent->setSubmissionTime();
    ResEvent->setEnqueued();
    ResEvent->setStateIncomplete();
  }

  // We can skip the barrier UR call only if the list of barrier command
  // dependencies, which includes the barrier wait list, is empty (after
  // filtering the UR events).
  if (BarrierType == CGType::BarrierWaitlist && RawDepEvents.empty()) {
    if (!DiscardEvent) {
      ResEvent->setComplete();
    }
    return ResEvent;
  }

  if (BarrierType == CGType::Barrier) {
    if (RawDepEvents.size()) {
      getAdapter().call<UrApiKind::urEnqueueEventsWait>(
          getHandleRef(), RawDepEvents.size(), &RawDepEvents[0], nullptr);
    }

    getAdapter().call<UrApiKind::urEnqueueEventsWaitWithBarrierExt>(
        getHandleRef(), nullptr, 0, nullptr,
        (DiscardEvent && !EventForReuse) ? nullptr : &UREvent);
  } else {
    getAdapter().call<UrApiKind::urEnqueueEventsWaitWithBarrierExt>(
        getHandleRef(), nullptr, RawDepEvents.size(), RawDepEvents.data(),
        DiscardEvent ? nullptr : &UREvent);
  }

  if (EventForReuse) {
    ResEvent->setHandleReusable(UREvent);
  } else {
    if (!DiscardEvent) {
      ResEvent->setHandle(UREvent);
    }
  }

  // connect returned event with dependent events
  if (!DiscardEvent && !isInOrder()) {
    // DepEvents is not used anymore, so can move.
    ResEvent->getPreparedDepsEvents() = std::move(DepEvents);
    // ResultEvent is local for current thread, no need to lock.
    ResEvent->cleanDepEventsThroughOneLevelUnlocked();
  }

  return (DiscardEvent || EventForReuse) ? nullptr : ResEvent;
}

void queue_impl::submit_barrier_graph_external_scheduler_bypass(
    const std::vector<detail::EventImplPtr> &WaitEvents,
    const std::vector<detail::EventImplPtr> &QueueDepEvents) {
  std::vector<ur_event_handle_t> RawQueueDepEvents;
  if (!QueueDepEvents.empty())
    RawQueueDepEvents =
        detail::Command::getUrEvents(QueueDepEvents, this, false);

  if (!RawQueueDepEvents.empty()) {
    getAdapter().call<UrApiKind::urEnqueueEventsWait>(
        getHandleRef(), RawQueueDepEvents.size(), RawQueueDepEvents.data(),
        nullptr);
  }

  std::vector<ur_event_handle_t> RawWaitEvents;
  RawWaitEvents.reserve(WaitEvents.size());
  for (const EventImplPtr &Event : WaitEvents)
    RawWaitEvents.push_back(Event->materializeGraphExternalEvent(*this));

  auto Graph = ext_oneapi_get_graph_impl();
  ur_exp_enqueue_ext_properties_t Properties{
      UR_STRUCTURE_TYPE_EXP_ENQUEUE_EXT_PROPERTIES, nullptr,
      UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL};
  getAdapter().call<UrApiKind::urEnqueueEventsWaitWithBarrierExt>(
      getHandleRef(), &Properties, RawWaitEvents.size(),
      RawWaitEvents.empty() ? nullptr : RawWaitEvents.data(), nullptr);

  Graph->addGraphExternalWaitEvents(WaitEvents);
}

void queue_impl::submit_barrier_graph_external_direct(
    sycl::span<const event> WaitEvents, const EventImplPtr &SignalEvent) {
  if (!getContextImpl().supportsGraphExternalEvents()) {
    throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                          "graph_external events are not supported by the "
                          "devices of the queue's context.");
  }

  if (WaitEvents.empty() && !SignalEvent)
    return;

  const char *NotEnqueuedErrorMsg =
      "An event cannot be enqueued for signaling or waiting "
      "behind a command which is not enqueued in the backend.";

  std::vector<detail::EventImplPtr> WaitEventImpls;
  WaitEventImpls.reserve(WaitEvents.size());
  for (const event &Event : WaitEvents)
    WaitEventImpls.emplace_back(detail::getSyclObjImpl(Event));

  if (!detail::Scheduler::areEventsSafeForSchedulerBypass(WaitEventImpls,
                                                          getContextImpl())) {
    throw sycl::exception(sycl::make_error_code(errc::invalid),
                          NotEnqueuedErrorMsg);
  }

  auto SubmitExternalFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    if (!detail::Scheduler::areEventsSafeForSchedulerBypass(CGData.MEvents,
                                                            getContextImpl())) {
      throw sycl::exception(sycl::make_error_code(errc::invalid),
                            NotEnqueuedErrorMsg);
    }
    if (hasCommandGraph()) {
      throw sycl::exception(
          sycl::make_error_code(errc::feature_not_supported),
          "graph_external events are not supported on a queue "
          "which is recording a non-native graph.");
    }
    if (!getContextImpl().isNativeRecordingActive() || !isNativeRecording()) {
      throw sycl::exception(sycl::make_error_code(errc::invalid),
                            "graph_external events are only supported "
                            "with native recording.");
    } else if (!isInOrder()) {
      // Additional handling is required to implement support with
      // out-of-order queue which is dependent on native recording
      // supporting it first.
      throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                            "graph_external events are only supported "
                            "with in-order queues.");
    }
    if (SignalEvent) {
      throw sycl::exception(sycl::make_error_code(errc::feature_not_supported),
                            "graph_external signal is not yet implemented.");
    }

    submit_barrier_graph_external_scheduler_bypass(WaitEventImpls,
                                                   CGData.MEvents);
    return {nullptr, /*SchedulerBypass*/ true};
  };

  submit_direct(/*CallerNeedsEvent*/ false, {}, SubmitExternalFunc,
                SignalEvent ? CGType::Barrier : CGType::BarrierWaitlist,
                /*InsertBarrierForInOrderCommand*/ false);
}

EventImplPtr queue_impl::submit_barrier_direct_impl(
    sycl::span<const event> DepEvents, detail::CGType BarrierType,
    const detail::code_location &CodeLoc, bool CallerNeedsEvent,
    const EventImplPtr &EventForReuse) {
  auto SubmitBarrierFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    bool SchedulerBypass = !getCommandGraph() &&
                           detail::Scheduler::areEventsSafeForSchedulerBypass(
                               CGData.MEvents, getContextImpl());

    if (SchedulerBypass) {
      return {submit_barrier_scheduler_bypass(std::move(CGData.MEvents),
                                              BarrierType, CallerNeedsEvent,
                                              EventForReuse),
              /*SchedulerBypass*/ true};
    }

    if (EventForReuse || !CallerNeedsEvent) {
      // Current limitation: reusable events require scheduler bypass so that
      // the barrier can be submitted directly to the backend with the reusable
      // event's handle as the output event. Scheduler bypass is not possible
      // when dependencies include host tasks or cross-context dependencies.
      //
      // This limitation applies to both: enqueue_signal_event and
      // enqueue_wait_event(s).
      //
      // The !CallerNeedsEvent condition is used to detect the
      // enqueue_wait_event(s) function calls.
      throw sycl::exception(
          sycl::make_error_code(errc::invalid),
          "An event cannot be enqueued for signaling or waiting "
          "behind a command which is not enqueued in the backend.");
    }

    std::unique_ptr<detail::CG> CommandGroup;

    if (auto GraphImpl = getCommandGraph(); GraphImpl) {
      CommandGroup.reset(
          new detail::CG(detail::CGType::Barrier, std::move(CGData), CodeLoc));

      return {this->submit_command_to_graph(
                  *getCommandGraph(), std::move(CommandGroup), CGType::Barrier),
              false};
    }

    CommandGroup.reset(
        new detail::CGBarrier(ext::oneapi::experimental::event_mode_enum::none,
                              std::move(CGData), BarrierType, CodeLoc));

    return {detail::Scheduler::getInstance().addCG(std::move(CommandGroup),
                                                   *this, true),
            /*SchedulerBypass*/ false};
  };

  return submit_direct(CallerNeedsEvent, DepEvents, SubmitBarrierFunc,
                       BarrierType,
                       /*InsertBarrierForInOrderCommand*/ false);
}

EventImplPtr
queue_impl::makeEnqueuedEvent(ur_event_handle_t UREvent,
                              std::vector<detail::EventImplPtr> &&DepEvents) {
  EventImplPtr ResEvent = detail::event_impl::create_device_event(*this);
  ResEvent->setWorkerQueue(weak_from_this());
  ResEvent->setPotentiallyNativeRecorded(
      getContextImpl().isNativeRecordingActive());
  ResEvent->setStateIncomplete();
  ResEvent->setSubmissionTime();
  ResEvent->setHandle(UREvent);
  ResEvent->setEnqueued();

  // Connect the returned event with the dependent events.
  if (!isInOrder()) {
    ResEvent->getPreparedDepsEvents() = std::move(DepEvents);
    // ResEvent is local for the current thread, no need to lock.
    ResEvent->cleanDepEventsThroughOneLevelUnlocked();
  }

  return ResEvent;
}

EventImplPtr queue_impl::submit_async_alloc_scheduler_bypass(
    ur_event_handle_t UREvent, std::vector<detail::EventImplPtr> &&DepEvents,
    bool EventNeeded) {
  // The allocation itself, together with its dependencies, has already been
  // enqueued to the backend by the caller, because the pointer has to be
  // returned to the user immediately. Only the event of that enqueue has to be
  // wrapped into an event_impl here.
  if (!EventNeeded && isInOrder()) {
    assert(!UREvent && "An event was requested for a discarded allocation.");
    return nullptr;
  }
  return makeEnqueuedEvent(UREvent, std::move(DepEvents));
}

EventImplPtr queue_impl::submit_async_free_scheduler_bypass(
    void *Ptr, std::vector<detail::EventImplPtr> &&DepEvents,
    bool EventNeeded) {
  std::vector<ur_event_handle_t> RawEvents;
  if (DepEvents.size() > 0)
    RawEvents = detail::Command::getUrEvents(DepEvents, this, false);

  const bool DiscardEvent = !EventNeeded && isInOrder();

  ur_event_handle_t UREvent = nullptr;
  getAdapter().call<sycl::errc::runtime, UrApiKind::urEnqueueUSMFreeExp>(
      getHandleRef(), nullptr, Ptr, RawEvents.size(), RawEvents.data(),
      DiscardEvent ? nullptr : &UREvent);

  return DiscardEvent ? nullptr
                      : makeEnqueuedEvent(UREvent, std::move(DepEvents));
}

void *
queue_impl::submit_async_malloc_direct(ur_usm_pool_handle_t Pool, size_t Size,
                                       const detail::code_location &CodeLoc) {
  void *Alloc = nullptr;

  auto SubmitAllocFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    // The asynchronous allocation has to be enqueued right away, because the
    // pointer must be returned to the caller immediately. Dependencies which
    // cannot be expressed to the backend directly (host tasks, cross-context
    // events) are handled by the scheduler through a no-op command group
    // below, in the same way as in the handler-based path.
    const bool SchedulerBypass =
        detail::Scheduler::areEventsSafeForSchedulerBypass(CGData.MEvents,
                                                           getContextImpl());
    // Nothing would take ownership of the event of the allocation on an
    // in-order queue, which does not need it for ordering either.
    const bool DiscardEvent = SchedulerBypass && isInOrder();

    std::vector<ur_event_handle_t> RawEvents;
    if (CGData.MEvents.size() > 0)
      RawEvents = detail::Command::getUrEvents(CGData.MEvents, this, false);

    ur_event_handle_t UREvent = nullptr;
    getAdapter()
        .call<sycl::errc::runtime, UrApiKind::urEnqueueUSMDeviceAllocExp>(
            getHandleRef(), Pool, Size, nullptr, RawEvents.size(),
            RawEvents.data(), &Alloc, DiscardEvent ? nullptr : &UREvent);

    if (!SchedulerBypass) {
      // The command group is a no-op, it only carries the event of the
      // allocation which has already been enqueued above.
      std::unique_ptr<detail::CG> CommandGroup(
          new detail::CGAsyncAlloc(UREvent, std::move(CGData), CodeLoc));
      return {detail::Scheduler::getInstance().addCG(std::move(CommandGroup),
                                                     *this, true),
              /*SchedulerBypass*/ false};
    }

    return {submit_async_alloc_scheduler_bypass(UREvent,
                                                std::move(CGData.MEvents),
                                                /*EventNeeded*/ false),
            /*SchedulerBypass*/ true};
  };

  submit_direct(/*CallerNeedsEvent*/ false, /*DepEvents*/ {}, SubmitAllocFunc,
                detail::CGType::AsyncAlloc,
                /*InsertBarrierForInOrderCommand*/ false);

  return Alloc;
}

void queue_impl::submit_async_free_direct(
    void *Ptr, const detail::code_location &CodeLoc) {
  auto SubmitFreeFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    if (!detail::Scheduler::areEventsSafeForSchedulerBypass(CGData.MEvents,
                                                            getContextImpl())) {
      std::unique_ptr<detail::CG> CommandGroup(
          new detail::CGAsyncFree(Ptr, std::move(CGData), CodeLoc));
      return {detail::Scheduler::getInstance().addCG(std::move(CommandGroup),
                                                     *this, true),
              /*SchedulerBypass*/ false};
    }

    return {submit_async_free_scheduler_bypass(Ptr, std::move(CGData.MEvents),
                                               /*EventNeeded*/ false),
            /*SchedulerBypass*/ true};
  };

  submit_direct(/*CallerNeedsEvent*/ false, /*DepEvents*/ {}, SubmitFreeFunc,
                detail::CGType::AsyncFree,
                /*InsertBarrierForInOrderCommand*/ false);
}

bool queue_impl::isNativeRecording() const {
  bool IsGraphCaptureEnabled = false;
  ur_result_t Result =
      getAdapter().call_nocheck<UrApiKind::urQueueIsGraphCaptureEnabledExp>(
          MQueue, &IsGraphCaptureEnabled);
  return Result == UR_RESULT_SUCCESS && IsGraphCaptureEnabled;
}

queue_impl::NativeRecordingResult
queue_impl::beginNativeRecording(ur_exp_graph_handle_t Graph) {
  NativeRecordingResult BeginResult;
  BeginResult.Result =
      getAdapter().call_nocheck<UrApiKind::urQueueBeginCaptureIntoGraphExp>(
          MQueue, Graph);
  BeginResult.RecordingActive = BeginResult.Result == UR_RESULT_SUCCESS;
  if (BeginResult.RecordingActive) {
    getContextImpl().nativeRecordingBegan();
  }
  return BeginResult;
}

void queue_impl::beginRecordingGraph(
    ext::oneapi::experimental::detail::graph_impl &Graph) {
  std::scoped_lock<std::mutex, std::shared_mutex> Lock{MMutex, Graph.MMutex};
  Graph.beginRecordingBothLocksHeld(*this);
}

queue_impl::NativeRecordingResult queue_impl::endNativeRecording() {
  std::lock_guard<std::mutex> Lock(MMutex);
  NativeRecordingResult EndResult;
  EndResult.Result =
      getAdapter().call_nocheck<UrApiKind::urQueueEndGraphCaptureExp>(
          MQueue, &EndResult.CapturedGraph);
  EndResult.RecordingActive =
      EndResult.Result != UR_RESULT_SUCCESS && isNativeRecording();
  if (!EndResult.RecordingActive) {
    getContextImpl().nativeRecordingEnded();
  }
  return EndResult;
}

ext::oneapi::experimental::queue_state
queue_impl::ext_oneapi_get_state_impl() const {
  // A graph may either be recording at the SYCL level or recording at a lower
  // level API (e.g. UR)
  if (hasCommandGraph() || isNativeRecording()) {
    return ext::oneapi::experimental::queue_state::recording;
  }
  return ext::oneapi::experimental::queue_state::executing;
}

std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
queue_impl::ext_oneapi_get_graph_impl() const {
  auto Graph = getCommandGraph();
  if (!Graph && isNativeRecording()) {
    ur_exp_graph_handle_t UrGraphHandle = nullptr;
    ur_result_t Result =
        getAdapter().call_nocheck<UrApiKind::urQueueGetGraphExp>(
            MQueue, &UrGraphHandle);

    if (Result == UR_RESULT_SUCCESS) {
      Graph = getContextImpl().getNativeGraph(UrGraphHandle);
    } else if (Result != UR_RESULT_ERROR_INVALID_OPERATION) {
      throw sycl::detail::set_ur_error(
          sycl::exception(make_error_code(errc::runtime),
                          "Failed to query native UR graph from queue: " +
                              sycl::detail::codeToString(Result)),
          Result);
    }
  }
  if (!Graph) {
    throw sycl::exception(
        make_error_code(errc::invalid),
        "ext_oneapi_get_graph() can only be called on recording queues.");
  }
  return Graph;
}

EventImplPtr queue_impl::submit_command_to_graph(
    ext::oneapi::experimental::detail::graph_impl &GraphImpl,
    std::unique_ptr<detail::CG> CommandGroup, sycl::detail::CGType CGType,
    sycl::ext::oneapi::experimental::node_type UserFacingNodeType) {
  auto EventImpl = detail::event_impl::create_completed_host_event();
  EventImpl->setSubmittedQueue(this);
  ext::oneapi::experimental::detail::node_impl *NodeImpl = nullptr;

  // GraphImpl is read and written in this scope so we lock this graph
  // with full priviledges.
  ext::oneapi::experimental::detail::graph_impl::WriteLock Lock(
      GraphImpl.MMutex);

  ext::oneapi::experimental::node_type NodeType =
      UserFacingNodeType != ext::oneapi::experimental::node_type::empty
          ? UserFacingNodeType
          : ext::oneapi::experimental::detail::getNodeTypeFromCG(CGType);

  // Create a new node in the graph representing this command-group
  if (isInOrder()) {
    // In-order queues create implicit linear dependencies between nodes.
    // Find the last node added to the graph from this queue, so our new
    // node can set it as a predecessor.
    std::vector<ext::oneapi::experimental::detail::node_impl *> Deps;
    if (ext::oneapi::experimental::detail::node_impl *DependentNode =
            GraphImpl.getLastInorderNode(this)) {
      Deps.push_back(DependentNode);
    }
    NodeImpl = &GraphImpl.add(NodeType, std::move(CommandGroup), Deps);

    // If we are recording an in-order queue remember the new node, so it
    // can be used as a dependency for any more nodes recorded from this
    // queue.
    GraphImpl.setLastInorderNode(*this, *NodeImpl);
  } else {
    ext::oneapi::experimental::detail::node_impl *LastBarrierRecordedFromQueue =
        GraphImpl.getBarrierDep(weak_from_this());
    std::vector<ext::oneapi::experimental::detail::node_impl *> Deps;

    if (LastBarrierRecordedFromQueue) {
      Deps.push_back(LastBarrierRecordedFromQueue);
    }
    NodeImpl = &GraphImpl.add(NodeType, std::move(CommandGroup), Deps);

    if (NodeImpl->MCGType == sycl::detail::CGType::Barrier) {
      GraphImpl.setBarrierDep(weak_from_this(), *NodeImpl);
    }
  }

  // Associate an event with this new node and return the event.
  GraphImpl.addEventForNode(EventImpl, *NodeImpl);

  return EventImpl;
}

EventImplPtr queue_impl::submit_kernel_direct_impl(
    const NDRDescT &NDRDesc, detail::HostKernelRefBase &HostKernel,
    detail::DeviceKernelInfo *DeviceKernelInfo, bool CallerNeedsEvent,
    sycl::span<const event> DepEvents,
    const detail::KernelPropertyHolderStructTy &Props,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {

  GlobalHandler::throwIfShutdownStarted();

  KernelData KData;

  KData.setDeviceKernelInfoPtr(DeviceKernelInfo);
  KData.setNDRDesc(NDRDesc);

  // Validate and set kernel launch properties.
  KData.validateAndSetKernelLaunchProperties(Props, hasCommandGraph(),
                                             getDeviceImpl());

  if (!Props.get<sycl::ext::oneapi::experimental::work_group_scratch_size>()
           ->MProperty &&
      DeviceKernelInfo->getWorkGroupDynamicLocalMem())
    throw sycl::exception(
        sycl::make_error_code(sycl::errc::memory_allocation),
        "Kernel allocates work group scratch memory but an allocation size "
        "has not been specified through the work_group_scratch_size property!");

  auto SubmitKernelFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    bool SchedulerBypass =
        (CGData.MEvents.size() > 0
             ? detail::Scheduler::areEventsSafeForSchedulerBypass(
                   CGData.MEvents, getContextImpl())
             : true) &&
        !hasCommandGraph();
    if (SchedulerBypass) {
      // No need to copy/move the kernel function, so we set
      // the function pointer to the original function
      KData.setKernelFunc(HostKernel.getPtr());

      return {submit_kernel_scheduler_bypass(KData, CGData.MEvents,
                                             CallerNeedsEvent, nullptr, nullptr,
                                             CodeLoc, IsTopCodeLoc),
              /*SchedulerBypass*/ true};
    }
    std::unique_ptr<detail::CG> CommandGroup;
    std::vector<std::shared_ptr<detail::stream_impl>> StreamStorage;
    std::vector<std::shared_ptr<const void>> AuxiliaryResources;

    std::shared_ptr<detail::HostKernelBase> HostKernelPtr =
        HostKernel.takeOrCopyOwnership();

    // When the kernel function is stored for future use,
    // set the function pointer to the stored function
    KData.setKernelFunc(HostKernelPtr->getPtr());

    KData.extractArgsAndReqsFromLambda();

    // Extract data to move KData
    ur_kernel_cache_config_t KernelCacheConfig = KData.getKernelCacheConfig();
    bool IsCooperative = KData.isCooperative();
    bool UsesClusterLaunch = KData.usesClusterLaunch();
    size_t KernelWorkGroupMemorySize = KData.getKernelWorkGroupMemorySize();

    CommandGroup.reset(new detail::CGExecKernel(
        KData.getNDRDesc(), std::move(HostKernelPtr),
        nullptr, // Kernel
        nullptr, // KernelBundle
        std::move(CGData), std::move(KData).getArgs(),
        *KData.getDeviceKernelInfoPtr(), std::move(StreamStorage),
        std::move(AuxiliaryResources), detail::CGType::Kernel,
        KernelCacheConfig, IsCooperative, UsesClusterLaunch,
        KernelWorkGroupMemorySize, CodeLoc));
    CommandGroup->MIsTopCodeLoc = IsTopCodeLoc;

    if (auto GraphImpl = getCommandGraph(); GraphImpl) {
      return {submit_command_to_graph(*GraphImpl, std::move(CommandGroup),
                                      detail::CGType::Kernel),
              /*SchedulerBypass*/ false};
    }

    return {detail::Scheduler::getInstance().addCG(std::move(CommandGroup),
                                                   *this, true),
            /*SchedulerBypass*/ false};
  };

  return submit_direct(CallerNeedsEvent, DepEvents, SubmitKernelFunc,
                       detail::CGType::Kernel,
                       /*InsertBarrierForInOrderCommand*/ false);
}

namespace {
inline const sycl::detail::KernelArgView &
makeKernelArgView(const sycl::detail::KernelArgView &Arg) {
  return Arg;
}
inline sycl::detail::KernelArgView
makeKernelArgView(const ext::oneapi::experimental::raw_kernel_arg &Arg) {
  namespace syclex_detail = ext::oneapi::experimental::detail;
  return {syclex_detail::RawKernelArgAccess::getData(Arg),
          syclex_detail::RawKernelArgAccess::getSize(Arg),
          syclex_detail::RawKernelArgAccess::isPointer(Arg)
              ? sycl::detail::kernel_param_kind_t::kind_pointer
              : sycl::detail::kernel_param_kind_t::kind_std_layout};
}
} // namespace

template <typename ArgT>
void queue_impl::submit_kernel_args_direct_impl(
    KernelData &KData, const std::shared_ptr<detail::kernel_impl> &KernelImpl,
    sycl::span<const ArgT> Args, const detail::code_location &CodeLoc,
    bool IsTopCodeLoc) {
  GlobalHandler::throwIfShutdownStarted();

  KData.getArgs().reserve(Args.size());

  // The kernel may have come from a bundle, and the bundle has to travel with
  // it the way the handler path lets it: it is what lets enqueueImpKernel
  // initialize the device globals a bundle keeps to itself.
  std::shared_ptr<detail::kernel_bundle_impl> KernelBundleImpl =
      KernelImpl ? KernelImpl->get_kernel_bundle() : nullptr;

  auto SubmitKernelFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    bool SchedulerBypass =
        (CGData.MEvents.size() > 0
             ? detail::Scheduler::areEventsSafeForSchedulerBypass(
                   CGData.MEvents, getContextImpl())
             : true) &&
        !hasCommandGraph();

    // On the bypass path the argument values are read before this call returns,
    // so they can be bound where the caller keeps them. Otherwise the command
    // group outlives the call and they have to be copied into its storage.
    for (size_t I = 0; I < Args.size(); ++I) {
      const sycl::detail::KernelArgView &View = makeKernelArgView(Args[I]);
      // `ArgDesc` holds a `void *` because the kinds that carry an object
      // rather than bytes hand it out as a mutable pointer. These arguments are
      // bytes and this path only ever reads them, hence the cast.
      void *Value = const_cast<void *>(View.MPtr);
      if (!SchedulerBypass) {
        const char *Bytes = static_cast<const char *>(View.MPtr);
        CGData.MArgsStorage.emplace_back(Bytes, Bytes + View.MSize);
        Value = CGData.MArgsStorage.back().data();
      }
      KData.addArg(View.MKind, Value, static_cast<int>(View.MSize),
                   static_cast<int>(I));
    }

    if (SchedulerBypass)
      return {submit_kernel_scheduler_bypass(
                  KData, CGData.MEvents, /*EventNeeded*/ false,
                  KernelImpl.get(), KernelBundleImpl.get(), CodeLoc,
                  IsTopCodeLoc),
              /*SchedulerBypass*/ true};

    // Extract data to move KData
    ur_kernel_cache_config_t KernelCacheConfig = KData.getKernelCacheConfig();
    bool IsCooperative = KData.isCooperative();
    bool UsesClusterLaunch = KData.usesClusterLaunch();
    size_t KernelWorkGroupMemorySize = KData.getKernelWorkGroupMemorySize();

    auto CommandGroup = std::make_unique<detail::CGExecKernel>(
        KData.getNDRDesc(), /*HostKernel*/ nullptr, KernelImpl,
        KernelBundleImpl, std::move(CGData), std::move(KData).getArgs(),
        *KData.getDeviceKernelInfoPtr(),
        std::vector<std::shared_ptr<detail::stream_impl>>{},
        std::vector<std::shared_ptr<const void>>{}, detail::CGType::Kernel,
        KernelCacheConfig, IsCooperative, UsesClusterLaunch,
        KernelWorkGroupMemorySize, CodeLoc);
    CommandGroup->MIsTopCodeLoc = IsTopCodeLoc;

    if (auto GraphImpl = getCommandGraph(); GraphImpl)
      return {submit_command_to_graph(*GraphImpl, std::move(CommandGroup),
                                      detail::CGType::Kernel),
              /*SchedulerBypass*/ false};

    return {detail::Scheduler::getInstance().addCG(std::move(CommandGroup),
                                                   *this, true),
            /*SchedulerBypass*/ false};
  };

  submit_direct(/*CallerNeedsEvent*/ false, /*DepEvents*/ {}, SubmitKernelFunc,
                detail::CGType::Kernel,
                /*InsertBarrierForInOrderCommand*/ false);
}

template <typename ArgT>
void queue_impl::submit_kernel_obj_direct_impl(
    const detail::nd_range_view &RangeView,
    const std::shared_ptr<detail::kernel_impl> &KernelImpl,
    sycl::span<const ArgT> Args, const detail::code_location &CodeLoc,
    bool IsTopCodeLoc) {
  KernelData KData;
  KData.setDeviceKernelInfoPtr(&KernelImpl->getDeviceKernelInfo());
  KData.setNDRDesc(NDRDescT(RangeView));

  // This overload carries no properties, so a kernel that needs work group
  // scratch memory can never have been given a size. The handler path reports
  // that in handler.cpp, so report it here too rather than launching a kernel
  // whose scratch allocation is missing.
  if (KData.getDeviceKernelInfoPtr()->getWorkGroupDynamicLocalMem())
    throw sycl::exception(
        sycl::make_error_code(sycl::errc::memory_allocation),
        "Kernel allocates work group scratch memory but an allocation size "
        "has not been specified through the work_group_scratch_size property!");

  submit_kernel_args_direct_impl(KData, KernelImpl, Args, CodeLoc,
                                 IsTopCodeLoc);
}

void queue_impl::submit_free_function_direct_without_event(
    const detail::nd_range_view &RangeView,
    detail::DeviceKernelInfo *DeviceKernelInfo,
    sycl::span<const sycl::detail::KernelArgView> Args,
    const detail::KernelPropertyHolderStructTy &Props,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  KernelData KData;
  KData.setDeviceKernelInfoPtr(DeviceKernelInfo);
  KData.setNDRDesc(NDRDescT(RangeView));
  KData.validateAndSetKernelLaunchProperties(Props, hasCommandGraph(),
                                             getDeviceImpl());

  if (!Props.get<sycl::ext::oneapi::experimental::work_group_scratch_size>()
           ->MProperty &&
      DeviceKernelInfo->getWorkGroupDynamicLocalMem())
    throw sycl::exception(
        sycl::make_error_code(sycl::errc::memory_allocation),
        "Kernel allocates work group scratch memory but an allocation size "
        "has not been specified through the work_group_scratch_size property!");

  // A free function kernel is resolved by name, like a kernel function object
  // on the submit_kernel_direct path, so there is no kernel object to pass.
  submit_kernel_args_direct_impl(KData, /*KernelImpl*/ nullptr, Args, CodeLoc,
                                 IsTopCodeLoc);
}

void queue_impl::submit_kernel_obj_direct_without_event(
    const detail::nd_range_view &RangeView,
    const std::shared_ptr<detail::kernel_impl> &KernelImpl,
    sycl::span<const sycl::detail::KernelArgView> Args,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  submit_kernel_obj_direct_impl(RangeView, KernelImpl, Args, CodeLoc,
                                IsTopCodeLoc);
}

void queue_impl::submit_kernel_obj_direct_without_event(
    const detail::nd_range_view &RangeView,
    const std::shared_ptr<detail::kernel_impl> &KernelImpl,
    sycl::span<const ext::oneapi::experimental::raw_kernel_arg> Args,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  submit_kernel_obj_direct_impl(RangeView, KernelImpl, Args, CodeLoc,
                                IsTopCodeLoc);
}

EventImplPtr queue_impl::submit_graph_direct_impl(
    std::shared_ptr<ext::oneapi::experimental::detail::exec_graph_impl>
        ExecGraph,
    bool CallerNeedsEvent, sycl::span<const event> DepEvents,
    [[maybe_unused]] const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  GlobalHandler::throwIfShutdownStarted();

  bool EventNeeded =
      CallerNeedsEvent || ExecGraph->containsHostTask() || !isInOrder();
  auto SubmitGraphFunc = [&](detail::CG::StorageInitHelper &&CGData)
      -> std::pair<EventImplPtr, bool> {
    if (auto ParentGraph = getCommandGraph(); ParentGraph) {
      std::unique_ptr<detail::CG> CommandGroup;
      {
        ext::oneapi::experimental::detail::graph_impl::ReadLock ExecLock(
            ExecGraph->MMutex);
        CGData.MRequirements = ExecGraph->getRequirements();
      }
      // Here we are using the CommandGroup without passing a CommandBuffer to
      // pass the exec_graph_impl and event dependencies. Since this subgraph
      // CG will not be executed this is fine.
      CommandGroup.reset(new sycl::detail::CGExecCommandBuffer(
          nullptr, ExecGraph, std::move(CGData)));
      CommandGroup->MIsTopCodeLoc = IsTopCodeLoc;
      return {submit_command_to_graph(*ParentGraph, std::move(CommandGroup),
                                      detail::CGType::ExecCommandBuffer),
              /*SchedulerBypass*/ false};
    } else {
      return ExecGraph->enqueue(*this, std::move(CGData), EventNeeded);
    }
  };
  // If the graph contains a host task, we may need to insert a barrier prior
  // to submission to ensure correct ordering with in-order queues.
  return submit_direct(CallerNeedsEvent, DepEvents, SubmitGraphFunc,
                       detail::CGType::ExecCommandBuffer,
                       ExecGraph->containsHostTask());
}

template <typename SubmitCommandFuncType>
detail::EventImplPtr queue_impl::submit_direct(
    bool CallerNeedsEvent, sycl::span<const event> DepEvents,
    SubmitCommandFuncType &SubmitCommandFunc, detail::CGType Type,
    bool InsertBarrierForInOrderCommand) {
  detail::CG::StorageInitHelper CGData;
  std::unique_lock<std::mutex> Lock(MMutex);
  const bool inOrder = isInOrder();

  NestedCallsTracker tracker;

  // Sync with an external event
  std::optional<event> ExternalEvent = popExternalEvent();
  if (ExternalEvent) {
    registerEventDependency</*LockQueue*/ false>(
        getSyclObjImpl(*ExternalEvent), CGData.MEvents, this, getContextImpl(),
        getDeviceImpl(), hasCommandGraph() ? getCommandGraph().get() : nullptr);
  }

  auto &Deps = hasCommandGraph() ? MExtGraphDeps : MDefaultGraphDeps;

  // Sync with the last event for in order queue
  EventImplPtr &LastEvent = Deps.LastEventPtr;
  if (inOrder && LastEvent) {
    registerEventDependency</*LockQueue*/ false>(
        LastEvent, CGData.MEvents, this, getContextImpl(), getDeviceImpl(),
        hasCommandGraph() ? getCommandGraph().get() : nullptr);
  } else if (inOrder && !MEmpty.load(std::memory_order_acquire) &&
             InsertBarrierForInOrderCommand) {
    // A barrier is injected to ensure ordering with prior commands
    auto ResEvent = insertHelperBarrier();
    registerEventDependency</*LockQueue*/ false>(
        ResEvent, CGData.MEvents, this, getContextImpl(), getDeviceImpl(),
        hasCommandGraph() ? getCommandGraph().get() : nullptr);
  }

  for (event e : DepEvents) {
    registerEventDependency</*LockQueue*/ false>(
        getSyclObjImpl(e), CGData.MEvents, this, getContextImpl(),
        getDeviceImpl(), hasCommandGraph() ? getCommandGraph().get() : nullptr);
  }

  // Barrier and un-enqueued commands synchronization for out or order queue
  if (!inOrder) {
    MMissedCleanupRequests.unset(
        [&](MissedCleanupRequestsType &MissedCleanupRequests) {
          for (auto &UpdatedGraph : MissedCleanupRequests)
            doUnenqueuedCommandCleanup(UpdatedGraph);
          MissedCleanupRequests.clear();
        });

    if (Type == CGType::Barrier && !Deps.UnenqueuedCmdEvents.empty()) {
      for (const EventImplPtr &Event : Deps.UnenqueuedCmdEvents) {
        CGData.MEvents.push_back(Event);
      }
    }

    if (Deps.LastBarrier && !Deps.LastBarrier->isEnqueued()) {
      CGData.MEvents.push_back(Deps.LastBarrier);
    }
  }

  // Used by queue_empty() and getLastEvent()
  MEmpty.store(false, std::memory_order_release);

  auto [EventImpl, SchedulerBypass] = SubmitCommandFunc(std::move(CGData));

  // Synchronize with the "no last event mode", used by the handler-based
  // kernel submit path
  MNoLastEventMode.store(inOrder && SchedulerBypass, std::memory_order_relaxed);

  // Sync with the last event for in order queue. For scheduler-bypass flow,
  // the ordering is done at the layers below the SYCL runtime,
  // but for the scheduler-based flow, it needs to be done here, as the
  // scheduler handles host task submissions.
  if (inOrder) {
    LastEvent = SchedulerBypass ? nullptr : EventImpl;
  }

  // Barrier and un-enqueued commands synchronization for out or order queue.
  // The event must also be stored for future wait calls.
  if (!inOrder) {
    if (Type == CGType::Barrier || Type == CGType::BarrierWaitlist) {
      Deps.LastBarrier = EventImpl;
      Deps.UnenqueuedCmdEvents.clear();
    } else if (!EventImpl->isEnqueued()) {
      Deps.UnenqueuedCmdEvents.push_back(EventImpl);
    }
    addEventUnlocked(EventImpl);
  }

  return CallerNeedsEvent ? std::move(EventImpl) : nullptr;
}

template <typename HandlerFuncT>
EventImplPtr queue_impl::submitWithHandler(const std::vector<event> &DepEvents,
                                           bool CallerNeedsEvent,
                                           HandlerFuncT HandlerFunc) {
  auto L = [&](handler &CGH) {
    CGH.depends_on(DepEvents);
    HandlerFunc(CGH);
  };
  detail::type_erased_cgfo_ty CGF{L};

  const bool ReturnEvent = CallerNeedsEvent || !isInOrder();
  EventImplPtr EventImpl =
      submit_impl(CGF, ReturnEvent, /*CodeLoc*/ {}, /*IsTopCodeLoc*/ true,
                  /*SubmissionInfo*/ {});
  assert(ReturnEvent == !!EventImpl);
  return EventImpl;
}

template <typename HandlerFuncT, typename MemOpFuncT, typename... MemOpArgTs>
EventImplPtr
queue_impl::submitMemOpHelper(const std::vector<event> &DepEvents,
                              bool CallerNeedsEvent, HandlerFuncT HandlerFunc,
                              MemOpFuncT MemOpFunc, MemOpArgTs &&...MemOpArgs) {
  // We need to submit command and update the last event under same lock if we
  // have in-order queue.
  {
    std::unique_lock<std::mutex> Lock(MMutex, std::defer_lock);

    std::vector<event> MutableDepEvents;
    const std::vector<event> &ExpandedDepEvents =
        getExtendDependencyList(DepEvents, MutableDepEvents, Lock);

    MEmpty = false;

    // If we have a command graph set we need to capture the op through the
    // handler rather than by-passing the scheduler.
    if (MGraph.expired() && Scheduler::areEventsSafeForSchedulerBypass(
                                ExpandedDepEvents, *MContext)) {
      auto isNoEventsMode = trySwitchingToNoEventsMode();
      if (!CallerNeedsEvent && isNoEventsMode) {
        NestedCallsTracker tracker;
        MemOpFunc(std::forward<MemOpArgTs>(MemOpArgs)...,
                  getUrEvents(ExpandedDepEvents),
                  /*UrEvent*/ nullptr);

        return nullptr;
      }

      EventImplPtr ResEventImpl = prepareSYCLEventAssociatedWithQueue(*this);
      {
        NestedCallsTracker tracker;
        ur_event_handle_t UREvent = nullptr;
        ResEventImpl->setSubmissionTime();
        ResEventImpl->setPotentiallyNativeRecorded(
            getContextImpl().isNativeRecordingActive());
        MemOpFunc(std::forward<MemOpArgTs>(MemOpArgs)...,
                  getUrEvents(ExpandedDepEvents), &UREvent);
        ResEventImpl->setHandle(UREvent);
        ResEventImpl->setEnqueued();
        // connect returned event with dependent events
        if (!isInOrder()) {
          std::vector<EventImplPtr> &ExpandedDepEventImplPtrs =
              ResEventImpl->getPreparedDepsEvents();
          ExpandedDepEventImplPtrs.reserve(ExpandedDepEvents.size());
          for (const event &DepEvent : ExpandedDepEvents)
            ExpandedDepEventImplPtrs.push_back(
                detail::getSyclObjImpl(DepEvent));

          // ResEventImpl is local for current thread, no need to lock.
          ResEventImpl->cleanDepEventsThroughOneLevelUnlocked();
        }
      }

      if (isInOrder() && !isNoEventsMode) {
        auto &EventToStoreIn = MGraph.expired() ? MDefaultGraphDeps.LastEventPtr
                                                : MExtGraphDeps.LastEventPtr;
        EventToStoreIn = ResEventImpl;
      }

      return ResEventImpl;
    }
  }
  return submitWithHandler(DepEvents, CallerNeedsEvent, HandlerFunc);
}

#ifdef XPTI_ENABLE_INSTRUMENTATION
void *queue_impl::instrumentationProlog(const detail::code_location &CodeLoc,
                                        std::string &Name,
                                        xpti::stream_id_t StreamID,
                                        uint64_t &IId) {
  void *TraceEvent = nullptr;
  constexpr uint16_t NotificationTraceType = xpti::trace_wait_begin;
  if (!xptiCheckTraceEnabled(StreamID, NotificationTraceType))
    return TraceEvent;

  xpti_tracepoint_t *Event;
  // We try to create a unique string for the wait() call by combining it with
  // the queue address
  xpti::utils::StringHelper NG;
  Name = NG.nameWithAddress<queue_impl *>("queue.wait", this);

  bool HasSourceInfo = CodeLoc.fileName() != nullptr;
  // wait() calls could be at different user-code locations; We create a new
  // event based on the code location info and if this has been seen before, a
  // previously created event will be returned.
  if (HasSourceInfo) {
    Event = xptiCreateTracepoint(CodeLoc.functionName(), CodeLoc.fileName(),
                                 CodeLoc.lineNumber(), CodeLoc.columnNumber(),
                                 (void *)this);
  } else {
    Event = xptiCreateTracepoint(Name.c_str(), nullptr, 0, 0, (void *)this);
  }

  IId = xptiGetUniqueId();
  auto WaitEvent = Event->event_ref();
  if (detail::GSYCLStreamDetailLevel >=
          xpti::stream_detail_level_t::XPTI_STREAM_DETAIL_LEVEL_NORMAL ||
      isDebugStream(StreamID)) {
    xpti::addMetadata(WaitEvent, "sycl_device_type", queueDeviceToString(this));
  }
  // Full metadata is added only at VERBOSE level or if subscribing to
  // sycl.debug stream.
  if (detail::GSYCLStreamDetailLevel >=
          xpti::stream_detail_level_t::XPTI_STREAM_DETAIL_LEVEL_VERBOSE ||
      isDebugStream(StreamID)) {
    if (HasSourceInfo) {
      xpti::addMetadata(WaitEvent, "sym_function_name", CodeLoc.functionName());
      xpti::addMetadata(WaitEvent, "sym_source_file_name", CodeLoc.fileName());
      xpti::addMetadata(WaitEvent, "sym_line_no",
                        static_cast<xpti::object_id_t>((CodeLoc.lineNumber())));
      xpti::addMetadata(
          WaitEvent, "sym_column_no",
          static_cast<xpti::object_id_t>((CodeLoc.columnNumber())));
    }
  }
  xptiNotifySubscribers(StreamID, xpti::trace_wait_begin, nullptr, WaitEvent,
                        IId, static_cast<const void *>(Name.c_str()));
  TraceEvent = (void *)WaitEvent;

  return TraceEvent;
}

void queue_impl::instrumentationEpilog(void *TelemetryEvent, std::string &Name,
                                       xpti::stream_id_t StreamID,
                                       uint64_t IId) {
  constexpr uint16_t NotificationTraceType = xpti::trace_wait_end;
  if (!(xptiCheckTraceEnabled(StreamID, NotificationTraceType) &&
        TelemetryEvent))
    return;
  // Close the wait() scope
  xpti::trace_event_data_t *TraceEvent =
      (xpti::trace_event_data_t *)TelemetryEvent;
  xptiNotifySubscribers(StreamID, NotificationTraceType, nullptr, TraceEvent,
                        IId, static_cast<const void *>(Name.c_str()));
}

#endif // XPTI_ENABLE_INSTRUMENTATION

void queue_impl::wait(const detail::code_location &CodeLoc) {
  (void)CodeLoc;
#ifdef XPTI_ENABLE_INSTRUMENTATION
  void *TelemetryEvent = nullptr;
  uint64_t IId;
  std::string Name;
  uint8_t StreamID = 0;
  const bool xptiEnabled = xptiTraceEnabled();
  if (xptiEnabled) {
    StreamID = detail::getActiveXPTIStreamID();
    TelemetryEvent = instrumentationProlog(CodeLoc, Name, StreamID, IId);
  }
#endif

  if (!MGraph.expired()) {
    throw sycl::exception(make_error_code(errc::invalid),
                          "wait cannot be called for a queue which is "
                          "recording to a command graph.");
  }

  // If there is an external event set, we know we are using an in-order queue
  // and the event is required to finish after the last event in the queue. As
  // such, we can just wait for it and finish.
  std::optional<event> ExternalEvent = popExternalEvent();
  if (ExternalEvent) {
    ExternalEvent->wait();

    // Additionally, we can clean up the event lists that we would have
    // otherwise cleared.
    if (!MEventsWeak.empty()) {
      std::lock_guard<std::mutex> Lock(MMutex);
      MEventsWeak.clear();
    }
    if (!MStreamsServiceEvents.empty()) {
      std::lock_guard<std::mutex> Lock(MStreamsServiceEventsMutex);
      MStreamsServiceEvents.clear();
    }
  }

  if (isInOrder() && !MNoLastEventMode.load(std::memory_order_relaxed)) {
    // if MLastEvent is not null, we need to wait for it
    EventImplPtr LastEvent;
    {
      std::lock_guard<std::mutex> Lock(MMutex);
      LastEvent = MDefaultGraphDeps.LastEventPtr;
    }
    if (LastEvent) {
      LastEvent->wait();
    }
  } else if (!isInOrder()) {
    waitForRuntimeLevelCmdsAndClear();
  }

  getAdapter().call<UrApiKind::urQueueFinish>(getHandleRef());

  if (!isInOrder()) {
    std::vector<EventImplPtr> StreamsServiceEvents;
    {
      std::lock_guard<std::mutex> Lock(MStreamsServiceEventsMutex);
      StreamsServiceEvents.swap(MStreamsServiceEvents);
    }
    for (const EventImplPtr &Event : StreamsServiceEvents)
      Event->wait();
  }

  {
    auto SchedAccess = GlobalHandler::getSchedulerAccess();
    if (Scheduler *Sched = SchedAccess.get()) {
      if (Sched->hasDeferredResources())
        Sched->releaseResources(BlockingT::NON_BLOCKING);
    }
  }

#ifdef XPTI_ENABLE_INSTRUMENTATION
  // There is an early return in instrumentationEpilog() if no subscribers are
  // subscribing to queue.wait().
  if (xptiEnabled) {
    instrumentationEpilog(TelemetryEvent, Name, StreamID, IId);
  }
#endif
}

void queue_impl::constructorNotification() {
#if XPTI_ENABLE_INSTRUMENTATION
  // If there are no subscribers to queue_create, return immediately.
  constexpr uint16_t NotificationTraceType =
      static_cast<uint16_t>(xpti::trace_point_type_t::queue_create);
  if (!anyTraceEnabled(NotificationTraceType))
    return;
  // We do not have CodeLoc for the queue constructor, so we will have to create
  // a queue name with the queue ID to create an event; this step can be avoided
  // by using CodeLoc.
  xpti::utils::StringHelper SH;
  std::string AddrStr = SH.addressAsString<size_t>(MQueueID);
  std::string QueueName = SH.nameWithAddressString("queue", AddrStr);

  xpti_tracepoint_t *Event =
      xptiCreateTracepoint(QueueName.c_str(), nullptr, 0, 0, (void *)this);
  MInstanceID = xptiGetUniqueId();
  xpti_td *TEvent = Event->event_ref();
  // Cache the trace event, stream id and instance IDs for the destructor.
  MTraceEvent = (void *)TEvent;
  if (detail::GSYCLStreamDetailLevel >=
          xpti::stream_detail_level_t::XPTI_STREAM_DETAIL_LEVEL_NORMAL ||
      isDebugStream(detail::getActiveXPTIStreamID())) {
    xpti::addMetadata(TEvent, "sycl_context",
                      reinterpret_cast<size_t>(MContext->getHandleRef()));
    xpti::addMetadata(TEvent, "sycl_device_name",
                      MDevice.get_info<info::device::name>());
    xpti::addMetadata(TEvent, "sycl_device",
                      reinterpret_cast<size_t>(MDevice.getHandleRef()));
    xpti::addMetadata(TEvent, "is_inorder", MIsInorder);
    xpti::addMetadata(TEvent, "queue_id", MQueueID);
    xpti::addMetadata(TEvent, "queue_handle",
                      reinterpret_cast<size_t>(getHandleRef()));
  }
  // Also publish to TLS before notification.
  xpti::framework::stash_tuple(XPTI_QUEUE_INSTANCE_ID_KEY, MQueueID);
  xptiNotifySubscribers(detail::getActiveXPTIStreamID(),
                        (uint16_t)xpti::trace_point_type_t::queue_create,
                        nullptr, TEvent, MInstanceID,
                        static_cast<const void *>("queue_create"));
#endif
}

void queue_impl::destructorNotification() {
#if XPTI_ENABLE_INSTRUMENTATION
  constexpr uint16_t NotificationTraceType =
      static_cast<uint16_t>(xpti::trace_point_type_t::queue_destroy);
  if (anyTraceEnabled(NotificationTraceType)) {
    // Use the cached trace event, stream id and instance IDs for the
    // destructor
    xptiNotifySubscribers(detail::getActiveXPTIStreamID(),
                          NotificationTraceType, nullptr,
                          (xpti::trace_event_data_t *)MTraceEvent, MInstanceID,
                          static_cast<const void *>("queue_destroy"));
    xptiReleaseEvent((xpti::trace_event_data_t *)MTraceEvent);
  }
#endif
}

ur_native_handle_t queue_impl::getNative(int32_t &NativeHandleDesc) const {
  ur_native_handle_t Handle{};
  ur_queue_native_desc_t UrNativeDesc{UR_STRUCTURE_TYPE_QUEUE_NATIVE_DESC,
                                      nullptr, nullptr};
  UrNativeDesc.pNativeData = &NativeHandleDesc;

  getAdapter().call<UrApiKind::urQueueGetNativeHandle>(MQueue, &UrNativeDesc,
                                                       &Handle);
  if (getContextImpl().getBackend() == backend::opencl)
    detail::retainOpenCLCommandQueue(Handle);

  return Handle;
}

bool queue_impl::queue_empty() const {
  // If we have in-order queue with non-empty last event, just check its status.
  if (isInOrder()) {
    if (MEmpty.load(std::memory_order_acquire))
      return true;

    std::lock_guard<std::mutex> Lock(MMutex);

    if (MDefaultGraphDeps.LastEventPtr &&
        !MDefaultGraphDeps.LastEventPtr->isDiscarded())
      return MDefaultGraphDeps.LastEventPtr
                 ->get_info<info::event::command_execution_status>() ==
             info::event_command_status::complete;
  } else {
    // Check events that haven't been submitted to the backend (host
    // tasks and blocked commands).
    std::lock_guard<std::mutex> Lock(MMutex);
    for (auto EventImplWeakPtrIt = MEventsWeak.begin();
         EventImplWeakPtrIt != MEventsWeak.end(); ++EventImplWeakPtrIt)
      if (std::shared_ptr<event_impl> EventImplSharedPtr =
              EventImplWeakPtrIt->lock())
        if (nullptr == EventImplSharedPtr->getHandle() &&
            EventImplSharedPtr
                    ->get_info<info::event::command_execution_status>() !=
                info::event_command_status::complete)
          return false;
  }

  ur_bool_t IsReady = false;
  getAdapter().call<UrApiKind::urQueueGetInfo>(
      MQueue, UR_QUEUE_INFO_EMPTY, sizeof(IsReady), &IsReady, nullptr);
  return IsReady;
}

void queue_impl::queue_flush() const {
  if (MGraph.lock()) {
    throw sycl::exception(make_error_code(errc::invalid),
                          "flush cannot be called for a queue which is "
                          "recording to a command graph.");
  }
  getAdapter().call<UrApiKind::urQueueFlush>(MQueue);
}

void queue_impl::revisitUnenqueuedCommandsState(
    const EventImplPtr &CompletedHostTask) {
  if (MIsInorder)
    return;
  std::unique_lock<std::mutex> Lock{MMutex, std::try_to_lock};
  if (Lock.owns_lock())
    doUnenqueuedCommandCleanup(CompletedHostTask->getCommandGraph());
  else {
    MMissedCleanupRequests.set(
        [&](MissedCleanupRequestsType &MissedCleanupRequests) {
          MissedCleanupRequests.push_back(CompletedHostTask->getCommandGraph());
        });
  }
}

void queue_impl::doUnenqueuedCommandCleanup(
    const std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
        &Graph) {
  auto tryToCleanup = [](DependencyTrackingItems &Deps) {
    if (Deps.LastBarrier && Deps.LastBarrier->isEnqueued()) {
      try {
        // isCompleted() calls the backend and can throw an exception.
        // Treat it as a not completed barrier event.
        if (Deps.LastBarrier->isCompleted())
          Deps.LastBarrier = nullptr;
      } catch (const sycl::exception &) {
      }
    }

    if (Deps.UnenqueuedCmdEvents.empty())
      return;
    Deps.UnenqueuedCmdEvents.erase(
        std::remove_if(
            Deps.UnenqueuedCmdEvents.begin(), Deps.UnenqueuedCmdEvents.end(),
            [](const EventImplPtr &CommandEvent) {
              return (CommandEvent->isHost() ? CommandEvent->isCompleted()
                                             : CommandEvent->isEnqueued());
            }),
        Deps.UnenqueuedCmdEvents.end());
  };
  // Barrier enqueue could be significantly postponed due to host task
  // dependency if any. No guarantee that it will happen while same graph deps
  // are still recording.
  if (Graph && Graph == getCommandGraph())
    tryToCleanup(MExtGraphDeps);
  else
    tryToCleanup(MDefaultGraphDeps);
}

void queue_impl::verifyProps(const property_list &Props) const {
  auto CheckDataLessProperties = [](int PropertyKind) {
#define __SYCL_DATA_LESS_PROP_DEPRECATED_ALIAS(NS_QUALIFIER, PROP_NAME,        \
                                               ENUM_VAL, WARNING)              \
  case NS_QUALIFIER::PROP_NAME::getKind():                                     \
    return true;
#define __SYCL_DATA_LESS_PROP(NS_QUALIFIER, PROP_NAME, ENUM_VAL)               \
  case NS_QUALIFIER::PROP_NAME::getKind():                                     \
    return true;
    switch (PropertyKind) {
#include <sycl/properties/queue_properties.def>
    default:
      return false;
    }
  };
  // Manually defined properties also include dataless deprecated aliases,
  // whose kinds overlap with the kinds of properties with data.
  auto CheckPropertiesWithData = [](int PropertyKind) {
#define __SYCL_MANUALLY_DEFINED_PROP(NS_QUALIFIER, PROP_NAME)                  \
  if constexpr (std::is_base_of_v<PropertyWithDataBase,                        \
                                  NS_QUALIFIER::PROP_NAME>) {                  \
    if (PropertyKind == NS_QUALIFIER::PROP_NAME::getKind())                    \
      return true;                                                             \
  }
#include <sycl/properties/queue_properties.def>
    return false;
  };
  detail::PropertyValidator::checkPropsAndThrow(Props, CheckDataLessProperties,
                                                CheckPropertiesWithData);
}

EventImplPtr queue_impl::insertHelperBarrier() {
  auto ResEvent = detail::event_impl::create_device_event(*this);
  ur_event_handle_t UREvent = nullptr;
  getAdapter().call<UrApiKind::urEnqueueEventsWaitWithBarrier>(
      getHandleRef(), 0, nullptr, &UREvent);
  ResEvent->setHandle(UREvent);
  return ResEvent;
}

void queue_impl::waitForRuntimeLevelCmdsAndClear() {
  if (isInOrder() && !MNoLastEventMode.load(std::memory_order_relaxed)) {
    // if MLastEvent is not null and either has no associated handle or has
    // completion attachments (e.g. the host-task partitions of an executable
    // graph), we need to wait for it. We do not clear it however.
    EventImplPtr LastEvent;
    {
      std::lock_guard<std::mutex> Lock(MMutex);
      LastEvent = MDefaultGraphDeps.LastEventPtr;
    }
    if (LastEvent && (nullptr == LastEvent->getHandle() ||
                      LastEvent->hasPostCompleteEvents()))
      LastEvent->wait();
  } else if (!isInOrder()) {
    std::vector<std::weak_ptr<event_impl>> WeakEvents;
    {
      std::lock_guard<std::mutex> Lock(MMutex);
      WeakEvents.swap(MEventsWeak);
      MMissedCleanupRequests.unset(
          [&](MissedCleanupRequestsType &MissedCleanupRequests) {
            for (auto &UpdatedGraph : MissedCleanupRequests)
              doUnenqueuedCommandCleanup(UpdatedGraph);
            MissedCleanupRequests.clear();
          });
    }

    // Wait for unenqueued or host task events, starting
    // from the latest submitted task in order to minimize total amount of
    // calls, then handle the rest with urQueueFinish.
    for (auto EventImplWeakPtrIt = WeakEvents.rbegin();
         EventImplWeakPtrIt != WeakEvents.rend(); ++EventImplWeakPtrIt) {
      if (std::shared_ptr<event_impl> EventImplSharedPtr =
              EventImplWeakPtrIt->lock()) {
        // A nullptr UR event indicates that urQueueFinish will not cover it,
        // either because it's a host task event or an unenqueued one. An
        // event with completion attachments is not covered either, whether
        // or not it has a UR handle: the attachments can be host tasks.
        if (nullptr == EventImplSharedPtr->getHandle() ||
            EventImplSharedPtr->hasPostCompleteEvents()) {
          EventImplSharedPtr->wait();
        }
      }
    }
  }
}

} // namespace detail
} // namespace _V1
} // namespace sycl
