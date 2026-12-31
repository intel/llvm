//==---------------- event_impl.cpp - SYCL event ---------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/adapter_impl.hpp>
#include <detail/event_impl.hpp>
#include <detail/event_info.hpp>
#include <detail/global_handler.hpp>
#include <detail/queue_impl.hpp>
#include <detail/scheduler/scheduler.hpp>
#include <sycl/context.hpp>
#include <sycl/device_selector.hpp>

#include "detail/config.hpp"

#include <chrono>

#ifdef XPTI_ENABLE_INSTRUMENTATION
#include <atomic>
#include <detail/xpti_registry.hpp>
#include <sstream>
#endif

namespace sycl {
inline namespace _V1 {
namespace detail {
// If we do not yet have a context, use the default one.
void event_impl::initContextIfNeeded() {
  if (MContext || !MIsDefaultConstructed)
    return;

  const device SyclDevice;
  MIsHostEvent = false;
  MContext =
      detail::queue_impl::getDefaultOrNew(*detail::getSyclObjImpl(SyclDevice));
  assert(MContext);
}

event_impl::~event_impl() {
  try {
    if (MIPCHandleData) {
      getAdapter().call<UrApiKind::urIPCPutEventHandleExp>(
          MContext->getHandleRef(), MIPCHandleData);
    }
    auto Handle = this->getHandle();
    if (Handle)
      getAdapter().call<UrApiKind::urEventRelease>(Handle);
  } catch (std::exception &e) {
    __SYCL_REPORT_EXCEPTION_TO_STREAM("exception in ~event_impl", e);
  }
}

void event_impl::waitInternal(bool *Success) {
  if (MState == HES_Discarded)
    throw sycl::exception(
        make_error_code(errc::invalid),
        "waitInternal method cannot be used for a discarded event.");

  auto Handle = this->getHandle();
  if (!MIsHostEvent && !Handle && MState != HES_Complete) {
    // Enqueue deferred. Sleep until either the native handle appears (set by
    // the eventual Cmd->enqueue via setHandle, which notifies cv) or the event
    // is marked complete on its own.
    std::unique_lock<std::mutex> lock(MMutex);
    cv.wait(lock, [this] {
      return MState == HES_Complete || this->getHandle() != nullptr;
    });
    Handle = this->getHandle();
  }

  if (!MIsHostEvent && Handle) {
    // Wait for the native event
    ur_result_t Err =
        getAdapter().call_nocheck<UrApiKind::urEventWait>(1, &Handle);
    // TODO drop the UR_RESULT_ERROR_UKNOWN from here (this was waiting for
    // https://github.com/oneapi-src/unified-runtime/issues/1459 which is now
    // closed).
    if (Success != nullptr &&
        (Err == UR_RESULT_ERROR_UNKNOWN ||
         Err == UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS))
      *Success = false;
    else {
      getAdapter().checkUrResult(Err);
      if (Success != nullptr)
        *Success = true;
    }
  } else if (MState != HES_Complete) {
    // Wait for the host event
    std::unique_lock<std::mutex> lock(MMutex);
    cv.wait(lock, [this] { return MState == HES_Complete; });
  }

  waitForPostCompleteEvents();
}

void event_impl::waitForPostCompleteEvents() {
  // Wait for connected events (e.g. stream prints, or the other final
  // partitions of an executable graph).
  for (const EventImplPtr &Event : MPostCompleteEvents)
    Event->wait();
  for (const std::weak_ptr<event_impl> &WeakEventPtr :
       MWeakPostCompleteEvents) {
    if (EventImplPtr Event = WeakEventPtr.lock())
      Event->wait();
  }
}

void event_impl::setComplete() {
  if (MIsHostEvent || !this->getHandle()) {
    {
      std::unique_lock<std::mutex> lock(MMutex);
#ifndef NDEBUG
      int Expected = HES_NotComplete;
      int Desired = HES_Complete;

      bool Succeeded = MState.compare_exchange_strong(Expected, Desired);

      assert(Succeeded && "Unexpected state of event");
#else
      MState.store(static_cast<int>(HES_Complete));
#endif
    }
    cv.notify_all();
    return;
  }

  assert(false && "setComplete is not supported for non-host event");
}

static uint64_t inline getTimestamp(device_impl *Device) {
  if (Device) {
    try {
      return Device->getCurrentDeviceTime();
    } catch (sycl::exception &e) {
      if (e.code() == sycl::errc::feature_not_supported)
        throw sycl::exception(
            make_error_code(errc::profiling),
            std::string("Unable to get command group submission time: ") +
                e.what());
      std::rethrow_exception(std::current_exception());
    }
  } else {
    // Returning host time
    using namespace std::chrono;
    return duration_cast<nanoseconds>(
               high_resolution_clock::now().time_since_epoch())
        .count();
  }
}

context_impl &event_impl::getContextImpl() {
  initContextIfNeeded();
  assert(MContext && "Trying to get context from a host event!");
  return *MContext;
}

adapter_impl &event_impl::getAdapter() {
  initContextIfNeeded();
  return MContext->getAdapter();
}

void event_impl::setStateIncomplete() { MState = HES_NotComplete; }

void event_impl::setContextImpl(context_impl &Context) {
  MIsHostEvent = false;
  MContext = Context.shared_from_this();
}

event_impl::event_impl(ur_event_handle_t Event, const context &SyclContext,
                       private_tag)
    : MEvent(Event), MContext(detail::getSyclObjImpl(SyclContext)),
      MIsFlushed(true), MState(HES_Complete) {

  ur_context_handle_t TempContext;
  getAdapter().call<UrApiKind::urEventGetInfo>(
      this->getHandle(), UR_EVENT_INFO_CONTEXT, sizeof(ur_context_handle_t),
      &TempContext, nullptr);

  if (MContext->getHandleRef() != TempContext) {
    throw sycl::exception(sycl::make_error_code(sycl::errc::invalid),
                          "The syclContext must match the OpenCL context "
                          "associated with the clEvent. " +
                              codeToString(UR_RESULT_ERROR_INVALID_CONTEXT));
  }
}

event_impl::event_impl(queue_impl &Queue, private_tag)
    : MQueue{Queue.weak_from_this()},
      MIsProfilingEnabled{Queue.MIsProfilingEnabled} {
  this->setContextImpl(Queue.getContextImpl());
  MState.store(HES_Complete);
}

event_impl::event_impl(HostEventState State, private_tag) : MState(State) {
  MIsHostEvent = true;
  if (State == HES_Discarded || State == HES_Complete)
    MIsFlushed = true;
}

void event_impl::setQueue(queue_impl &Queue) {
  MQueue = Queue.weak_from_this();
  // Profiling availability belongs to each signal: it is not carried over from
  // earlier signals.
  MIsProfilingEnabled = MCreatedWithProfiling || Queue.MIsProfilingEnabled;
  // A signal with profiling reports its completion time for all timestamps.
  MProfilingTagEvent = MIsProfilingEnabled;
}

ur_event_handle_t event_impl::createDeviceUrEvent(device_impl &Device) {
  assert(MContext && "createDeviceUrEvent requires a bound context");

  ur_event_handle_t EventHandle = nullptr;
  ur_exp_event_desc_t Desc = {};
  Desc.stype = UR_STRUCTURE_TYPE_EXP_EVENT_DESC;
  if (MIsProfilingEnabled)
    Desc.flags |= UR_EXP_EVENT_FLAG_ENABLE_PROFILING;
  if (MIPCEnabled)
    Desc.flags |= UR_EXP_EVENT_FLAG_IPC_EXP;
  if (MGraphExternalMaterialized)
    Desc.flags |= UR_EXP_EVENT_FLAG_UNPOOLED;

  ur_exp_event_sync_mode_desc_t SyncDesc = {};
  if (MLowPower) {
    SyncDesc.stype = UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC;
    SyncDesc.flags = UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT;
    Desc.pNext = &SyncDesc;
  }

  ur_result_t Result =
      getAdapter().call_nocheck<sycl::detail::UrApiKind::urEventCreateExp>(
          MContext->getHandleRef(), Device.getHandleRef(), &Desc, &EventHandle);
  if (Result != UR_RESULT_SUCCESS) {
    throw sycl::exception(sycl::make_error_code(errc::runtime),
                          "Failed to create an event.");
  }
  assert(EventHandle && "urEventCreateExp returned success with null event");
  return EventHandle;
}

void event_impl::toDeviceEvent(queue_impl &Queue) {
  assert(MIsDefaultConstructed);

  initContextIfNeeded();

  // The backend event is created with profiling only if the queue's setting
  // has already been inherited.
  setQueue(Queue);

  // get() may have already materialized the handle for an IPC event; reuse it.
  if (getHandle() == nullptr)
    setHandle(createDeviceUrEvent(Queue.getDeviceImpl()));

  MIsDefaultConstructed = false;
}

void event_impl::materializeIPCEvent() {
  assert(MIPCEnabled && "materializeIPCEvent is only valid for IPC events");

  if (getHandle() != nullptr)
    return;

  initContextIfNeeded();

  // Any device in the context works; all support the IPC aspect.
  device_impl &Device = MContext->getDevices().front();
  setHandle(createDeviceUrEvent(Device));
  // Leaves MIsDefaultConstructed set so a later signal still runs through
  // getHandleReusable.
}

ur_event_handle_t event_impl::materializeGraphExternalEvent(queue_impl &Queue) {
  initContextIfNeeded();

  if (getHandle() == nullptr) {
    // A newly created handle without a queue is otherwise indistinguishable
    // from an interop event, which enqueue_signal_event rejects.
    MGraphExternalMaterialized = true;
    setHandle(createDeviceUrEvent(Queue.getDeviceImpl()));
  }

  // Leaves MIsDefaultConstructed set so a later signal still runs through
  // getHandleReusable, which reuses this handle.
  return getHandle();
}

std::pair<void *, size_t> event_impl::getOrCreateIPCHandle() {
  std::lock_guard<std::mutex> Lock(MMutex);
  if (!MIPCHandleData) {
    void *HandlePtr = nullptr;
    size_t HandleSize = 0;
    getAdapter().call<UrApiKind::urIPCGetEventHandleExp>(
        getHandle(), &HandlePtr, &HandleSize);
    MIPCHandleData = HandlePtr;
    MIPCHandleDataSize = HandleSize;
  }
  return {MIPCHandleData, MIPCHandleDataSize};
}

ur_event_handle_t event_impl::getHandleReusable(queue_impl &Queue) {
  initContextIfNeeded();

  if (MContext->supportsReusableEvents()) {
    // Taken before setQueue(), when MIsProfilingEnabled still describes the
    // previous signal.
    const bool HandleHasProfiling = MHandleHasProfiling || MIsProfilingEnabled;

    // An imported IPC event created without profiling cannot be signaled on a
    // profiling-enabled queue, as that would require replacing the backend
    // event that other processes reference.
    if (MOpenedFromIpc && !HandleHasProfiling && Queue.MIsProfilingEnabled)
      throw sycl::exception(
          sycl::make_error_code(errc::invalid),
          "An imported IPC event created without profiling cannot be signaled "
          "on a queue that has profiling enabled.");

    const std::weak_ptr<queue_impl> PrevQueue = MQueue;
    const bool PrevIsProfilingEnabled = MIsProfilingEnabled;
    const bool PrevProfilingTagEvent = MProfilingTagEvent;

    setQueue(Queue);
    // Set by setQueue(); describes the signal being submitted now.
    const bool SignalNeedsProfiling = MIsProfilingEnabled;
    try {
      if (MIsDefaultConstructed) {
        // If the event was constructed (through make_event or a default
        // constructor), but not enqueued for signaling yet, change the event
        // state from default constructed to device event.
        toDeviceEvent(Queue);
      } else if (SignalNeedsProfiling && !HandleHasProfiling && getHandle()) {
        // The queue made this signal profiled, but the existing backend event
        // was created without profiling and cannot record its timestamps,
        // so it must be re-created.
        ur_event_handle_t NewHandle =
            createDeviceUrEvent(Queue.getDeviceImpl());
        getAdapter().call<UrApiKind::urEventRelease>(getHandle());
        setHandle(NewHandle);
      }
    } catch (...) {
      // Keep the flags consistent with the handle that is still installed.
      MQueue = PrevQueue;
      MIsProfilingEnabled = PrevIsProfilingEnabled;
      MProfilingTagEvent = PrevProfilingTagEvent;
      throw;
    }
    MHandleHasProfiling = HandleHasProfiling || MIsProfilingEnabled;
  } else {
    // IPC support implies reusable-event support.
    assert(!MIPCEnabled &&
           "IPC event on a context without reusable-events support");
    // If the context does not support reusable events, then release the
    // previous event and set the handle to nullptr, so UR can create a new
    // event during command submission.
    ur_event_handle_t CurrentHandle = getHandle();
    if (CurrentHandle != nullptr) {
      getAdapter().call<UrApiKind::urEventRelease>(CurrentHandle);
      setHandle(nullptr);
    }
  }

  return getHandle();
}

void event_impl::setHandleReusable(ur_event_handle_t Handle) {
  // If reusable events are supported do nothing, as the UR handle is already
  // set. If reusable events are not supported, set the handle of the new UR
  // event.
  if (!MContext->supportsReusableEvents()) {
    setHandle(Handle);
  }
}

void event_impl::initHostProfilingInfo() {
  assert(isHost() && "This must be a host event");
  assert(MState == HES_NotComplete &&
         "Host event must be incomplete to initialize profiling info");

  std::shared_ptr<queue_impl> QueuePtr = MSubmittedQueue.lock();
  assert(QueuePtr && "Queue must be valid to initialize host profiling info");
  assert(QueuePtr->MIsProfilingEnabled && "Queue must have profiling enabled");

  MIsProfilingEnabled = true;
  MHostProfilingInfo = std::make_unique<HostProfilingInfo>();
  device_impl &Device = QueuePtr->getDeviceImpl();
  MHostProfilingInfo->setDevice(&Device);
}

void event_impl::setSubmittedQueue(queue_impl *SubmittedQueue) {
  MSubmittedQueue = SubmittedQueue->weak_from_this();
}

#ifdef XPTI_ENABLE_INSTRUMENTATION
void *event_impl::instrumentationProlog(std::string &Name,
                                        xpti::stream_id_t StreamID,
                                        uint64_t &IId) const {
  void *TraceEvent = nullptr;
  constexpr uint16_t NotificationTraceType = xpti::trace_wait_begin;
  if (!xptiCheckTraceEnabled(StreamID, NotificationTraceType))
    return TraceEvent;
  xpti::trace_event_data_t *WaitEvent = nullptr;

  // Create a string with the event address so it
  // can be associated with other debug data
  xpti::utils::StringHelper SH;
  Name = SH.nameWithAddress<ur_event_handle_t>("event.wait", this->getHandle());

  // We can emit the wait associated with the graph if the
  // event does not have a command object or associated with
  // the command object, if it exists
  if (MCommand) {
    Command *Cmd = (Command *)MCommand;
    WaitEvent = Cmd->MTraceEvent ? static_cast<xpti_td *>(Cmd->MTraceEvent)
                                 : GSYCLGraphEvent;
  } else {
    // If queue.wait() is used, we want to make sure the information about the
    // queue is available with the wait events. We check to see if the
    // TraceEvent is available in the Queue object.
    void *TraceEvent = nullptr;
    if (std::shared_ptr<queue_impl> Queue = MQueue.lock()) {
      TraceEvent = Queue->getTraceEvent();
      WaitEvent =
          (TraceEvent ? static_cast<xpti_td *>(TraceEvent) : GSYCLGraphEvent);
    } else
      WaitEvent = GSYCLGraphEvent;
  }
  // Record the current instance ID for use by Epilog
  IId = xptiGetUniqueId();
  xptiNotifySubscribers(StreamID, NotificationTraceType, nullptr, WaitEvent,
                        IId, static_cast<const void *>(Name.c_str()));
  TraceEvent = (void *)WaitEvent;
  return TraceEvent;
}

void event_impl::instrumentationEpilog(void *TelemetryEvent,
                                       const std::string &Name,
                                       xpti::stream_id_t StreamID,
                                       uint64_t IId) const {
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

void event_impl::wait(bool *Success) {
  if (MState == HES_Discarded)
    throw sycl::exception(make_error_code(errc::invalid),
                          "wait method cannot be used for a discarded event.");

  if (!MGraph.expired()) {
    throw sycl::exception(make_error_code(errc::invalid),
                          "wait method cannot be used for an event associated "
                          "with a command graph.");
  }

#ifdef XPTI_ENABLE_INSTRUMENTATION
  void *TelemetryEvent = nullptr;
  uint64_t IId = 0;
  std::string Name;
  auto StreamID = detail::getActiveXPTIStreamID();
  TelemetryEvent = instrumentationProlog(Name, StreamID, IId);
#endif

  auto EventHandle = getHandle();
  bool ScanAuxiliaryResources = false;
  if (EventHandle)
    // presence of the native handle means the command has been enqueued, so no
    // need to go via the slow path event waiting in the scheduler
    waitInternal(Success);
  else if (MCommand)
    // Waits for the attached events as well, also when the command turns out
    // to be cleaned up by the time the scheduler looks at it.
    ScanAuxiliaryResources =
        detail::Scheduler::getInstance().waitForEvent(*this, Success);
  else
    // A host event whose command has finished and has been cleaned up. The
    // events attached to it can still be running (the event of an executable
    // graph execution can be the event of a host task that is done, with a
    // running one attached).
    waitForPostCompleteEvents();

  // Deferred resources are otherwise only released by later scheduler
  // activity, i.e. possibly not before runtime shutdown. The check is
  // lock-free so that wait() takes no lock when nothing is deferred.
  auto SchedAccess = detail::GlobalHandler::getSchedulerAccess();
  if (detail::Scheduler *Sched = SchedAccess.get()) {
    if (Sched->hasDeferredResources())
      Sched->releaseResourcesAfterWait(*this, ScanAuxiliaryResources);
  }

#ifdef XPTI_ENABLE_INSTRUMENTATION
  instrumentationEpilog(TelemetryEvent, Name, StreamID, IId);
#endif
}

void event_impl::wait_and_throw() {
  wait();
  Scheduler::getInstance().flushAsyncExceptions();
}

void event_impl::checkProfilingPreconditions() const {
  std::weak_ptr<queue_impl> EmptyPtr;

  if (!MIsHostEvent && !EmptyPtr.owner_before(MQueue) &&
      !MQueue.owner_before(EmptyPtr)) {
    throw sycl::exception(make_error_code(sycl::errc::invalid),
                          "Profiling information is unavailable as the event "
                          "has no associated queue.");
  }
  if (!MIsProfilingEnabled && !MProfilingTagEvent) {
    throw sycl::exception(
        make_error_code(sycl::errc::invalid),
        "Profiling information is unavailable as the queue associated with "
        "the event does not have the 'enable_profiling' property or the "
        "event was not created with the 'enable_profiling' property.");
  }
}

template <>
uint64_t
event_impl::get_profiling_info<info::event_profiling::command_submit>() {
  checkProfilingPreconditions();
  if (isProfilingTagEvent()) {
    // The empty tag command uses its completion timestamp for all three
    // queries.
    return get_event_profiling_info<info::event_profiling::command_end>(
        this->getHandle(), this->getAdapter());
  }

  // The delay between the submission and the actual start of a CommandBuffer
  // can be short. Consequently, the submission time, which is based on
  // an estimated clock and not on the real device clock, may be ahead of the
  // start time, which is based on the actual device clock.
  // MSubmitTime is set in a critical performance path.
  // Force reading the device clock when setting MSubmitTime may deteriorate
  // the performance.
  // Since submit time is an estimated time, we implement this little hack
  // that allows all profiled time to be meaningful.
  // (Note that the observed time deviation between the estimated clock and
  // the real device clock is typically less than 0.5ms. The approximation we
  // made by forcing the re-sync of submit time to start time is less than
  // 0.5ms. These timing values were obtained empirically using an integrated
  // Intel GPU).
  auto Handle = this->getHandle();
  if (MEventFromSubmittedExecCommandBuffer && !MIsHostEvent && Handle) {
    uint64_t StartTime =
        get_event_profiling_info<info::event_profiling::command_start>(
            Handle, this->getAdapter());
    if (StartTime < MSubmitTime)
      MSubmitTime = StartTime;
  }
  return MSubmitTime;
}

template <>
uint64_t
event_impl::get_profiling_info<info::event_profiling::command_start>() {
  checkProfilingPreconditions();
  if (!MIsHostEvent) {
    auto Handle = getHandle();
    if (Handle) {
      if (isProfilingTagEvent())
        return get_event_profiling_info<info::event_profiling::command_end>(
            Handle, this->getAdapter());
      return get_event_profiling_info<info::event_profiling::command_start>(
          Handle, this->getAdapter());
    }
    // If command is nop (for example, USM operations for 0 bytes) return
    // recorded submission time. If event is created using default constructor,
    // 0 will be returned.
    return MSubmitTime;
  }
  if (!MHostProfilingInfo)
    throw sycl::exception(
        sycl::make_error_code(sycl::errc::invalid),
        "Profiling info is not available. " +
            codeToString(UR_RESULT_ERROR_PROFILING_INFO_NOT_AVAILABLE));
  return MHostProfilingInfo->getStartTime();
}

template <>
uint64_t event_impl::get_profiling_info<info::event_profiling::command_end>() {
  checkProfilingPreconditions();
  if (!MIsHostEvent) {
    auto Handle = this->getHandle();
    if (Handle) {
      return get_event_profiling_info<info::event_profiling::command_end>(
          Handle, this->getAdapter());
    }
    // If command is nop (for example, USM operations for 0 bytes) return
    // recorded submission time. If event is created using default constructor,
    // 0 will be returned.
    return MSubmitTime;
  }
  if (!MHostProfilingInfo)
    throw sycl::exception(
        sycl::make_error_code(sycl::errc::invalid),
        "Profiling info is not available. " +
            codeToString(UR_RESULT_ERROR_PROFILING_INFO_NOT_AVAILABLE));
  return MHostProfilingInfo->getEndTime();
}

#ifndef __INTEL_PREVIEW_BREAKING_CHANGES
template <> uint32_t event_impl::get_info<info::event::reference_count>() {
  auto Handle = this->getHandle();
  if (!MIsHostEvent && Handle) {
    return get_event_info<info::event::reference_count>(Handle,
                                                        this->getAdapter());
  }
  return 0;
}
#endif // __INTEL_PREVIEW_BREAKING_CHANGES

template <>
info::event_command_status
event_impl::get_info<info::event::command_execution_status>() {
  if (MState == HES_Discarded)
    return info::event_command_status::ext_oneapi_unknown;

  if (!MIsHostEvent) {
    // Command is enqueued and UrEvent is ready
    auto Handle = this->getHandle();
    if (Handle)
      return get_event_info<info::event::command_execution_status>(
          Handle, this->getAdapter());
    // Some commands complete without ever producing a native event (e.g. a
    // barrier whose wait list turned out to be empty). Command::enqueue() marks
    // such an event complete once it has been successfully enqueued, so trust
    // that over the MCommand check below, which would otherwise keep reporting
    // 'submitted' for an already finished command. A command that is still
    // pending has not been completed that way and is still HES_NotComplete
    // (makeEvent() sets that up), so this cannot mask unfinished work.
    else if (MState.load() == HES_Complete)
      return info::event_command_status::complete;
    // Command is blocked and not enqueued, UrEvent is not assigned yet
    else if (MCommand)
      return sycl::info::event_command_status::submitted;
  }

  return MIsHostEvent && MState.load() != HES_Complete
             ? sycl::info::event_command_status::submitted
             : info::event_command_status::complete;
}

void HostProfilingInfo::start() { StartTime = getTimestamp(Device); }

void HostProfilingInfo::end() { EndTime = getTimestamp(Device); }

ur_native_handle_t event_impl::getNative() {
  if (isHost())
    return {};
  initContextIfNeeded();

  adapter_impl &Adapter = getAdapter();
  auto Handle = getHandle();
  if (MIsDefaultConstructed && !Handle) {
    auto TempContext = MContext.get()->getHandleRef();
    ur_event_native_properties_t NativeProperties{};
    ur_event_handle_t UREvent = nullptr;
    Adapter.call<UrApiKind::urEventCreateWithNativeHandle>(
        0u, TempContext, &NativeProperties, &UREvent);
    this->setHandle(UREvent);
    Handle = UREvent;
  }
  ur_native_handle_t OutHandle;
  Adapter.call<UrApiKind::urEventGetNativeHandle>(Handle, &OutHandle);
  if (MContext->getBackend() == backend::opencl)
    retainOpenCLEvent(OutHandle);
  return OutHandle;
}

std::vector<EventImplPtr> event_impl::getWaitList() {
  std::lock_guard<std::mutex> Lock(MMutex);

  std::vector<EventImplPtr> Result;
  Result.reserve(MPreparedDepsEvents.size() + MPreparedHostDepsEvents.size());
  Result.insert(Result.end(), MPreparedDepsEvents.begin(),
                MPreparedDepsEvents.end());
  Result.insert(Result.end(), MPreparedHostDepsEvents.begin(),
                MPreparedHostDepsEvents.end());

  return Result;
}

void event_impl::flushIfNeeded(queue_impl *UserQueue) {
  // Some events might not have a native handle underneath even at this point,
  // e.g. those produced by memset with 0 size (no UR call is made).
  auto Handle = this->getHandle();
  if (MIsFlushed || !Handle)
    return;

  std::shared_ptr<queue_impl> Queue = MQueue.lock();
  // If the queue has been released, all of the commands have already been
  // implicitly flushed by urQueueRelease.
  if (!Queue) {
    MIsFlushed = true;
    return;
  }
  if (Queue.get() == UserQueue)
    return;

  // Check if the task for this event has already been submitted.
  ur_event_status_t Status = UR_EVENT_STATUS_QUEUED;
  getAdapter().call<UrApiKind::urEventGetInfo>(
      Handle, UR_EVENT_INFO_COMMAND_EXECUTION_STATUS, sizeof(ur_event_status_t),
      &Status, nullptr);
  if (Status == UR_EVENT_STATUS_QUEUED) {
    getAdapter().call<UrApiKind::urQueueFlush>(Queue->getHandleRef());
  }
  MIsFlushed = true;
}

void event_impl::cleanupDependencyEvents() {
  std::lock_guard<std::mutex> Lock(MMutex);
  MPreparedDepsEvents.clear();
  MPreparedHostDepsEvents.clear();
}

bool event_impl::isHeldInRuntime() {
  if (isHost())
    return !isCompleted();
  if (getCommand() == nullptr || isEnqueued())
    return false;
  // Command::enqueue sets the native handle before it marks the event as
  // enqueued, so the event can already be waited on while its enqueue is still
  // in progress on another thread.
  return Scheduler::getInstance().isEventHeldInRuntime(*this);
}

void event_impl::cleanDepEventsThroughOneLevelUnlocked() {
  for (auto &Event : MPreparedDepsEvents) {
    Event->cleanupDependencyEvents();
  }
  for (auto &Event : MPreparedHostDepsEvents) {
    Event->cleanupDependencyEvents();
  }
}

void event_impl::cleanDepEventsThroughOneLevel() {
  std::lock_guard<std::mutex> Lock(MMutex);
  cleanDepEventsThroughOneLevelUnlocked();
}

void event_impl::setSubmissionTime() {
  // Tag events obtain command_submit from the adapter.
  if (!MIsProfilingEnabled || MProfilingTagEvent)
    return;

  if (std::shared_ptr<queue_impl> Queue =
          isHost() ? MSubmittedQueue.lock() : MQueue.lock()) {
    device_impl &Device = Queue->getDeviceImpl();
    MSubmitTime = getTimestamp(&Device);
  }
}

uint64_t event_impl::getSubmissionTime() { return MSubmitTime; }

bool event_impl::isCompleted() {
  return get_info<info::event::command_execution_status>() ==
         info::event_command_status::complete;
}

void event_impl::setCommand(Command *Cmd) { MCommand = Cmd; }

} // namespace detail
} // namespace _V1
} // namespace sycl
