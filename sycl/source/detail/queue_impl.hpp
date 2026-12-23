//==------------------ queue_impl.hpp - SYCL queue -------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <detail/adapter_impl.hpp>
#include <detail/config.hpp>
#include <detail/context_impl.hpp>
#include <detail/device_impl.hpp>
#include <detail/event_impl.hpp>
#include <detail/global_handler.hpp>
#include <detail/graph/graph_impl.hpp>
#include <detail/handler_impl.hpp>
#include <detail/kernel_impl.hpp>
#include <detail/scheduler/scheduler.hpp>
#include <detail/stream_impl.hpp>
#include <detail/thread_pool.hpp>
#include <sycl/context.hpp>
#include <sycl/detail/ur.hpp>
#include <sycl/device.hpp>
#include <sycl/event.hpp>
#include <sycl/exception.hpp>
#include <sycl/exception_list.hpp>
#include <sycl/handler.hpp>
#include <sycl/properties/queue_properties.hpp>
#include <sycl/property_list.hpp>
#include <sycl/queue.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#ifdef XPTI_ENABLE_INSTRUMENTATION
#include "xpti/xpti_trace_framework.hpp"
#include <detail/xpti_registry.hpp>
#endif

namespace sycl {
inline namespace _V1 {

// forward declaration

namespace ext::oneapi::experimental::detail {
class node_impl;
} // namespace ext::oneapi::experimental::detail

namespace detail {

/// Sets max number of queues supported by FPGA RT.
static constexpr size_t MaxNumQueues = 256;

//// Possible CUDA context types supported by UR CUDA backend
/// TODO: Implement this as a property once there is an extension document
enum class CUDAContextT : char { primary, custom };

/// Default context type created for CUDA backend
constexpr CUDAContextT DefaultContextType = CUDAContextT::custom;

enum QueueOrder { Ordered, OOO };

// Implementation of the submission information storage.
struct SubmissionInfoImpl {
  ext::oneapi::experimental::event_mode_enum MEventMode =
      ext::oneapi::experimental::event_mode_enum::none;
};

class queue_impl : public std::enable_shared_from_this<queue_impl> {
  // `protected` is for unittests only, should really be private!
protected:
  struct private_tag {
    explicit private_tag() = default;
  };

public:
  // \return a default context for the platform if it includes the device
  // passed and default contexts are enabled, a new context otherwise.
  static std::shared_ptr<context_impl> getDefaultOrNew(device_impl &Device) {
    if (SYCLConfig<SYCL_ENABLE_DEFAULT_CONTEXTS>::get()) {
      context_impl &CtxImpl =
          Device.getPlatformImpl().khr_get_default_context();
      if (CtxImpl.isDeviceValid(Device))
        return CtxImpl.shared_from_this();
    }

    return context_impl::create(
        std::vector<device>{createSyclObjFromImpl<device>(Device)},
        async_handler{}, property_list{});
  }
  /// Constructs a SYCL queue from a device using an async_handler and
  /// property_list provided.
  ///
  /// \param Device is a SYCL device that is used to dispatch tasks submitted
  /// to the queue.
  /// \param AsyncHandler is a SYCL asynchronous exception handler.
  /// \param PropList is a list of properties to use for queue construction.
  queue_impl(device_impl &Device, const async_handler &AsyncHandler,
             const property_list &PropList, private_tag tag)
      : queue_impl(Device, getDefaultOrNew(Device), AsyncHandler, PropList,
                   tag) {};

  /// Constructs a SYCL queue with an async_handler and property_list provided
  /// form a device and a context.
  ///
  /// \param Device is a SYCL device that is used to dispatch tasks submitted
  /// to the queue.
  /// \param Context is a SYCL context to associate with the queue being
  /// constructed.
  /// \param AsyncHandler is a SYCL asynchronous exception handler.
  /// \param PropList is a list of properties to use for queue construction.
  queue_impl(device_impl &Device, std::shared_ptr<context_impl> &&Context,
             const async_handler &AsyncHandler, const property_list &PropList,
             private_tag)
      : MDevice(Device), MContext(std::move(Context)),
        MAsyncHandler(AsyncHandler), MPropList(PropList),
        MIsInorder(has_property<property::queue::in_order>()),
        MIsProfilingEnabled(has_property<property::queue::enable_profiling>()),
        MQueueID{
            MNextAvailableQueueID.fetch_add(1, std::memory_order_relaxed)} {
    verifyProps(PropList);
    if (has_property<property::queue::enable_profiling>()) {
      if (!MDevice.has(aspect::queue_profiling)) {
        throw sycl::exception(make_error_code(errc::feature_not_supported),
                              "Cannot enable profiling, the associated device "
                              "does not have the queue_profiling aspect");
      }
    }
    if (has_property<ext::intel::property::queue::compute_index>()) {
      int Idx = get_property<ext::intel::property::queue::compute_index>()
                    .get_index();
      int NumIndices =
          Device
              .get_info<ext::intel::info::device::max_compute_queue_indices>();
      if (Idx < 0 || Idx >= NumIndices)
        throw sycl::exception(
            make_error_code(errc::invalid),
            "Queue compute index must be a non-negative number less than "
            "device's number of available compute queue indices.");
    }
    if (!MContext->isDeviceValid(Device)) {
      if (MContext->getBackend() == backend::opencl)
        throw sycl::exception(
            make_error_code(errc::invalid),
            "Queue cannot be constructed with the given context and device "
            "since the device is not a member of the context (descendants of "
            "devices from the context are not supported on OpenCL yet).");
      throw sycl::exception(
          make_error_code(errc::invalid),
          "Queue cannot be constructed with the given context and device "
          "since the device is neither a member of the context nor a "
          "descendant of its member.");
    }
    const QueueOrder QOrder =
        MIsInorder ? QueueOrder::Ordered : QueueOrder::OOO;
    MQueue = createQueue(QOrder);
    // This section is the second part of the instrumentation that uses the
    // tracepoint information and notifies

    // We enable XPTI tracing events using the TLS mechanism; if the code
    // location data is available, then the tracing data will be rich.
#if XPTI_ENABLE_INSTRUMENTATION
    // Emit a trace event for queue creation; we currently do not get code
    // location information, so all queueus will have the same UID with a
    // different instance ID until this gets added.
    constructorNotification();
#endif

    trySwitchingToNoEventsMode();
  }

  queue_impl(device_impl &Device, context_impl &Context,
             const async_handler &AsyncHandler, const property_list &PropList,
             private_tag Tag)
      : queue_impl(Device, Context.shared_from_this(), AsyncHandler, PropList,
                   Tag) {}

  sycl::detail::optional<event> getLastEvent();

  /// Constructs a SYCL queue from adapter interoperability handle.
  ///
  /// \param UrQueue is a raw UR queue handle.
  /// \param Context is a SYCL context to associate with the queue being
  /// constructed.
  /// \param AsyncHandler is a SYCL asynchronous exception handler.
  /// \param PropList is the queue properties.
  queue_impl(ur_queue_handle_t UrQueue, context_impl &Context,
             const async_handler &AsyncHandler, const property_list &PropList,
             private_tag)
      : MDevice([&]() -> device_impl & {
          ur_device_handle_t DeviceUr{};
          adapter_impl &Adapter = Context.getAdapter();
          // TODO catch an exception and put it to list of asynchronous
          // exceptions
          Adapter.call<UrApiKind::urQueueGetInfo>(UrQueue, UR_QUEUE_INFO_DEVICE,
                                                  sizeof(DeviceUr), &DeviceUr,
                                                  nullptr);
          device_impl *Device = Context.findMatchingDeviceImpl(DeviceUr);
          if (Device == nullptr) {
            throw sycl::exception(
                make_error_code(errc::invalid),
                "Device provided by native Queue not found in Context.");
          }
          return *Device;
        }()),
        MContext(Context.shared_from_this()), MAsyncHandler(AsyncHandler),
        MPropList(PropList), MQueue(UrQueue),
        MIsInorder(has_property<property::queue::in_order>()),
        MIsProfilingEnabled(has_property<property::queue::enable_profiling>()),
        MQueueID{
            MNextAvailableQueueID.fetch_add(1, std::memory_order_relaxed)} {
    verifyProps(PropList);
#ifndef __INTEL_PREVIEW_BREAKING_CHANGES
    // The discard_events property is incompatible with enable_profiling.
    if (has_property<ext::oneapi::property::queue::discard_events>() &&
        has_property<property::queue::enable_profiling>()) {
      throw sycl::exception(make_error_code(errc::invalid),
                            "Queue cannot be constructed with both of "
                            "discard_events and enable_profiling.");
    }
#endif // __INTEL_PREVIEW_BREAKING_CHANGES

    // The following commented section provides a guideline on how to use the
    // TLS enabled mechanism to create a tracepoint and notify using XPTI. This
    // is the prolog section and the epilog section will initiate the
    // notification.
#if XPTI_ENABLE_INSTRUMENTATION
    // Emit a trace event for queue creation; we currently do not get code
    // location information, so all queueus will have the same UID with a
    // different instance ID until this gets added.
    constructorNotification();
#endif

    trySwitchingToNoEventsMode();
  }

  // Single variadic method works because all the ctors are expected to be
  // "public" except the `private_tag` part restricting the creation to
  // `std::shared_ptr` allocations.
  template <typename... Ts>
  static std::shared_ptr<queue_impl> create(Ts &&...args) {
    // A queue must not be created while the runtime is shutting down.
    GlobalHandler::throwIfShutdownStarted();
    auto ImplPtr =
        std::make_shared<queue_impl>(std::forward<Ts>(args)..., private_tag{});
    ImplPtr->getDeviceImpl().registerQueue(ImplPtr.get());
    return ImplPtr;
  }

  ~queue_impl() {
    getDeviceImpl().unregisterQueue(this);
    try {
#if XPTI_ENABLE_INSTRUMENTATION
      // The trace event created in the constructor should be active through the
      // lifetime of the queue object as member variable. We will send a
      // notification and destroy the trace event for this queue.
      destructorNotification();
#endif
      auto status =
          getAdapter().call_nocheck<UrApiKind::urQueueRelease>(MQueue);
      // If loader is already closed, it'll return a not-initialized status
      // which the UR should convert to SUCCESS code. But that isn't always
      // working on Windows. This is a temporary workaround until that is fixed.
      // TODO: Remove this workaround when UR is fixed, and restore
      // ->call<>() instead of ->call_nocheck<>() above.
      if (status != UR_RESULT_SUCCESS &&
          status != UR_RESULT_ERROR_UNINITIALIZED) {
        __SYCL_CHECK_UR_CODE_NO_EXC(status, getAdapter().getBackend());
      }
    } catch (std::exception &e) {
      __SYCL_REPORT_EXCEPTION_TO_STREAM("exception in ~queue_impl", e);
    }
  }

  /// \return an OpenCL interoperability queue handle.

  OpenCLCommandQueueT get() {
    ur_native_handle_t nativeHandle = 0;
    getAdapter().call<UrApiKind::urQueueGetNativeHandle>(MQueue, nullptr,
                                                         &nativeHandle);
    detail::retainOpenCLCommandQueue(nativeHandle);
    return ur::cast<OpenCLCommandQueueT>(nativeHandle);
  }

  /// \return an associated SYCL context.
  context get_context() const {
    return createSyclObjFromImpl<context>(MContext);
  }

  adapter_impl &getAdapter() const { return MContext->getAdapter(); }

  context_impl &getContextImpl() const { return *MContext; }

  std::weak_ptr<context_impl> getContextImplWeakPtr() const { return MContext; }

  device_impl &getDeviceImpl() const { return MDevice; }

  /// \return an associated SYCL device.
  device get_device() const { return createSyclObjFromImpl<device>(MDevice); }

  bool isInOrder() const { return MIsInorder; }

  /// Queries SYCL queue for information.
  ///
  /// The return type depends on information being queried.
  template <typename Param> typename Param::return_type get_info() const;

  /// Queries SYCL queue for SYCL backend-specific information.
  ///
  /// The return type depends on information being queried.
  template <typename Param>
  typename Param::return_type get_backend_info() const;

  /// Provides a hint to the backend to execute previously issued commands on
  /// this queue. Overrides normal batching behaviour. Note that this is merely
  /// a hint and not a guarantee.
  void flush() {
    if (MGraph.lock()) {
      throw sycl::exception(make_error_code(errc::invalid),
                            "flush cannot be called for a queue which is "
                            "recording to a command graph.");
    }
    getAdapter().call<UrApiKind::urQueueFlush>(MQueue);
  }

  /// Submits a command group function object to the queue, in order to be
  /// scheduled for execution on the device.
  ///
  /// \param CGF is a function object containing command group.
  /// \param Loc is the code location of the submit call (default argument)
  /// \param StoreAdditionalInfo makes additional info be stored in event_impl
  /// \return a SYCL event object, which corresponds to the queue the command
  /// group is being enqueued on.
  event submit(const detail::type_erased_cgfo_ty &CGF,
               const detail::code_location &Loc, bool IsTopCodeLoc) {
    return submit_with_event(CGF, {}, Loc, IsTopCodeLoc);
  }

  /// Submits a command group function object to the queue, in order to be
  /// scheduled for execution on the device.
  ///
  /// \param CGF is a function object containing command group.
  /// \param SubmitInfo is additional optional information for the submission.
  /// \param Loc is the code location of the submit call (default argument)
  /// \param StoreAdditionalInfo makes additional info be stored in event_impl
  /// \return a SYCL event object for the submitted command group.
  event submit_with_event(const detail::type_erased_cgfo_ty &CGF,
                          const detail::SubmissionInfo &SubmitInfo,
                          const detail::code_location &Loc, bool IsTopCodeLoc) {

    detail::EventImplPtr ResEvent = submit_impl(CGF, /*CallerNeedsEvent=*/true,
                                                Loc, IsTopCodeLoc, SubmitInfo);
    return createSyclObjFromImpl<event>(std::move(ResEvent));
  }

  event submit_kernel_direct_with_event(
      const detail::nd_range_view &RangeView,
      detail::HostKernelRefBase &HostKernel,
      detail::DeviceKernelInfo *DeviceKernelInfo,
      sycl::span<const event> DepEvents,
      const detail::KernelPropertyHolderStructTy &Props,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
    detail::EventImplPtr EventImpl = submit_kernel_direct_impl(
        NDRDescT(RangeView), HostKernel, DeviceKernelInfo,
        /*CallerNeedsEvent*/ true, DepEvents, Props, CodeLoc, IsTopCodeLoc);
    return createSyclObjFromImpl<event>(std::move(EventImpl));
  }

  void submit_kernel_direct_without_event(
      const detail::nd_range_view &RangeView,
      detail::HostKernelRefBase &HostKernel,
      detail::DeviceKernelInfo *DeviceKernelInfo,
      sycl::span<const event> DepEvents,
      const detail::KernelPropertyHolderStructTy &Props,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
    submit_kernel_direct_impl(NDRDescT(RangeView), HostKernel, DeviceKernelInfo,
                              /*CallerNeedsEvent*/ false, DepEvents, Props,
                              CodeLoc, IsTopCodeLoc);
  }

  /// Submits an already built kernel with an explicit argument list, without
  /// creating a handler or a command group object.
  ///
  /// \param RangeView is the execution range.
  /// \param KernelImpl is the kernel to launch.
  /// \param Args are the kernel arguments, as bytes plus their kind.
  void submit_kernel_obj_direct_without_event(
      const detail::nd_range_view &RangeView,
      const std::shared_ptr<detail::kernel_impl> &KernelImpl,
      sycl::span<const sycl::detail::KernelArgView> Args,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  void submit_kernel_obj_direct_without_event(
      const detail::nd_range_view &RangeView,
      const std::shared_ptr<detail::kernel_impl> &KernelImpl,
      sycl::span<const ext::oneapi::experimental::raw_kernel_arg> Args,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  /// Submits a free function kernel with an explicit argument list, without
  /// creating a handler or a command group object.
  ///
  /// \param RangeView is the execution range.
  /// \param DeviceKernelInfo identifies the kernel to launch.
  /// \param Args are the kernel arguments, as bytes plus their kind.
  /// \param Props are the kernel launch properties.
  void submit_free_function_direct_without_event(
      const detail::nd_range_view &RangeView,
      detail::DeviceKernelInfo *DeviceKernelInfo,
      sycl::span<const sycl::detail::KernelArgView> Args,
      const detail::KernelPropertyHolderStructTy &Props,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  event submit_barrier_direct_with_event(sycl::span<const event> DepEvents,
                                         detail::CGType BarrierType,
                                         const detail::code_location &CodeLoc) {
    detail::EventImplPtr EventImpl =
        submit_barrier_direct_impl(DepEvents, BarrierType, CodeLoc);
    return createSyclObjFromImpl<event>(std::move(EventImpl));
  }

  void submit_barrier_direct_without_event(
      sycl::span<const event> DepEvents, detail::CGType BarrierType,
      const detail::code_location &CodeLoc,
      const EventImplPtr &EventForReuse = nullptr) {
    submit_barrier_direct_impl(DepEvents, BarrierType, CodeLoc, false,
                               EventForReuse);
  }

  /// Submits wait events or a signal event that is external to the graph being
  /// recorded on this queue. Events which have never been signaled get their UR
  /// handle created here so the graph can reference them.
  ///
  /// \param WaitEvents are the events the graph waits on.
  /// \param SignalEvent is the reusable event the graph signals, or nullptr.
  void submit_barrier_graph_external_direct(sycl::span<const event> WaitEvents,
                                            const EventImplPtr &SignalEvent);

  /// Submits an asynchronous USM device allocation to the queue, without
  /// creating a handler or a command group object.
  ///
  /// \param Pool is the memory pool to allocate from, or nullptr to use the
  ///        default pool of the queue's device.
  /// \param Size is the number of bytes to allocate.
  /// \param CodeLoc is the code location of the submit call.
  ///
  /// \return the allocated pointer.
  void *submit_async_malloc_direct(ur_usm_pool_handle_t Pool, size_t Size,
                                   const detail::code_location &CodeLoc);

  /// Submits an asynchronous USM free to the queue, without creating a handler
  /// or a command group object.
  ///
  /// \param Ptr is the pointer to be freed.
  /// \param CodeLoc is the code location of the submit call.
  void submit_async_free_direct(void *Ptr,
                                const detail::code_location &CodeLoc);

  void submit_graph_direct_without_event(
      const std::shared_ptr<ext::oneapi::experimental::detail::exec_graph_impl>
          &ExecGraph,
      sycl::span<const event> DepEvents, const detail::code_location &CodeLoc,
      bool IsTopCodeLoc) {
    submit_graph_direct_impl(ExecGraph, false, DepEvents, CodeLoc,
                             IsTopCodeLoc);
  }

  event submit_graph_direct_with_event(
      const std::shared_ptr<ext::oneapi::experimental::detail::exec_graph_impl>
          &ExecGraph,
      sycl::span<const event> DepEvents, const detail::code_location &CodeLoc,
      bool IsTopCodeLoc) {
    return createSyclObjFromImpl<event>(submit_graph_direct_impl(
        ExecGraph, true, DepEvents, CodeLoc, IsTopCodeLoc));
  }

  void submit_without_event(const detail::type_erased_cgfo_ty &CGF,
                            const detail::SubmissionInfo &SubmitInfo,
                            const detail::code_location &Loc,
                            bool IsTopCodeLoc) {
    submit_impl(CGF, /*CallerNeedsEvent=*/false, Loc, IsTopCodeLoc, SubmitInfo);
  }

  /// Submits a kernel using the scheduler bypass fast path
  ///
  /// \param KData is an object storing data related to the kernel.
  /// \param DepEvents is a list of event dependencies.
  /// \param EventNeeded should be true, if the resulting event is needed.
  /// \param Kernel to be used, if kernel defined as a kernel object.
  /// \param KernelBundleImpPtr to be used, if kernel bundle defined.
  /// \param CodeLoc is the code location of the submit call.
  /// \param IsTopCodeLoc is used to determine if the object is in a local
  ///        scope or in the top level scope.
  ///
  /// \return a SYCL event representing submitted command or nullptr.
  EventImplPtr submit_kernel_scheduler_bypass(
      KernelData &KData, std::vector<detail::EventImplPtr> &DepEvents,
      bool EventNeeded, detail::kernel_impl *KernelImplPtr,
      detail::kernel_bundle_impl *KernelBundleImpPtr,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  /// DepEvents may be adopted by the event. Callers must not rely on the list's
  /// contents after this call, even on paths that do not move it.
  EventImplPtr
  submit_barrier_scheduler_bypass(std::vector<detail::EventImplPtr> &&DepEvents,
                                  detail::CGType BarrierType, bool EventNeeded,
                                  const EventImplPtr &EventForReuse);

  /// Records graph-external waits into the natively recorded graph, bypassing
  /// the scheduler. Must be called with the queue lock held from submit_direct.
  ///
  /// \param WaitEvents are the events the graph waits on.
  /// \param QueueDepEvents are implicit queue dependencies from submit_direct.
  void submit_barrier_graph_external_scheduler_bypass(
      const std::vector<detail::EventImplPtr> &WaitEvents,
      const std::vector<detail::EventImplPtr> &QueueDepEvents);

  /// Completes the submission of an asynchronous allocation using the scheduler
  /// bypass fast path. The allocation itself has already been enqueued to the
  /// backend by the caller, as the pointer has to be returned immediately.
  ///
  /// \param UREvent is the event of the enqueued allocation, if one was
  ///        requested.
  /// \param DepEvents is the list of event dependencies of the allocation.
  ///        Its contents may be adopted by the event and must not be reused.
  /// \param EventNeeded should be true, if the resulting event is needed.
  ///
  /// \return a SYCL event representing the allocation or nullptr.
  EventImplPtr submit_async_alloc_scheduler_bypass(
      ur_event_handle_t UREvent, std::vector<detail::EventImplPtr> &&DepEvents,
      bool EventNeeded);

  /// Submits an asynchronous free using the scheduler bypass fast path.
  ///
  /// \param Ptr is the pointer to be freed.
  /// \param DepEvents is the list of event dependencies of the free.
  ///        Its contents may be adopted by the event and must not be reused.
  /// \param EventNeeded should be true, if the resulting event is needed.
  ///
  /// \return a SYCL event representing the free or nullptr.
  EventImplPtr submit_async_free_scheduler_bypass(
      void *Ptr, std::vector<detail::EventImplPtr> &&DepEvents,
      bool EventNeeded);

  /// Performs a blocking wait for the completion of all enqueued tasks in the
  /// queue.
  ///
  /// Synchronous errors will be reported through SYCL exceptions.
  /// @param Loc is the code location of the submit call (default argument)
  void wait(const detail::code_location &Loc = {});

  /// @param Loc is the code location of the submit call (default argument)
  void wait_and_throw(const detail::code_location &Loc = {}) {
    wait(Loc);
    throw_asynchronous();
  }

  /// Synchronous errors will be reported through SYCL exceptions.
  /// Asynchronous errors will be passed to the async_handler passed to the
  /// queue on construction. If no async_handler was provided then
  /// asynchronous exceptions will be passed to the async_handler associated
  /// with the context if present, or the default async_handler otherwise.
  void throw_asynchronous() { Scheduler::getInstance().flushAsyncExceptions(); }

  /// Creates UR properties array.
  ///
  /// \param PropList SYCL properties.
  /// \param Order specifies whether queue is in-order or out-of-order.
  /// \param Properties UR properties array created from SYCL properties.
  static ur_queue_flags_t createUrQueueFlags(const property_list &PropList,
                                             QueueOrder Order) {
    ur_queue_flags_t CreationFlags = 0;

    if (Order == QueueOrder::OOO) {
      CreationFlags = UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE;
    }
    if (PropList.has_property<property::queue::enable_profiling>()) {
      CreationFlags |= UR_QUEUE_FLAG_PROFILING_ENABLE;
    }
    if (PropList.has_property<
            ext::oneapi::cuda::property::queue::use_default_stream>()) {
      CreationFlags |= UR_QUEUE_FLAG_USE_DEFAULT_STREAM;
    }
    // Track that priority settings are not ambiguous.
    bool PrioritySeen = false;
    auto CheckPriority = [&PrioritySeen]() {
      if (PrioritySeen)
        throw sycl::exception(
            make_error_code(errc::invalid),
            "Queue cannot be constructed with different priorities.");
      PrioritySeen = true;
    };
    // The numeric priority is passed separately, see getPriorityLevel().
    if (PropList.has_property<ext::oneapi::property::queue::priority>())
      CheckPriority();
    // Normal is the default priority, don't pass anything.
    if (PropList.has_property<ext::oneapi::property::queue::priority_normal>())
      CheckPriority();
    if (PropList.has_property<ext::oneapi::property::queue::priority_low>()) {
      CheckPriority();
      CreationFlags |= UR_QUEUE_FLAG_PRIORITY_LOW;
    }
    if (PropList.has_property<ext::oneapi::property::queue::priority_high>()) {
      CheckPriority();
      CreationFlags |= UR_QUEUE_FLAG_PRIORITY_HIGH;
    }
    {
      // Track that submission modes do not conflict.
      bool no_imm_cmdlist = PropList.has_property<
          ext::intel::property::queue::no_immediate_command_list>();
      bool imm_cmdlist = PropList.has_property<
          ext::intel::property::queue::immediate_command_list>();
      if (no_imm_cmdlist && imm_cmdlist) {
        throw sycl::exception(
            make_error_code(errc::invalid),
            "Queue cannot be constructed with conflicting submission modes.");
      }
      if (no_imm_cmdlist)
        CreationFlags |= UR_QUEUE_FLAG_SUBMISSION_BATCHED;
      if (imm_cmdlist)
        CreationFlags |= UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE;
    }
    return CreationFlags;
  }

  /// \return the numeric priority to pass to UR, or std::nullopt if the queue
  /// uses the default priority.
  std::optional<int> getPriorityLevel() const {
    namespace prop = ext::oneapi::property::queue;
    if (!has_property<prop::priority>())
      return std::nullopt;

    // {0, 0} if the device doesn't support priority levels.
    auto [Lowest, Highest] =
        MDevice.get_info<ext::oneapi::info::device::priority_range>();
    int Level = std::clamp(get_property<prop::priority>().get_priority(),
                           Highest, Lowest);
    return Level == 0 ? std::nullopt : std::optional<int>{Level};
  }

  /// Creates UR queue.
  ///
  /// \param Order specifies whether the queue being constructed as in-order
  /// or out-of-order.
  ur_queue_handle_t createQueue(QueueOrder Order) {
    ur_queue_handle_t Queue{};
    ur_context_handle_t Context = MContext->getHandleRef();
    ur_device_handle_t Device = MDevice.getHandleRef();
    ur_queue_properties_t Properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                        nullptr, 0};
    Properties.flags = createUrQueueFlags(MPropList, Order);
    ur_queue_index_properties_t IndexProperties = {
        UR_STRUCTURE_TYPE_QUEUE_INDEX_PROPERTIES, nullptr, 0};
    if (has_property<ext::intel::property::queue::compute_index>()) {
      IndexProperties.computeIndex =
          get_property<ext::intel::property::queue::compute_index>()
              .get_index();
      Properties.pNext = &IndexProperties;
    }
    ur_exp_queue_priority_properties_t PriorityProperties = {
        UR_STRUCTURE_TYPE_EXP_QUEUE_PRIORITY_PROPERTIES, nullptr, 0};
    if (std::optional<int> Level = getPriorityLevel()) {
      PriorityProperties.priority = *Level;
      PriorityProperties.pNext = Properties.pNext;
      Properties.pNext = &PriorityProperties;
    }
    getAdapter().call<UrApiKind::urQueueCreate>(Context, Device, &Properties,
                                                &Queue);

    return Queue;
  }

  /// \return a raw UR queue handle. The returned handle is not retained. It
  /// is caller responsibility to make sure queue is still alive.
  ur_queue_handle_t &getHandleRef() { return MQueue; }

  /// \return true if the queue was constructed with property specified by
  /// PropertyT.
  template <typename propertyT> bool has_property() const noexcept {
    return MPropList.has_property<propertyT>();
  }

  /// \return a copy of the property of type PropertyT that the queue was
  /// constructed with. If the queue was not constructed with the PropertyT
  /// property, a SYCL exception with errc::invalid error code will be thrown.
  template <typename propertyT> propertyT get_property() const {
    return MPropList.get_property<propertyT>();
  }

  /// Fills the memory pointed by a USM pointer with the value specified.
  ///
  /// \param Ptr is a USM pointer to the memory to fill.
  /// \param Value is a value to be set. Value is cast as an unsigned char.
  /// \param Count is a number of bytes to fill.
  /// \param DepEvents is a vector of events that specifies the kernel
  /// dependencies.
  /// \param CallerNeedsEvent specifies if the caller expects a usable event.
  /// \return an event representing the fill operation if requested, nullptr
  /// otherwise.
  EventImplPtr memset(void *Ptr, int Value, size_t Count,
                      const std::vector<event> &DepEvents,
                      bool CallerNeedsEvent);
  /// Copies data from one memory region to another, both pointed by
  /// USM pointers.
  ///
  /// \param Dest is a USM pointer to the destination memory.
  /// \param Src is a USM pointer to the source memory.
  /// \param Count is a number of bytes to copy.
  /// \param DepEvents is a vector of events that specifies the kernel
  /// dependencies.
  /// \param CallerNeedsEvent specifies if the caller expects a usable event.
  /// \return an event representing the fill operation if requested, nullptr
  /// otherwise.
  EventImplPtr memcpy(void *Dest, const void *Src, size_t Count,
                      const std::vector<event> &DepEvents,
                      bool CallerNeedsEvent, const code_location &CodeLoc);
  /// Provides additional information to the underlying runtime about how
  /// different allocations are used.
  ///
  /// \param Ptr is a USM pointer to the allocation.
  /// \param Length is a number of bytes in the allocation.
  /// \param Advice is a device-defined advice for the specified allocation.
  /// \param DepEvents is a vector of events that specifies the kernel
  /// dependencies.
  /// \param CallerNeedsEvent specifies if the caller expects a usable event.
  /// \return an event representing the advise operation if requested, nullptr
  /// otherwise.
  EventImplPtr mem_advise(const void *Ptr, size_t Length,
                          ur_usm_advice_flags_t Advice,
                          const std::vector<event> &DepEvents,
                          bool CallerNeedsEvent);

  static ThreadPool &getThreadPool() {
    return GlobalHandler::instance().getHostTaskThreadPool();
  }

  /// Gets the native handle of the SYCL queue.
  ///
  /// \return a native handle.
  ur_native_handle_t getNative(int32_t &NativeHandleDesc) const;

  void registerStreamServiceEvent(const EventImplPtr &Event) {
    std::lock_guard<std::mutex> Lock(MStreamsServiceEventsMutex);
    MStreamsServiceEvents.push_back(Event);
  }

  bool queue_empty() const;

  void queue_flush() const;

  EventImplPtr memcpyToDeviceGlobal(void *DeviceGlobalPtr, const void *Src,
                                    bool IsDeviceImageScope, size_t NumBytes,
                                    size_t Offset,
                                    const std::vector<event> &DepEvents,
                                    bool CallerNeedsEvent);
  EventImplPtr memcpyFromDeviceGlobal(void *Dest, const void *DeviceGlobalPtr,
                                      bool IsDeviceImageScope, size_t NumBytes,
                                      size_t Offset,
                                      const std::vector<event> &DepEvents,
                                      bool CallerNeedsEvent);

  void setCommandGraphUnlocked(
      const std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
          &Graph) {
    MGraph = Graph;
    MExtGraphDeps.reset();

    if (Graph) {
      MNoLastEventMode = false;
    } else {
      trySwitchingToNoEventsMode();
    }
  }

  void setCommandGraph(
      const std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
          &Graph) {
    std::lock_guard<std::mutex> Lock(MMutex);
    setCommandGraphUnlocked(Graph);
  }

  /// Put this queue into recording mode for \p Graph, acquiring both the
  /// submission mutex and the graph mutex.
  void
  beginRecordingGraph(ext::oneapi::experimental::detail::graph_impl &Graph);

  std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
  getCommandGraph() const {
    return MGraph.lock();
  }

  bool hasCommandGraph() const { return !MGraph.expired(); }

  bool isNativeRecording() const;

  struct NativeRecordingResult {
    ur_exp_graph_handle_t CapturedGraph = nullptr;
    bool RecordingActive = false;
    ur_result_t Result = UR_RESULT_SUCCESS;
  };

  /// Start native graph capture on this queue. The caller must
  /// already hold the submission mutex.
  NativeRecordingResult beginNativeRecording(ur_exp_graph_handle_t Graph);

  NativeRecordingResult endNativeRecording();

  ext::oneapi::experimental::queue_state ext_oneapi_get_state_impl() const;

  std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
  ext_oneapi_get_graph_impl() const;

  EventImplPtr submit_command_to_graph(
      ext::oneapi::experimental::detail::graph_impl &GraphImpl,
      std::unique_ptr<detail::CG> CommandGroup, sycl::detail::CGType CGType,
      sycl::ext::oneapi::experimental::node_type UserFacingNodeType =
          ext::oneapi::experimental::node_type::empty);

  unsigned long long getQueueID() { return MQueueID; }

  void *getTraceEvent() { return MTraceEvent; }

  void setExternalEvent(const event &Event) {
    MInOrderExternalEvent.set([&](std::optional<event> &InOrderExternalEvent) {
      InOrderExternalEvent = Event;
    });
  }

  std::optional<event> popExternalEvent() {
    std::optional<event> Result = std::nullopt;

    MInOrderExternalEvent.unset(
        [&](std::optional<event> &InOrderExternalEvent) {
          std::swap(Result, InOrderExternalEvent);
        });
    return Result;
  }

  const std::vector<event> &
  getExtendDependencyList(const std::vector<event> &DepEvents,
                          std::vector<event> &MutableVec,
                          std::unique_lock<std::mutex> &QueueLock);

  // Called on host task completion that could block some kernels from enqueue.
  // Approach that tracks almost all tasks to provide barrier sync for both ur
  // tasks and host tasks is applicable for out of order queues only. Not needed
  // for in order ones.
  void revisitUnenqueuedCommandsState(const EventImplPtr &CompletedHostTask);

  static context_impl *getContext(queue_impl *Queue) {
    return Queue ? &Queue->getContextImpl() : nullptr;
  }

  // Must be called under MMutex protection
  void doUnenqueuedCommandCleanup(
      const std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>
          &Graph);

  const property_list &getPropList() const { return MPropList; }

  /// Inserts a marker event at the end of the queue. Waiting for this marker
  /// will wait for the completion of all work in the queue at the time of the
  /// insertion, but will not act as a barrier unless the queue is in-order.
  EventImplPtr insertMarkerEvent() {
    auto ResEvent = detail::event_impl::create_device_event(*this);
    ur_event_handle_t UREvent = nullptr;
    getAdapter().call<UrApiKind::urEnqueueEventsWait>(getHandleRef(), 0,
                                                      nullptr, &UREvent);
    ResEvent->setHandle(UREvent);
    ResEvent->setEnqueued();
    return ResEvent;
  }

  /// Returns the async_handler associated with the queue.
  const async_handler &getAsynchHandler() const noexcept {
    return MAsyncHandler;
  }

  /// Waits for all not-yet-enqueued and host_task commands in the queue and
  /// clears the events associated with the queue (if out-of-order.)
  /// Note: This should only be called if the queue is guaranteed to be
  /// synchronized by the caller.
  void waitForRuntimeLevelCmdsAndClear();

protected:
  /// Creates the event representing a command which has already been enqueued
  /// to the backend through a scheduler bypass path.
  ///
  /// \param UREvent is the handle returned by the backend enqueue call.
  /// \param DepEvents is the list of event dependencies of the command. They
  /// are
  ///        only adopted by the event of out-of-order queues, which have to
  ///        keep them alive.
  ///
  /// \return the event representing the enqueued command.
  EventImplPtr makeEnqueuedEvent(ur_event_handle_t UREvent,
                                 std::vector<detail::EventImplPtr> &&DepEvents);

  EventImplPtr insertHelperBarrier();

  template <typename HandlerType = handler>
  EventImplPtr insertHelperBarrier(const HandlerType &Handler) {
    queue_impl &Queue = Handler.impl->get_queue();
    return Queue.insertHelperBarrier();
  }

  template <typename HandlerType = handler>
  void synchronizeWithExternalEvent(HandlerType &Handler) {
    // If there is an external event set, add it as a dependency and clear it.
    // We do not need to hold the lock as MLastEventMtx will ensure the last
    // event reflects the corresponding external event dependence as well.
    std::optional<event> ExternalEvent = popExternalEvent();
    if (ExternalEvent)
      Handler.depends_on(*ExternalEvent);
  }

  inline const detail::EventImplPtr &
  parseEvent(const detail::EventImplPtr &Event) {
    assert(!Event || !Event->isDiscarded());
    return Event;
  }

  bool trySwitchingToNoEventsMode() {
    if (MNoLastEventMode.load(std::memory_order_relaxed))
      return true;

    if (!MGraph.expired() || !isInOrder())
      return false;

    if (MDefaultGraphDeps.LastEventPtr != nullptr &&
        !Scheduler::areEventsSafeForSchedulerBypass(
            {*MDefaultGraphDeps.LastEventPtr}, *MContext))
      return false;

    MNoLastEventMode.store(true, std::memory_order_relaxed);
    MDefaultGraphDeps.LastEventPtr = nullptr;
    return true;
  }

  template <typename HandlerType = handler>
  detail::EventImplPtr
  finalizeHandlerInOrderNoEventsUnlocked(HandlerType &Handler) {
    assert(isInOrder());

    MEmpty.store(false, std::memory_order_release);

    synchronizeWithExternalEvent(Handler);

    auto Event = parseEvent(Handler.finalize());

    if (Event &&
        !Scheduler::areEventsSafeForSchedulerBypass({*Event}, *MContext)) {
      MDefaultGraphDeps.LastEventPtr = Event;
      MNoLastEventMode.store(false, std::memory_order_relaxed);
    }

    return Event;
  }

  template <typename HandlerType = handler>
  detail::EventImplPtr
  finalizeHandlerInOrderHostTaskUnlocked(HandlerType &Handler) {
    assert(isInOrder());
    assert(Handler.getType() == CGType::CodeplayHostTask ||
           (Handler.getType() == CGType::ExecCommandBuffer &&
            getSyclObjImpl(Handler)->MExecGraph->containsHostTask()));

    auto &EventToBuildDeps = MGraph.expired() ? MDefaultGraphDeps.LastEventPtr
                                              : MExtGraphDeps.LastEventPtr;

    if (EventToBuildDeps && Handler.getType() != CGType::AsyncAlloc) {
      // We are not in no-event mode, so we can use the last event.
      // depends_on after an async alloc is explicitly disallowed. Async alloc
      // handles in order queue dependencies preemptively, so we skip them.
      // Note: This could be improved by moving the handling of dependencies
      // to before calling the CGF.
      Handler.depends_on(EventToBuildDeps);
    } else if (MNoLastEventMode) {
      // There might be some operations submitted to the queue
      // but the LastEventPtr is not set. If we are to run a host_task,
      // we need to insert a barrier to ensure proper synchronization.
      Handler.depends_on(insertHelperBarrier(Handler));
    }

    MEmpty = false;
    MNoLastEventMode = false;

    synchronizeWithExternalEvent(Handler);

    EventToBuildDeps = parseEvent(Handler.finalize());
    assert(EventToBuildDeps);
    return EventToBuildDeps;
  }

  template <typename HandlerType = handler>
  detail::EventImplPtr
  finalizeHandlerInOrderWithDepsUnlocked(HandlerType &Handler) {
    // this is handled by finalizeHandlerInOrderHostTask
    assert(Handler.getType() != CGType::CodeplayHostTask);
    assert(!(Handler.getType() == CGType::ExecCommandBuffer &&
             getSyclObjImpl(Handler)->MExecGraph->containsHostTask()));

    auto &EventToBuildDeps = MGraph.expired() ? MDefaultGraphDeps.LastEventPtr
                                              : MExtGraphDeps.LastEventPtr;

    // depends_on after an async alloc is explicitly disallowed. Async alloc
    // handles in order queue dependencies preemptively, so we skip them.
    // Note: This could be improved by moving the handling of dependencies
    // to before calling the CGF.
    if (EventToBuildDeps && Handler.getType() != CGType::AsyncAlloc) {
      // If we have last event, this means we are no longer in no-event mode.
      assert(!MNoLastEventMode);
      Handler.depends_on(EventToBuildDeps);
    }

    MEmpty = false;

    synchronizeWithExternalEvent(Handler);

    EventToBuildDeps = parseEvent(Handler.finalize());
    if (EventToBuildDeps)
      MNoLastEventMode = false;

    // TODO: if the event is NOP we should be able to discard it.
    // However, NOP events are used to describe ordering for graph operations
    // Once https://github.com/intel/llvm/issues/18330 is fixed, we can
    // start relying on command buffer in-order property instead.

    return EventToBuildDeps;
  }

  template <typename HandlerType = handler>
  detail::EventImplPtr finalizeHandlerOutOfOrder(HandlerType &Handler) {
    const CGType Type = getSyclObjImpl(Handler)->MCGType;
    std::lock_guard<std::mutex> Lock{MMutex};

    MEmpty.store(false, std::memory_order_release);

    // The following code supports barrier synchronization if host task is
    // involved in the scenario. Native barriers cannot handle host task
    // dependency so in the case where some commands were not enqueued
    // (blocked), we track them to prevent barrier from being enqueued
    // earlier.
    MMissedCleanupRequests.unset(
        [&](MissedCleanupRequestsType &MissedCleanupRequests) {
          for (auto &UpdatedGraph : MissedCleanupRequests)
            doUnenqueuedCommandCleanup(UpdatedGraph);
          MissedCleanupRequests.clear();
        });
    auto &Deps = MGraph.expired() ? MDefaultGraphDeps : MExtGraphDeps;
    if (Type == CGType::Barrier && !Deps.UnenqueuedCmdEvents.empty()) {
      Handler.depends_on(Deps.UnenqueuedCmdEvents);
    }
    if (Deps.LastBarrier &&
        (Type == CGType::CodeplayHostTask || (!Deps.LastBarrier->isEnqueued())))
      Handler.depends_on(Deps.LastBarrier);

    EventImplPtr EventRetImpl = parseEvent(Handler.finalize());
    if (Type == CGType::CodeplayHostTask)
      Deps.UnenqueuedCmdEvents.push_back(EventRetImpl);
    else if (Type == CGType::Barrier || Type == CGType::BarrierWaitlist) {
      Deps.LastBarrier = EventRetImpl;
      Deps.UnenqueuedCmdEvents.clear();
    } else if (!EventRetImpl->isEnqueued()) {
      Deps.UnenqueuedCmdEvents.push_back(EventRetImpl);
    }

    return EventRetImpl;
  }

  /// Performs command group submission to the queue.
  ///
  /// \param CGF is a function object containing command group.
  /// \param SecondaryQueue is a pointer to the secondary queue.
  /// \param CallerNeedsEvent is a boolean indicating whether the event is
  ///        required by the user after the call.
  /// \param Loc is the code location of the submit call (default argument)
  /// \param SubmitInfo is additional optional information for the submission.
  /// \return a SYCL event representing submitted command group.
  detail::EventImplPtr submit_impl(const detail::type_erased_cgfo_ty &CGF,
                                   bool CallerNeedsEvent,
                                   const detail::code_location &Loc,
                                   bool IsTopCodeLoc,
                                   const detail::SubmissionInfo &SubmitInfo);

  /// Performs kernel submission to the queue.
  ///
  /// \param NDRDesc is an NDRange descriptor
  /// \param HostKernel stores the kernel lambda instance
  /// \param DeviceKernelInfo is a structure aggregating kernel related data
  /// \param CallerNeedsEvent is a boolean indicating whether the event is
  ///        required by the user after the call.
  /// \param DepEvents is a vector of dependencies of the operation.
  /// \param CodeLoc is the code location of the submit call
  /// \param IsTopCodeLoc Used to determine if the object is in a local
  ///        scope or in the top level scope.
  ///
  /// \return a SYCL event representing submitted command group or nullptr.
  EventImplPtr submit_kernel_direct_impl(
      const NDRDescT &NDRDesc, detail::HostKernelRefBase &HostKernel,
      detail::DeviceKernelInfo *DeviceKernelInfo, bool CallerNeedsEvent,
      sycl::span<const event> DepEvents,
      const detail::KernelPropertyHolderStructTy &Props,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  /// Performs graph submission to the queue.
  ///
  /// \param ExecGraph is an executable graph
  /// \param CallerNeedsEvent is a boolean indicating whether the event is
  ///        required by the user after the call.
  /// \param DepEvents is a vector of dependencies of the operation.
  /// \param CodeLoc is the code location of the submit call
  /// \param IsTopCodeLoc Used to determine if the object is in a local
  ///        scope or in the top level scope.
  ///
  /// \return a SYCL event representing submitted command group or nullptr.
  EventImplPtr submit_graph_direct_impl(
      std::shared_ptr<ext::oneapi::experimental::detail::exec_graph_impl>
          ExecGraph,
      bool CallerNeedsEvent, sycl::span<const event> DepEvents,
      const detail::code_location &CodeLoc, bool IsTopCodeLoc);

  template <typename SubmitCommandFuncType>
  EventImplPtr
  submit_direct(bool CallerNeedsEvent, sycl::span<const event> DepEvents,
                SubmitCommandFuncType &SubmitCommandFunc, detail::CGType Type,
                bool InsertBarrierForInOrderCommand);

  /// Binds Args to the kernel described by KData and submits it. KernelImpl is
  /// null when the kernel is resolved by name rather than given as an object.
  template <typename ArgT>
  void submit_kernel_args_direct_impl(
      KernelData &KData, const std::shared_ptr<detail::kernel_impl> &KernelImpl,
      sycl::span<const ArgT> Args, const detail::code_location &CodeLoc,
      bool IsTopCodeLoc);

  template <typename ArgT>
  void submit_kernel_obj_direct_impl(
      const detail::nd_range_view &RangeView,
      const std::shared_ptr<detail::kernel_impl> &KernelImpl,
      sycl::span<const ArgT> Args, const detail::code_location &CodeLoc,
      bool IsTopCodeLoc);

  /// Performs barrier submission to the queue.
  ///
  /// \param DepEvents is a vector of dependencies of the operation.
  /// \param CodeLoc is the code location of the submit call
  ///
  /// \return a SYCL event representing submitted command group or nullptr.
  EventImplPtr submit_barrier_direct_impl(
      sycl::span<const event> DepEvents, detail::CGType BarrierType,
      const detail::code_location &CodeLoc, bool CallerNeedsEvent = true,
      const EventImplPtr &EventForReuse = nullptr);

  /// Helper function for submitting a memory operation with a handler.
  /// \param DepEvents is a vector of dependencies of the operation.
  /// \param HandlerFunc is a function that submits the operation with a
  ///        handler.
  /// \return an event representing the submitted command group if requested,
  /// nullptr otherwise.
  template <typename HandlerFuncT>
  EventImplPtr submitWithHandler(const std::vector<event> &DepEvents,
                                 bool CallerNeedsEvent,
                                 HandlerFuncT HandlerFunc);

  /// Performs submission of a memory operation directly if scheduler can be
  /// bypassed, or with a handler otherwise.
  ///
  /// \param DepEvents is a vector of dependencies of the operation.
  /// \param CallerNeedsEvent specifies if the caller needs an event from this
  ///        memory operation.
  /// \param HandlerFunc is a function that submits the operation with a
  ///        handler.
  /// \param MemMngrFunc is a function that forwards its arguments to the
  ///        appropriate memory manager function.
  /// \param MemMngrArgs are all the arguments that need to be passed to memory
  ///        manager except the last three: dependencies, UR event and
  ///        EventImplPtr are filled out by this helper.
  /// \return an event representing the submitted operation if requested,
  /// nullptr otherwise.
  template <typename HandlerFuncT, typename MemMngrFuncT,
            typename... MemMngrArgTs>
  EventImplPtr
  submitMemOpHelper(const std::vector<event> &DepEvents, bool CallerNeedsEvent,
                    HandlerFuncT HandlerFunc, MemMngrFuncT MemMngrFunc,
                    MemMngrArgTs &&...MemOpArgs);

#ifdef XPTI_ENABLE_INSTRUMENTATION
  // When instrumentation is enabled emits trace event for wait begin and
  // returns the telemetry event generated for the wait
  void *instrumentationProlog(const detail::code_location &CodeLoc,
                              std::string &Name, xpti::stream_id_t StreamID,
                              uint64_t &iid);
  // Uses events generated by the Prolog and emits wait done event
  void instrumentationEpilog(void *TelementryEvent, std::string &Name,
                             xpti::stream_id_t StreamID, uint64_t IId);
#endif

  // We need to emit a queue_create notification when a queue object is created
  void constructorNotification();

  // We need to emit a queue_destroy notification when a queue object is
  // destroyed
  void destructorNotification();

  /// Stores an event that should be associated with the queue
  ///
  /// \param EventImpl is the event to be stored
  void addEvent(const detail::EventImplPtr &EventImpl);

  /// Stores an event that should be associated with the queue with
  /// the queue lock already acquired by caller.
  ///
  /// \param EventImpl is the event to be stored
  void addEventUnlocked(const detail::EventImplPtr &EventImpl);

  /// Protects all the fields that can be changed by class' methods.
  mutable std::mutex MMutex;

  device_impl &MDevice;
  const std::shared_ptr<context_impl> MContext;

  /// These events are tracked, but not owned, by the queue.
  std::vector<std::weak_ptr<event_impl>> MEventsWeak;

  const async_handler MAsyncHandler;
  const property_list MPropList;

  ur_queue_handle_t MQueue;

  // Access should be guarded with MMutex
  struct DependencyTrackingItems {
    // This event is employed for enhanced dependency tracking with in-order
    // queue
    EventImplPtr LastEventPtr;
    // The following two items are employed for proper out of order enqueue
    // ordering
    std::vector<EventImplPtr> UnenqueuedCmdEvents;
    EventImplPtr LastBarrier;

    void reset() {
      LastEventPtr = nullptr;
      UnenqueuedCmdEvents.clear();
      LastBarrier = nullptr;
    }
  } MDefaultGraphDeps, MExtGraphDeps;

  // Implement check-lock-check pattern to not lock empty MData as the locks
  // come with runtime overhead.
  template <typename DataType> class CheckLockCheck {
    DataType MData;
    std::atomic_bool MIsSet = false;
    mutable std::mutex MDataMtx;

  public:
    template <typename F> void set(F &&func) {
      std::lock_guard<std::mutex> Lock(MDataMtx);
      MIsSet.store(true, std::memory_order_release);
      std::forward<F>(func)(MData);
    }
    template <typename F> void unset(F &&func) {
      if (MIsSet.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> Lock(MDataMtx);
        if (MIsSet.load(std::memory_order_acquire)) {
          std::forward<F>(func)(MData);
          MIsSet.store(false, std::memory_order_release);
        }
      }
    }
    DataType read() {
      if (!MIsSet.load(std::memory_order_acquire))
        return DataType{};
      std::lock_guard<std::mutex> Lock(MDataMtx);
      return MData;
    }
  };

  const bool MIsInorder;

  // Specifies whether this queue records last event. This can only
  // be true if the queue is in-order, the command graph is not
  // associated with the queue and there has never been any host
  // tasks submitted to the queue.
  std::atomic<bool> MNoLastEventMode = false;

  // Used exclusively in getLastEvent and queue_empty() implementations
  std::atomic<bool> MEmpty = true;

  std::vector<EventImplPtr> MStreamsServiceEvents;
  std::mutex MStreamsServiceEventsMutex;

  // All member variable defined here  are needed for the SYCL instrumentation
  // layer. Do not guard these variables below with XPTI_ENABLE_INSTRUMENTATION
  // to ensure we have the same object layout when the macro in the library and
  // SYCL app are not the same.
  void *MTraceEvent = nullptr;
  /// The instance ID of the trace event for queue object
  uint64_t MInstanceID = 0;

  // This event can be optionally provided by users for in-order queues to add
  // an additional dependency for the subsequent submission in to the queue.
  // Access to the event should be guarded with mutex.
  // NOTE: std::optional must not be exposed in the ABI.
  CheckLockCheck<std::optional<event>> MInOrderExternalEvent;

public:
  const bool MIsProfilingEnabled;

protected:
  // Command graph which is associated with this queue for the purposes of
  // recording commands to it.
  std::weak_ptr<ext::oneapi::experimental::detail::graph_impl> MGraph{};

  unsigned long long MQueueID;
  static std::atomic<unsigned long long> MNextAvailableQueueID;

  using MissedCleanupRequestsType = std::deque<
      std::shared_ptr<ext::oneapi::experimental::detail::graph_impl>>;
  CheckLockCheck<MissedCleanupRequestsType> MMissedCleanupRequests;

  friend class sycl::ext::oneapi::experimental::detail::node_impl;

  void verifyProps(const property_list &Props) const;
};

} // namespace detail
} // namespace _V1
} // namespace sycl
