//==-------------- queue.cpp -----------------------------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/backend_impl.hpp>
#include <detail/event_impl.hpp>
#include <detail/queue_impl.hpp>
#include <sycl/detail/common.hpp>
#include <sycl/event.hpp>
#include <sycl/exception_list.hpp>
#include <sycl/handler.hpp>
#include <sycl/kernel.hpp>
#include <sycl/queue.hpp>

#include <algorithm>

namespace sycl {
inline namespace _V1 {

queue::queue(const context &SyclContext, const device_selector &DeviceSelector,
             const async_handler &AsyncHandler, const property_list &PropList) {
  const std::vector<device> Devs = SyclContext.get_devices();

  auto Comp = [&DeviceSelector](const device &d1, const device &d2) {
    return DeviceSelector(d1) < DeviceSelector(d2);
  };

  const device &SyclDevice = *std::max_element(Devs.begin(), Devs.end(), Comp);

  impl = detail::queue_impl::create(*detail::getSyclObjImpl(SyclDevice),
                                    *detail::getSyclObjImpl(SyclContext),
                                    AsyncHandler, PropList);
}

queue::queue(const context &SyclContext, const device &SyclDevice,
             const async_handler &AsyncHandler, const property_list &PropList) {
  impl = detail::queue_impl::create(*detail::getSyclObjImpl(SyclDevice),
                                    *detail::getSyclObjImpl(SyclContext),
                                    AsyncHandler, PropList);
}

queue::queue(const device &SyclDevice, const async_handler &AsyncHandler,
             const property_list &PropList) {
  impl = detail::queue_impl::create(*detail::getSyclObjImpl(SyclDevice),
                                    AsyncHandler, PropList);
}

queue::queue(const context &SyclContext, const device_selector &deviceSelector,
             const property_list &PropList)
    : queue(SyclContext, deviceSelector,
            detail::getSyclObjImpl(SyclContext)->get_async_handler(),
            PropList) {}

queue::queue(const context &SyclContext, const device &SyclDevice,
             const property_list &PropList)
    : queue(SyclContext, SyclDevice,
            detail::getSyclObjImpl(SyclContext)->get_async_handler(),
            PropList) {}

queue::queue(OpenCLCommandQueueT clQueue, const context &SyclContext,
             const async_handler &AsyncHandler) {
  const property_list PropList{};
  impl = detail::queue_impl::create(
      // TODO(pi2ur): Don't cast straight from cl_command_queue
      reinterpret_cast<ur_queue_handle_t>(clQueue),
      *detail::getSyclObjImpl(SyclContext), AsyncHandler, PropList);
}

OpenCLCommandQueueT queue::get() const { return impl->get(); }

context queue::get_context() const { return impl->get_context(); }

device queue::get_device() const { return impl->get_device(); }

ext::oneapi::experimental::queue_state queue::ext_oneapi_get_state() const {
  return impl->ext_oneapi_get_state_impl();
}

ext::oneapi::experimental::command_graph<
    ext::oneapi::experimental::graph_state::modifiable>
queue::ext_oneapi_get_graph() const {
  return sycl::detail::createSyclObjFromImpl<
      ext::oneapi::experimental::command_graph<
          ext::oneapi::experimental::graph_state::modifiable>>(
      impl->ext_oneapi_get_graph_impl());
}

void queue::throw_asynchronous() { impl->throw_asynchronous(); }

namespace {
event memOpHelper(detail::EventImplPtr &&EventImpl) {
  assert(EventImpl);
  return detail::createSyclObjFromImpl<event>(std::move(EventImpl));
}
} // namespace

event queue::memset(void *Ptr, int Value, size_t Count,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(
      impl->memset(Ptr, Value, Count, {}, /*CallerNeedsEvent=*/true));
}

event queue::memset(void *Ptr, int Value, size_t Count, event DepEvent,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->memset(Ptr, Value, Count, {DepEvent},
                                  /*CallerNeedsEvent=*/true));
}

event queue::memset(void *Ptr, int Value, size_t Count,
                    const std::vector<event> &DepEvents,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->memset(Ptr, Value, Count, DepEvents,
                                  /*CallerNeedsEvent=*/true));
}

event queue::memcpy(void *Dest, const void *Src, size_t Count,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->memcpy(Dest, Src, Count, {},
                                  /*CallerNeedsEvent=*/true,
                                  TlsCodeLocCapture.query()));
}

event queue::memcpy(void *Dest, const void *Src, size_t Count, event DepEvent,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->memcpy(Dest, Src, Count, {DepEvent},
                                  /*CallerNeedsEvent=*/true,
                                  TlsCodeLocCapture.query()));
}

event queue::memcpy(void *Dest, const void *Src, size_t Count,
                    const std::vector<event> &DepEvents,
                    const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->memcpy(Dest, Src, Count, DepEvents,
                                  /*CallerNeedsEvent=*/true,
                                  TlsCodeLocCapture.query()));
}

event queue::mem_advise(const void *Ptr, size_t Length, int Advice,
                        const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->mem_advise(Ptr, Length,
                                      ur_usm_advice_flags_t(Advice), {},
                                      /*CallerNeedsEvent=*/true));
}

event queue::mem_advise(const void *Ptr, size_t Length, int Advice,
                        event DepEvent, const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->mem_advise(Ptr, Length,
                                      ur_usm_advice_flags_t(Advice), {DepEvent},
                                      /*CallerNeedsEvent=*/true));
}

event queue::mem_advise(const void *Ptr, size_t Length, int Advice,
                        const std::vector<event> &DepEvents,
                        const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return memOpHelper(impl->mem_advise(Ptr, Length,
                                      ur_usm_advice_flags_t(Advice), DepEvents,
                                      /*CallerNeedsEvent=*/true));
}

event queue::submit_with_event_impl(const detail::type_erased_cgfo_ty &CGF,
                                    const detail::SubmissionInfo &SubmitInfo,
                                    const detail::code_location &CodeLoc,
                                    bool IsTopCodeLoc) const {
  return impl->submit_with_event(CGF, SubmitInfo, CodeLoc, IsTopCodeLoc);
}

void queue::submit_without_event_impl(const detail::type_erased_cgfo_ty &CGF,
                                      const detail::SubmissionInfo &SubmitInfo,
                                      const detail::code_location &CodeLoc,
                                      bool IsTopCodeLoc) const {
  impl->submit_without_event(CGF, SubmitInfo, CodeLoc, IsTopCodeLoc);
}

void queue::wait_proxy(const detail::code_location &CodeLoc) {
  impl->wait(CodeLoc);
}

void queue::wait_and_throw_proxy(const detail::code_location &CodeLoc) {
  impl->wait_and_throw(CodeLoc);
}

/// Prevents any commands submitted afterward to this queue from executing
/// until all commands previously submitted to this queue have entered the
/// complete state.
///
/// \param CodeLoc is the code location of the submit call (default argument)
/// \return a SYCL event object, which corresponds to the queue the command
/// group is being enqueued on.
event queue::ext_oneapi_submit_barrier(const detail::code_location &CodeLoc) {
  return impl->submit_barrier_direct_with_event({}, detail::CGType::Barrier,
                                                CodeLoc);
}

/// Prevents any commands submitted afterward to this queue from executing
/// until all events in WaitList have entered the complete state. If WaitList
/// is empty, then ext_oneapi_submit_barrier has no effect.
///
/// \param WaitList is a vector of valid SYCL events that need to complete
/// before barrier command can be executed.
/// \param CodeLoc is the code location of the submit call (default argument)
/// \return a SYCL event object, which corresponds to the queue the command
/// group is being enqueued on.
event queue::ext_oneapi_submit_barrier(const std::vector<event> &WaitList,
                                       const detail::code_location &CodeLoc) {
  return impl->submit_barrier_direct_with_event(
      WaitList, detail::CGType::BarrierWaitlist, CodeLoc);
}

template <typename Param>
typename detail::is_queue_info_desc<Param>::return_type
queue::get_info() const {
  return impl->get_info<Param>();
}

#define __SYCL_QUEUE_INFO_INST(NAME, RETURN_T)                                 \
  template __SYCL_EXPORT RETURN_T queue::get_info<info::queue::NAME>() const;
__SYCL_QUEUE_INFO_INST(context, sycl::context)
__SYCL_QUEUE_INFO_INST(device, sycl::device)
#ifndef __INTEL_PREVIEW_BREAKING_CHANGES
__SYCL_QUEUE_INFO_INST(reference_count, uint32_t)
#endif // __INTEL_PREVIEW_BREAKING_CHANGES
#undef __SYCL_QUEUE_INFO_INST

template <typename Param>
typename detail::is_backend_info_desc<Param>::return_type
queue::get_backend_info() const {
  return impl->get_backend_info<Param>();
}

bool queue::is_in_order() const {
  return has_property<property::queue::in_order>();
}

backend queue::get_backend() const noexcept { return getImplBackend(impl); }

bool queue::ext_oneapi_empty() const { return impl->queue_empty(); }

bool queue::khr_empty() const { return impl->queue_empty(); }

void queue::khr_flush() const { return impl->queue_flush(); }

void queue::ext_oneapi_prod() { impl->flush(); }

ur_native_handle_t queue::getNative(int32_t &NativeHandleDesc) const {
  return impl->getNative(NativeHandleDesc);
}

event queue::memcpyToDeviceGlobal(void *DeviceGlobalPtr, const void *Src,
                                  bool IsDeviceImageScope, size_t NumBytes,
                                  size_t Offset,
                                  const std::vector<event> &DepEvents) {
  return memOpHelper(impl->memcpyToDeviceGlobal(
      DeviceGlobalPtr, Src, IsDeviceImageScope, NumBytes, Offset, DepEvents,
      /*CallerNeedsEvent=*/true));
}

event queue::memcpyFromDeviceGlobal(void *Dest, const void *DeviceGlobalPtr,
                                    bool IsDeviceImageScope, size_t NumBytes,
                                    size_t Offset,
                                    const std::vector<event> &DepEvents) {
  return memOpHelper(impl->memcpyFromDeviceGlobal(
      Dest, DeviceGlobalPtr, IsDeviceImageScope, NumBytes, Offset, DepEvents,
      /*CallerNeedsEvent=*/true));
}

sycl::detail::optional<event> queue::ext_oneapi_get_last_event_impl() const {
  if (!is_in_order())
    throw sycl::exception(
        make_error_code(errc::invalid),
        "ext_oneapi_get_last_event() can only be called on in-order queues.");

  return impl->getLastEvent();
}

void queue::ext_oneapi_set_external_event(const event &external_event) {
  if (!is_in_order())
    throw sycl::exception(make_error_code(errc::invalid),
                          "ext_oneapi_set_external_event() can only be called "
                          "on in-order queues.");
  return impl->setExternalEvent(external_event);
}

const property_list &queue::getPropList() const { return impl->getPropList(); }

event submit_kernel_direct_with_event_impl(
    const queue &Queue, const detail::nd_range_view &RangeView,
    detail::HostKernelRefBase &HostKernel,
    detail::DeviceKernelInfo *DeviceKernelInfo,
    sycl::span<const event> DepEvents,
    const detail::KernelPropertyHolderStructTy &Props,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  return detail::getSyclObjImpl(Queue)->submit_kernel_direct_with_event(
      RangeView, HostKernel, DeviceKernelInfo, DepEvents, Props, CodeLoc,
      IsTopCodeLoc);
}

void submit_kernel_direct_without_event_impl(
    const queue &Queue, const detail::nd_range_view &RangeView,
    detail::HostKernelRefBase &HostKernel,
    detail::DeviceKernelInfo *DeviceKernelInfo,
    sycl::span<const event> DepEvents,
    const detail::KernelPropertyHolderStructTy &Props,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  detail::getSyclObjImpl(Queue)->submit_kernel_direct_without_event(
      RangeView, HostKernel, DeviceKernelInfo, DepEvents, Props, CodeLoc,
      IsTopCodeLoc);
}

void submit_kernel_obj_direct_without_event_impl(
    const queue &Queue, const detail::nd_range_view &RangeView,
    const kernel &Kernel, const detail::KernelArgView *Args, size_t NumArgs,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  detail::getSyclObjImpl(Queue)->submit_kernel_obj_direct_without_event(
      RangeView, detail::getSyclObjImpl(Kernel), {Args, NumArgs}, CodeLoc,
      IsTopCodeLoc);
}

void submit_kernel_obj_direct_without_event_impl(
    const queue &Queue, const detail::nd_range_view &RangeView,
    const kernel &Kernel, const ext::oneapi::experimental::raw_kernel_arg *Args,
    size_t NumArgs, const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  detail::getSyclObjImpl(Queue)->submit_kernel_obj_direct_without_event(
      RangeView, detail::getSyclObjImpl(Kernel), {Args, NumArgs}, CodeLoc,
      IsTopCodeLoc);
}

void submit_free_function_direct_without_event_impl(
    const queue &Queue, const detail::nd_range_view &RangeView,
    detail::DeviceKernelInfo *DeviceKernelInfo,
    const detail::KernelArgView *Args, size_t NumArgs,
    const detail::KernelPropertyHolderStructTy &Props,
    const detail::code_location &CodeLoc, bool IsTopCodeLoc) {
  detail::getSyclObjImpl(Queue)->submit_free_function_direct_without_event(
      RangeView, DeviceKernelInfo, {Args, NumArgs}, Props, CodeLoc,
      IsTopCodeLoc);
}

event submit_graph_direct_with_event_impl(
    const queue &Queue,
    ext::oneapi::experimental::command_graph<
        ext::oneapi::experimental::graph_state::executable> &G,
    sycl::span<const event> DepEvents, const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  return detail::getSyclObjImpl(Queue)->submit_graph_direct_with_event(
      detail::getSyclObjImpl(G), DepEvents, TlsCodeLocCapture.query(),
      TlsCodeLocCapture.isToplevel());
}

void submit_graph_direct_without_event_impl(
    const queue &Queue,
    ext::oneapi::experimental::command_graph<
        ext::oneapi::experimental::graph_state::executable> &G,
    sycl::span<const event> DepEvents, const detail::code_location &CodeLoc) {
  detail::tls_code_loc_t TlsCodeLocCapture(CodeLoc);
  detail::getSyclObjImpl(Queue)->submit_graph_direct_without_event(
      detail::getSyclObjImpl(G), DepEvents, TlsCodeLocCapture.query(),
      TlsCodeLocCapture.isToplevel());
}

} // namespace _V1
} // namespace sycl

size_t std::hash<sycl::queue>::operator()(const sycl::queue &Q) const {
  // Compared to using the impl pointer, the unique ID helps avoid hash
  // collisions with previously destroyed queues.
  return std::hash<unsigned long long>()(
      sycl::detail::getSyclObjImpl(Q)->getQueueID());
}
