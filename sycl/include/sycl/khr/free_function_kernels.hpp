//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the sycl_khr_free_function_kernels
/// extension.
///
//===----------------------------------------------------------------------===//
#pragma once

#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

#include <sycl/detail/get_device_kernel_info.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/free_function_traits.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/khr/free_function_commands.hpp>
#include <sycl/nd_item.hpp>

#include <tuple>
#include <type_traits>

#ifdef __SYCL_DEVICE_ONLY__
#define SYCL_KHR_KERNEL()                                                      \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]
#else
#define SYCL_KHR_KERNEL()
#endif

namespace sycl {
inline namespace _V1 {
namespace khr {

template <auto *Func> struct kernel_function_s {};

template <auto *Func> inline constexpr kernel_function_s<Func> kernel_function;

// Stands for the nd_item of the calling work-item in a call to
// launch_grouped. It is not an nd_item and does not convert to one: only
// SYCL_KHR_KERNEL_CALL, which resolves the kernel as if a leading placeholder
// were an nd_item<Dimensions>, treats it as one.
template <int Dimensions> struct nd_item_arg_t {
  // Read by __builtin_sycl_resolve_kernel_function.
  using __sycl_khr_argument_type = nd_item<Dimensions>;
};

template <int Dimensions>
inline constexpr nd_item_arg_t<Dimensions> nd_item_arg{};

} // namespace khr

namespace detail::khr_free_function_kernels {

template <typename T> struct is_nd_item_arg : std::false_type {};
template <int Dimensions>
struct is_nd_item_arg<khr::nd_item_arg_t<Dimensions>> : std::true_type {};

template <typename... Ts>
inline constexpr bool has_nd_item_arg_v =
    (is_nd_item_arg<std::remove_cv_t<std::remove_reference_t<Ts>>>::value ||
     ...);

template <auto *Func>
using params_t =
    ext::oneapi::experimental::detail::free_function_kernel_params_t<Func>;

// Whether the first parameter of Func is an nd_item<Dimensions> taken by value,
// which the device compiler initializes and which is not a kernel argument.
template <auto *Func, int Dimensions, typename Params = params_t<Func>>
struct takes_nd_item : std::false_type {};
template <auto *Func, int Dimensions, typename First, typename... Rest>
struct takes_nd_item<Func, Dimensions, std::tuple<First, Rest...>>
    : std::is_same<std::remove_cv_t<First>, nd_item<Dimensions>> {};

template <typename Params> struct drop_first;
template <typename First, typename... Rest>
struct drop_first<std::tuple<First, Rest...>> {
  using type = std::tuple<Rest...>;
};

// The kernel arguments of Func: its parameters other than the leading
// nd_item, if any.
template <auto *Func>
using kernel_arg_params_t = typename drop_first<params_t<Func>>::type;

template <auto *Func, typename... Args>
using enable_if_launchable_t =
    std::enable_if_t<is_khr_kernel_v<Func> && !has_nd_item_arg_v<Args...> &&
                     std::is_invocable_v<decltype(Func), Args...>>;

template <auto *Func, int Dimensions, typename... Args>
using enable_if_nd_item_launchable_t = std::enable_if_t<
    is_khr_kernel_v<Func> && !has_nd_item_arg_v<Args...> &&
    takes_nd_item<Func, Dimensions>::value &&
    std::is_invocable_v<decltype(Func), nd_item<Dimensions>, Args...>>;

} // namespace detail::khr_free_function_kernels

namespace khr {

template <auto *Func, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_launchable_t<Func, Args...>
launch_task(const queue &q, kernel_function_s<Func>, Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::single_task_free_submit<
      ffk::params_t<Func>, Args...>(q,
                                    &sycl::detail::getDeviceKernelInfo<Func>(),
                                    std::forward<Args>(args)...);
}

template <auto *Func, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_launchable_t<Func, Args...>
launch_task(handler &h, kernel_function_s<Func>, Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::setKernelArgs<ffk::params_t<Func>>(
      h, std::forward<Args>(args)...);
  h.single_task_free_function(&sycl::detail::getDeviceKernelInfo<Func>());
}

template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_launchable_t<Func, Args...>
launch_grouped(const queue &q, range<Dims> global, range<Dims> local,
               kernel_function_s<Func>, Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::nd_launch_free_submit<
      Dims, ffk::params_t<Func>, Args...>(
      q, nd_range<Dims>(global, local),
      &sycl::detail::getDeviceKernelInfo<Func>(), std::forward<Args>(args)...);
}

template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_launchable_t<Func, Args...>
launch_grouped(handler &h, range<Dims> global, range<Dims> local,
               kernel_function_s<Func>, Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::setKernelArgs<ffk::params_t<Func>>(
      h, std::forward<Args>(args)...);
  h.nd_launch_free_function(&sycl::detail::getDeviceKernelInfo<Func>(),
                            nd_range<Dims>(global, local),
                            ext::oneapi::experimental::empty_properties_t{});
}

// Launches a kernel whose first parameter is an nd_item<Dims>. That parameter
// is not a kernel argument: the placeholder nd_item_arg<Dims> stands for it,
// and the kernel receives the nd_item of the calling work-item.
template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_nd_item_launchable_t<
    Func, Dims, Args...>
launch_grouped(const queue &q, range<Dims> global, range<Dims> local,
               kernel_function_s<Func>, const nd_item_arg_t<Dims> &,
               Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::nd_launch_free_submit<
      Dims, ffk::kernel_arg_params_t<Func>, Args...>(
      q, nd_range<Dims>(global, local),
      &sycl::detail::getDeviceKernelInfo<Func>(), std::forward<Args>(args)...);
}

template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_nd_item_launchable_t<
    Func, Dims, Args...>
launch_grouped(handler &h, range<Dims> global, range<Dims> local,
               kernel_function_s<Func>, const nd_item_arg_t<Dims> &,
               Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::setKernelArgs<
      ffk::kernel_arg_params_t<Func>>(h, std::forward<Args>(args)...);
  h.nd_launch_free_function(&sycl::detail::getDeviceKernelInfo<Func>(),
                            nd_range<Dims>(global, local),
                            ext::oneapi::experimental::empty_properties_t{});
}

template <auto *Func>
std::enable_if_t<sycl::detail::is_khr_kernel_v<Func>, kernel_id>
get_kernel_id() {
  return sycl::detail::get_kernel_id_impl(sycl::detail::string_view(
      sycl::detail::FreeFunctionInfoData<Func>::getFunctionName()));
}

} // namespace khr
} // namespace _V1
} // namespace sycl

// Resolves the kernel the way the call kernel-name(args...) would, with an
// nd_item_arg<Dims> argument resolving as an nd_item<Dims>.
#if __has_builtin(__builtin_sycl_resolve_kernel_function) &&                   \
    !defined(__SYCL_EXTERNAL_HOST_COMPILER__)
#define SYCL_KHR_KERNEL_CALL(NAME, ...)                                        \
  ::sycl::khr::kernel_function<__builtin_sycl_resolve_kernel_function(         \
      NAME, ##__VA_ARGS__)>,                                                   \
      ##__VA_ARGS__
#endif

#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
