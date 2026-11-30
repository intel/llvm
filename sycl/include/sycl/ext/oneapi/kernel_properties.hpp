//==----------- kernel_properties.hpp - SYCL kernel properties ------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <array>
#include <stddef.h>
#include <stdint.h>
#include <sycl/aspects.hpp>
#include <sycl/ext/oneapi/experimental/forward_progress.hpp>
#include <sycl/ext/oneapi/free_function_kernel_properties.hpp>
#include <sycl/ext/oneapi/properties.hpp>
#include <sycl/khr/kernel_properties.hpp>
#include <type_traits>
#include <utility>

namespace sycl {
inline namespace _V1 {
namespace ext::oneapi::experimental {

struct properties_tag {};

struct device_has_key
    : detail::compile_time_property_key<detail::PropKind::DeviceHas> {
  template <aspect... Aspects>
  using value_t = property_value<device_has_key,
                                 std::integral_constant<aspect, Aspects>...>;
};

template <aspect... Aspects>
struct property_value<device_has_key,
                      std::integral_constant<aspect, Aspects>...>
    : detail::property_base<
          property_value<device_has_key,
                         std::integral_constant<aspect, Aspects>...>,
          detail::PropKind::DeviceHas, device_has_key> {
  static constexpr std::array<aspect, sizeof...(Aspects)> value{Aspects...};
};

template <aspect... Aspects>
inline constexpr device_has_key::value_t<Aspects...> device_has;

struct work_group_progress_key
    : detail::compile_time_property_key<detail::PropKind::WorkGroupProgress> {
  template <forward_progress_guarantee Guarantee,
            execution_scope CoordinationScope>
  using value_t = property_value<
      work_group_progress_key,
      std::integral_constant<forward_progress_guarantee, Guarantee>,
      std::integral_constant<execution_scope, CoordinationScope>>;
};

struct sub_group_progress_key
    : detail::compile_time_property_key<detail::PropKind::SubGroupProgress> {
  template <forward_progress_guarantee Guarantee,
            execution_scope CoordinationScope>
  using value_t = property_value<
      sub_group_progress_key,
      std::integral_constant<forward_progress_guarantee, Guarantee>,
      std::integral_constant<execution_scope, CoordinationScope>>;
};

struct work_item_progress_key
    : detail::compile_time_property_key<detail::PropKind::WorkItemProgress> {
  template <forward_progress_guarantee Guarantee,
            execution_scope CoordinationScope>
  using value_t = property_value<
      work_item_progress_key,
      std::integral_constant<forward_progress_guarantee, Guarantee>,
      std::integral_constant<execution_scope, CoordinationScope>>;
};

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
struct property_value<
    work_group_progress_key,
    std::integral_constant<forward_progress_guarantee, Guarantee>,
    std::integral_constant<execution_scope, CoordinationScope>>
    : detail::property_base<
          property_value<
              work_group_progress_key,
              std::integral_constant<forward_progress_guarantee, Guarantee>,
              std::integral_constant<execution_scope, CoordinationScope>>,
          detail::PropKind::WorkGroupProgress, work_group_progress_key> {
  static constexpr forward_progress_guarantee guarantee = Guarantee;
  static constexpr execution_scope coordinationScope = CoordinationScope;
};

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
struct property_value<
    sub_group_progress_key,
    std::integral_constant<forward_progress_guarantee, Guarantee>,
    std::integral_constant<execution_scope, CoordinationScope>>
    : detail::property_base<
          property_value<
              sub_group_progress_key,
              std::integral_constant<forward_progress_guarantee, Guarantee>,
              std::integral_constant<execution_scope, CoordinationScope>>,
          detail::PropKind::SubGroupProgress, sub_group_progress_key> {
  static constexpr forward_progress_guarantee guarantee = Guarantee;
  static constexpr execution_scope coordinationScope = CoordinationScope;
};

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
struct property_value<
    work_item_progress_key,
    std::integral_constant<forward_progress_guarantee, Guarantee>,
    std::integral_constant<execution_scope, CoordinationScope>>
    : detail::property_base<
          property_value<
              work_item_progress_key,
              std::integral_constant<forward_progress_guarantee, Guarantee>,
              std::integral_constant<execution_scope, CoordinationScope>>,
          detail::PropKind::WorkItemProgress, work_item_progress_key> {
  static constexpr forward_progress_guarantee guarantee = Guarantee;
  static constexpr execution_scope coordinationScope = CoordinationScope;
};

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
inline constexpr work_group_progress_key::value_t<Guarantee, CoordinationScope>
    work_group_progress;

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
inline constexpr sub_group_progress_key::value_t<Guarantee, CoordinationScope>
    sub_group_progress;

template <forward_progress_guarantee Guarantee,
          execution_scope CoordinationScope>
inline constexpr work_item_progress_key::value_t<Guarantee, CoordinationScope>
    work_item_progress;

namespace detail {
template <sycl::aspect... Aspects>
struct HasCompileTimeEffect<device_has_key::value_t<Aspects...>>
    : std::true_type {};
template <aspect... Aspects>
struct PropertyMetaInfo<device_has_key::value_t<Aspects...>> {
  static constexpr const char *name = "sycl-device-has";
  static constexpr const char *value =
      SizeListToStr<static_cast<size_t>(Aspects)...>::value;
};

template <typename T, typename = void>
struct HasKernelPropertiesGetMethod : std::false_type {};

template <typename T>
struct HasKernelPropertiesGetMethod<T,
                                    std::void_t<decltype(std::declval<T>().get(
                                        std::declval<properties_tag>()))>>
    : std::true_type {
  using properties_t =
      decltype(std::declval<T>().get(std::declval<properties_tag>()));
};

#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
// Library-side diagnostics of the sycl_khr_kernel_properties getter of the
// (decayed) kernel function object type `KernelType`. A kernel function object
// must not embed properties via both get(properties_tag) and
// sycl_khr_kernel_properties(sycl::khr::property::tag::kernel).
template <typename KernelType> constexpr void diagnoseKhrKernelProperties() {
  khr::property::detail::diagnose_embedded_kernel_properties<KernelType>();
  static_assert(
      !(HasKernelPropertiesGetMethod<KernelType>::value &&
        khr::property::detail::has_kernel_properties_get<KernelType>::value),
      "A kernel function object must not embed kernel properties via both "
      "get(sycl::ext::oneapi::experimental::properties_tag) and "
      "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel).");
}
#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

// Adds the properties embedded via the sycl_khr_kernel_properties getter of the
// kernel function object (the last of `RestT`) to the properties passed
// explicitly alongside reductions, as reductions wrap the kernel function
// object.
template <typename... RestT, typename PropertiesT>
auto MergeKhrGetMethodProperties(const PropertiesT &Props) {
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
  using KernelType = std::remove_cv_t<std::remove_reference_t<
      properties_nth_type_t<sizeof...(RestT) - 1, RestT...>>>;
  diagnoseKhrKernelProperties<KernelType>();
  return merge_properties(
      Props, typename khr::property::detail::embedded_kernel_properties<
                 KernelType>::oneapi_properties_t{});
#else
  return Props;
#endif
}

template <typename... RestT>
auto RetrieveGetMethodPropertiesOrEmpty(RestT &&...Rest) {
  auto Identity = [](const auto &x) -> decltype(auto) { return x; };
  const auto &KernelObj = (Identity(Rest), ...);
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
  // The kernel function object is wrapped (e.g. by reductions), so the
  // properties embedded via the sycl_khr_kernel_properties getter are handed
  // over as their oneapi equivalents.
  diagnoseKhrKernelProperties<
      std::remove_cv_t<std::remove_reference_t<decltype(KernelObj)>>>();
  using EmptyOrKhrProps =
      typename khr::property::detail::embedded_kernel_properties<
          decltype(KernelObj)>::oneapi_properties_t;
#else
  using EmptyOrKhrProps = ext::oneapi::experimental::empty_properties_t;
#endif
  if constexpr (ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
                    decltype(KernelObj)>::value) {
    return KernelObj.get(ext::oneapi::experimental::properties_tag{});
  } else {
    return EmptyOrKhrProps{};
  }
}

} // namespace detail
} // namespace ext::oneapi::experimental
} // namespace _V1
} // namespace sycl