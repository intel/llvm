//==-------- kernel_launch_helper.hpp --- SYCL kernel launch utilities ----==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <sycl/detail/abi_check.hpp>
#include <sycl/detail/cg_types.hpp>
#include <sycl/detail/helpers.hpp>
#include <sycl/detail/is_device_copyable.hpp>
#include <sycl/detail/type_traits.hpp>
#include <sycl/ext/intel/experimental/fp_control_kernel_properties.hpp>
#include <sycl/ext/intel/experimental/kernel_execution_properties.hpp>
#include <sycl/ext/oneapi/experimental/cluster_group_prop.hpp>
#include <sycl/ext/oneapi/experimental/use_root_sync_prop.hpp>
#include <sycl/ext/oneapi/experimental/virtual_functions.hpp>
#include <sycl/ext/oneapi/kernel_properties.hpp>
#include <sycl/ext/oneapi/work_group_scratch_memory.hpp>
#include <sycl/kernel_handler.hpp>
#include <sycl/khr/kernel_properties.hpp>

#include <assert.h>
#include <optional>
#include <tuple>
#include <type_traits>

namespace sycl {
inline namespace _V1 {
namespace detail {

enum class WrapAs { single_task, parallel_for, parallel_for_work_group };

// True if `T` is a property list that can be passed to a kernel invocation
// function: a sycl_ext_oneapi_kernel_properties one, or a
// sycl_khr_kernel_properties one.
template <typename T>
struct is_kernel_property_list
    : ext::oneapi::experimental::is_property_list<T> {};
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
template <typename... Props>
struct is_kernel_property_list<khr::properties<Props...>>
    : khr::property::detail::is_property_list_for<khr::properties<Props...>,
                                                  khr::property::tag::kernel> {
};
#endif

// The sycl_ext_oneapi_kernel_properties properties in the kernel property list
// `PropertiesT`.
template <typename PropertiesT>
using OneapiKernelProperties = std::conditional_t<
    ext::oneapi::experimental::is_property_list_v<PropertiesT>, PropertiesT,
    ext::oneapi::experimental::empty_properties_t>;

// The name and value of the IR attribute the compile-time kernel property
// `Prop` is lowered to.
template <typename Prop, typename = void>
struct KernelPropertyMetaInfo
    : ext::oneapi::experimental::detail::PropertyMetaInfo<Prop> {};
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
template <typename Prop>
struct KernelPropertyMetaInfo<Prop, std::enable_if_t<khr::is_property_v<Prop>>>
    : khr::property::detail::kernel_property_ir_attribute<Prop> {};

// Library-side diagnostics of the sycl_khr_kernel_properties getter of the
// (decayed) kernel function object type `KernelType`. A kernel function object
// must not embed properties via both get(properties_tag) and
// sycl_khr_kernel_properties(sycl::khr::property::tag::kernel).
template <typename KernelType> constexpr void diagnoseKhrKernelProperties() {
  khr::property::detail::diagnose_embedded_kernel_properties<KernelType>();
  static_assert(
      !(ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
            KernelType>::value &&
        khr::property::detail::has_kernel_properties_get<KernelType>::value),
      "A kernel function object must not embed kernel properties via both "
      "get(sycl::ext::oneapi::experimental::properties_tag) and "
      "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel).");
}

constexpr bool isSameIRAttributeName(const char *LHS, const char *RHS) {
  for (; *LHS && *LHS == *RHS; ++LHS, ++RHS)
    ;
  return *LHS == *RHS;
}

// True if the sycl_khr_kernel_properties property `KhrProp` is lowered to the
// same IR attribute as one of the other kernel properties `Props`.
template <typename KhrProp, typename... Props>
constexpr bool isConflictingKhrKernelProperty() {
  return (isSameIRAttributeName(KernelPropertyMetaInfo<KhrProp>::name,
                                KernelPropertyMetaInfo<Props>::name) ||
          ...);
}

// True if none of the sycl_khr_kernel_properties properties in the
// `std::tuple` `KhrPropsT` conflicts with the other kernel properties `Props`.
template <typename KhrPropsT, typename... Props>
struct NoKhrKernelPropertyConflicts;
template <typename... KhrProps, typename... Props>
struct NoKhrKernelPropertyConflicts<std::tuple<KhrProps...>, Props...>
    : std::bool_constant<(
          !isConflictingKhrKernelProperty<KhrProps, Props...>() && ...)> {};

template <typename KhrProp, typename... KhrProps>
constexpr int countSameIRAttributeName() {
  return (int(isSameIRAttributeName(KernelPropertyMetaInfo<KhrProp>::name,
                                    KernelPropertyMetaInfo<KhrProps>::name)) +
          ... + 0);
}

// True if no two of the sycl_khr_kernel_properties properties `KhrProps`, from
// the getter and the kernel invocation function, are lowered to the same IR
// attribute.
template <typename... KhrProps>
struct HasUniqueKhrKernelProperties
    : std::bool_constant<(
          (countSameIRAttributeName<KhrProps, KhrProps...>() == 1) && ...)> {};
#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

// Helper for merging properties with ones defined in an optional kernel functor
// getter.
template <typename KernelType, typename PropertiesT, typename Cond = void>
struct GetMergedKernelProperties {
  using type = OneapiKernelProperties<PropertiesT>;
};
template <typename KernelType, typename PropertiesT>
struct GetMergedKernelProperties<
    KernelType, PropertiesT,
    std::enable_if_t<ext::oneapi::experimental::detail::
                         HasKernelPropertiesGetMethod<KernelType>::value>> {
  using get_method_properties =
      typename ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
          KernelType>::properties_t;
  static_assert(
      ext::oneapi::experimental::is_property_list<get_method_properties>::value,
      "get(sycl::ext::oneapi::experimental::properties_tag) member in kernel "
      "functor class must return a valid property list.");
  using type = ext::oneapi::experimental::detail::merged_properties_t<
      OneapiKernelProperties<PropertiesT>, get_method_properties>;
};

// The sycl_khr_kernel_properties properties of a kernel, as a `std::tuple`:
// those embedded via the getter of the kernel function object type
// `KernelType`, and those in the kernel property list `PropertiesT`.
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
template <typename PropertiesT> struct KhrPropertiesAsTuple {
  using type = std::tuple<>;
};
template <typename... Props>
struct KhrPropertiesAsTuple<khr::properties<Props...>> {
  using type = std::tuple<Props...>;
};
template <typename KernelType, typename PropertiesT>
struct GetKhrKernelProperties {
  using type = decltype(std::tuple_cat(
      std::declval<typename KhrPropertiesAsTuple<
          typename khr::property::detail::embedded_kernel_properties<
              KernelType>::properties_t>::type>(),
      std::declval<typename KhrPropertiesAsTuple<PropertiesT>::type>()));
};
#else
template <typename KernelType, typename PropertiesT>
struct GetKhrKernelProperties {
  using type = std::tuple<>;
};
#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

// The kernel properties of the kernels of a reduction, whose kernel function
// object is the last of `Rest`, for the kernel properties `Props` passed
// alongside the reductions. Reductions wrap the kernel function object, so the
// properties embedded via its sycl_khr_kernel_properties getter are passed in
// place of `Props`.
// TODO: Reductions currently only accept oneapi property lists. Need to
// figure out a clean way to make them work with khr kernel property lists as
// well.
template <typename PropertiesT, typename... RestT>
auto getReductionKernelProperties(const PropertiesT &Props,
                                  [[maybe_unused]] const RestT &...Rest) {
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
  auto Identity = [](const auto &x) -> decltype(auto) { return x; };
  const auto &KernelObj = (Identity(Rest), ...);
  using KernelType =
      std::remove_cv_t<std::remove_reference_t<decltype(KernelObj)>>;
  using EmbeddedProps =
      khr::property::detail::embedded_kernel_properties<KernelType>;
  diagnoseKhrKernelProperties<KernelType>();
  if constexpr (EmbeddedProps::has_valid_get &&
                !ext::oneapi::experimental::detail::
                    HasKernelPropertiesGetMethod<KernelType>::value) {
    static_assert(
        std::is_same_v<PropertiesT,
                       ext::oneapi::experimental::empty_properties_t>,
        "Kernel properties must not be passed alongside reductions if the "
        "kernel function object embeds kernel properties via "
        "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel).");
    auto EmbeddedPropsOrList =
        KernelObj.sycl_khr_kernel_properties(khr::property::tag::kernel{});
    if constexpr (khr::is_property_v<decltype(EmbeddedPropsOrList)>)
      return khr::properties{EmbeddedPropsOrList};
    else
      return EmbeddedPropsOrList;
  } else
#endif
    return Props;
}

struct KernelWrapperHelperFuncs {

#ifdef SYCL_LANGUAGE_VERSION
#ifndef __INTEL_SYCL_USE_INTEGRATION_HEADERS
#define __SYCL_KERNEL_ATTR__ [[clang::sycl_kernel_entry_point(KernelName)]]
#else
#define __SYCL_KERNEL_ATTR__ [[clang::sycl_kernel]]
#endif // __INTEL_SYCL_USE_INTEGRATION_HEADERS
#else
#define __SYCL_KERNEL_ATTR__
#endif // SYCL_LANGUAGE_VERSION

  // NOTE: the name of this function - "kernel_single_task" - is used by the
  // Front End to determine kernel invocation kind.
  template <typename KernelName, typename KernelType, typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      "sycl-single-task", KernelPropertyMetaInfo<Props>::name..., nullptr,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif

  __SYCL_KERNEL_ATTR__ static void
  kernel_single_task(const KernelType &KernelFunc) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc();
#else
    (void)KernelFunc;
#endif
  }

  // NOTE: the name of this function - "kernel_single_task" - is used by the
  // Front End to determine kernel invocation kind.
  template <typename KernelName, typename KernelType, typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      "sycl-single-task", KernelPropertyMetaInfo<Props>::name..., nullptr,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif
  __SYCL_KERNEL_ATTR__ static void
  kernel_single_task(const KernelType &KernelFunc, kernel_handler KH) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc(KH);
#else
    (void)KernelFunc;
    (void)KH;
#endif
  }

  // NOTE: the name of these functions - "kernel_parallel_for" - are used by the
  // Front End to determine kernel invocation kind.
  template <typename KernelName, typename ElementType, typename KernelType,
            typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      KernelPropertyMetaInfo<Props>::name...,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif
  __SYCL_KERNEL_ATTR__ static void
  kernel_parallel_for(const KernelType &KernelFunc) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc(detail::Builder::getElement(detail::declptr<ElementType>()));
#else
    (void)KernelFunc;
#endif
  }

  // NOTE: the name of these functions - "kernel_parallel_for" - are used by the
  // Front End to determine kernel invocation kind.
  template <typename KernelName, typename ElementType, typename KernelType,
            typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      KernelPropertyMetaInfo<Props>::name...,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif
  __SYCL_KERNEL_ATTR__ static void
  kernel_parallel_for(const KernelType &KernelFunc, kernel_handler KH) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc(detail::Builder::getElement(detail::declptr<ElementType>()), KH);
#else
    (void)KernelFunc;
    (void)KH;
#endif
  }

  // NOTE: the name of this function - "kernel_parallel_for_work_group" - is
  // used by the Front End to determine kernel invocation kind.
  template <typename KernelName, typename ElementType, typename KernelType,
            typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      KernelPropertyMetaInfo<Props>::name...,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif
  __SYCL_KERNEL_ATTR__ static void
  kernel_parallel_for_work_group(const KernelType &KernelFunc) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc(detail::Builder::getElement(detail::declptr<ElementType>()));
#else
    (void)KernelFunc;
#endif
  }

  // NOTE: the name of this function - "kernel_parallel_for_work_group" - is
  // used by the Front End to determine kernel invocation kind.
  template <typename KernelName, typename ElementType, typename KernelType,
            typename... Props>
#ifdef __SYCL_DEVICE_ONLY__
  [[__sycl_detail__::add_ir_attributes_function(
      KernelPropertyMetaInfo<Props>::name...,
      KernelPropertyMetaInfo<Props>::value...)]]
#endif
  __SYCL_KERNEL_ATTR__ static void
  kernel_parallel_for_work_group(const KernelType &KernelFunc,
                                 kernel_handler KH) {
#ifdef __SYCL_DEVICE_ONLY__
    KernelFunc(detail::Builder::getElement(detail::declptr<ElementType>()), KH);
#else
    (void)KernelFunc;
    (void)KH;
#endif
  }
}; // KernelWrapperSingletonFunc

// The KernelWrapper below has two purposes.
//
// First, from SYCL 2020, Table 129 (Member functions of the `handler ` class)
//   > The callable ... can optionally take a `kernel_handler` ... in
//   > which case the SYCL runtime will construct an instance of
//   > `kernel_handler` and pass it to the callable.
//
// Note: "..." due to slight wording variability between
// single_task/parallel_for (e.g. only parameter vs last). This helper class
// calls `kernel_*` entry points (both hardcoded names known to FE and special
// device-specific entry point attributes) with proper arguments (with/without
// `kernel_handler` argument, depending on the signature of the SYCL kernel
// function).
//
// Second, it performs a few checks and some properties processing (including
// the one provided via `sycl_ext_oneapi_kernel_properties` extension by
// embedding them into the kernel's type).

template <
    WrapAs WrapAsVal, typename KernelName, typename KernelType,
    typename ElementType,
    typename PropertiesT = ext::oneapi::experimental::empty_properties_t,
    typename MergedPropertiesT = typename detail::GetMergedKernelProperties<
        KernelType, PropertiesT>::type,
    typename KhrPropertiesT =
        typename detail::GetKhrKernelProperties<KernelType, PropertiesT>::type>
struct KernelWrapper;
template <WrapAs WrapAsVal, typename KernelName, typename KernelType,
          typename ElementType, typename PropertiesT, typename... MergedProps,
          typename... KhrProps>
struct KernelWrapper<
    WrapAsVal, KernelName, KernelType, ElementType, PropertiesT,
    ext::oneapi::experimental::detail::properties_t<MergedProps...>,
    std::tuple<KhrProps...>> : public KernelWrapperHelperFuncs {

  static void wrap([[maybe_unused]] const KernelType &KernelFunc) {
#ifdef __SYCL_DEVICE_ONLY__
    detail::CheckDeviceCopyable<KernelType>();
#endif
    // Note: the static_assert below need to be run on both the host and the
    // device ends to avoid test issues, so don't put it into the #ifdef
    // __SYCL_DEVICE_ONLY__ directive above print out diagnostic message if
    // the kernel functor has a get(properties_tag) member, but it's not const
    static_assert(
        (ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
            const KernelType &>::value) ||
            !(ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
                KernelType>::value),
        "get(sycl::ext::oneapi::experimental::properties_tag) member in "
        "kernel functor class must be declared as a const member function");
#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
    diagnoseKhrKernelProperties<KernelType>();
    // Two getters are diagnosed above.
    constexpr bool HasTwoGetters =
        ext::oneapi::experimental::detail::HasKernelPropertiesGetMethod<
            KernelType>::value &&
        khr::property::detail::has_kernel_properties_get<KernelType>::value;
    static_assert(
        HasTwoGetters || NoKhrKernelPropertyConflicts<std::tuple<KhrProps...>,
                                                      MergedProps...>::value,
        "A kernel property embedded via "
        "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel) must "
        "not also be specified as a sycl_ext_oneapi_kernel_properties "
        "property.");
    static_assert(
        HasUniqueKhrKernelProperties<KhrProps...>::value,
        "A kernel property embedded via "
        "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel) "
        "must not also be passed to the kernel invocation function.");
#endif
    auto L = [&](auto &&...args) {
      if constexpr (WrapAsVal == WrapAs::single_task) {
        kernel_single_task<KernelName, KernelType, MergedProps..., KhrProps...>(
            std::forward<decltype(args)>(args)...);
      } else if constexpr (WrapAsVal == WrapAs::parallel_for) {
        kernel_parallel_for<KernelName, ElementType, KernelType, MergedProps...,
                            KhrProps...>(std::forward<decltype(args)>(args)...);
      } else if constexpr (WrapAsVal == WrapAs::parallel_for_work_group) {
        kernel_parallel_for_work_group<KernelName, ElementType, KernelType,
                                       MergedProps..., KhrProps...>(
            std::forward<decltype(args)>(args)...);
      } else {
        // Always false, but template-dependent. Can't compare `WrapAsVal`
        // with itself because of `-Wtautological-compare` warning.
        static_assert(!std::is_same_v<KernelName, KernelName>,
                      "Unexpected WrapAsVal");
      }
    };
    if constexpr (detail::KernelLambdaHasKernelHandlerArgT<
                      KernelType, ElementType>::value) {
      kernel_handler KH;
      L(KernelFunc, KH);
    } else {
      L(KernelFunc);
    }
  }
}; // KernelWrapper struct

// This namespace encapsulates everything related to parsing kernel launch
// properties.
inline namespace kernel_launch_properties_v1 {

template <typename key, typename = void> struct MarshalledProperty;

// Generic implementation for runtime properties.
template <typename PropertyTy>
struct MarshalledProperty<
    PropertyTy,
    std::enable_if_t<!std::is_empty_v<PropertyTy> &&
                     std::is_same_v<PropertyTy, typename PropertyTy::key_t>>> {
  std::optional<PropertyTy> MProperty;

  template <typename InputPropertyTy>
  MarshalledProperty(const InputPropertyTy &Props) {
    (void)Props;
    if constexpr (InputPropertyTy::template has_property<PropertyTy>())
      MProperty = Props.template get_property<PropertyTy>();
  }

  MarshalledProperty() = default;
};

// Generic implementation for properties with non-template value_t.
template <typename PropertyTy>
struct MarshalledProperty<
    PropertyTy,
    // `std::void_t<typename PropertyTy::value_t>` should be enough, but MSVC
    // had a bug: https://godbolt.org/z/TTjsM1cWE
    std::enable_if_t<std::is_same_v<typename PropertyTy::value_t,
                                    typename PropertyTy::value_t>>> {
  bool MPresent = false;

  template <typename InputPropertyTy>
  MarshalledProperty(const InputPropertyTy &) {
    using namespace sycl::ext::oneapi::experimental;
    MPresent = InputPropertyTy::template has_property<
        sycl::ext::oneapi::experimental::use_root_sync_key>();
  }

  MarshalledProperty() = default;
};

// Specialization for work group progress property.
template <typename PropertyTy>
struct MarshalledProperty<
    PropertyTy,
    std::enable_if_t<check_type_in_v<
        PropertyTy, sycl::ext::oneapi::experimental::work_group_progress_key,
        sycl::ext::oneapi::experimental::sub_group_progress_key,
        sycl::ext::oneapi::experimental::work_item_progress_key>>> {

  using forward_progress_guarantee =
      sycl::ext::oneapi::experimental::forward_progress_guarantee;
  using execution_scope = sycl::ext::oneapi::experimental::execution_scope;

  std::optional<forward_progress_guarantee> MFPGuarantee;
  std::optional<execution_scope> MFPCoordinationScope;

  template <typename InputPropertyTy>
  MarshalledProperty(const InputPropertyTy &Props) {
    (void)Props;

    if constexpr (InputPropertyTy::template has_property<PropertyTy>()) {
      MFPGuarantee = Props.template get_property<PropertyTy>().guarantee;
      MFPCoordinationScope =
          Props.template get_property<PropertyTy>().coordinationScope;
    }
  }

  MarshalledProperty() = default;
};

template <typename... keys> struct PropsHolder : MarshalledProperty<keys>... {
  bool MEmpty = true;

  template <typename PropertiesT,
            class = typename std::enable_if_t<
                ext::oneapi::experimental::is_property_list_v<PropertiesT>>>
  PropsHolder(PropertiesT Props)
      : MarshalledProperty<keys>(Props)...,
        MEmpty(((!PropertiesT::template has_property<keys>() && ...))) {}

  PropsHolder() = default;

  constexpr bool isEmpty() const { return MEmpty; }

  template <typename PropertyCastKey> constexpr auto get() const {
    return static_cast<const MarshalledProperty<PropertyCastKey> *>(this);
  }
};

using KernelPropertyHolderStructTy =
    PropsHolder<sycl::ext::oneapi::experimental::work_group_scratch_size,
                sycl::ext::intel::experimental::cache_config_key,
                sycl::ext::oneapi::experimental::use_root_sync_key,
                sycl::ext::oneapi::experimental::work_group_progress_key,
                sycl::ext::oneapi::experimental::sub_group_progress_key,
                sycl::ext::oneapi::experimental::work_item_progress_key,
                sycl::ext::oneapi::experimental::cuda::cluster_size_key<1>,
                sycl::ext::oneapi::experimental::cuda::cluster_size_key<2>,
                sycl::ext::oneapi::experimental::cuda::cluster_size_key<3>>;

#ifndef __SYCL_DEVICE_ONLY__
static_assert(alignof(KernelPropertyHolderStructTy) >= alignof(void *),
              __SYCL_ABI_PACKING_ERROR);
#endif

template <typename PropertiesT> constexpr void validateKernelProperties() {
  using namespace sycl::ext::oneapi::experimental;

  if constexpr (PropertiesT::template has_property<work_group_size_key>()) {
    constexpr auto WGSize =
        PropertiesT::template get_property<work_group_size_key>();

    if constexpr (PropertiesT::template has_property<
                      max_work_group_size_key>()) {
      constexpr auto MaxWGSize =
          PropertiesT::template get_property<max_work_group_size_key>();
      constexpr auto WGDimensions = decltype(WGSize)::dimensions;
      constexpr auto MaxWGDimensions = decltype(MaxWGSize)::dimensions;

      static_assert(
          WGDimensions == MaxWGDimensions,
          "work_group_size and max_work_group_size dimensionality must match");
      if constexpr (WGDimensions == MaxWGDimensions) {
        static_assert(WGDimensions < 1 || WGSize[0] <= MaxWGSize[0],
                      "work_group_size must not exceed max_work_group_size");
        static_assert(WGDimensions < 2 || WGSize[1] <= MaxWGSize[1],
                      "work_group_size must not exceed max_work_group_size");
        static_assert(WGDimensions < 3 || WGSize[2] <= MaxWGSize[2],
                      "work_group_size must not exceed max_work_group_size");
      }
    }

    if constexpr (PropertiesT::template has_property<
                      max_linear_work_group_size_key>()) {
      constexpr auto Dimensions = decltype(WGSize)::dimensions;
      constexpr auto LinearSize = WGSize[0] * (Dimensions > 1 ? WGSize[1] : 1) *
                                  (Dimensions > 2 ? WGSize[2] : 1);
      constexpr auto MaxLinearWGSize =
          PropertiesT::template get_property<max_linear_work_group_size_key>();

      static_assert(
          LinearSize < MaxLinearWGSize.value,
          "work_group_size must not exceed max_linear_work_group_size");
    }
  }
}

/// Note: it is important that this function *does not* depend on kernel
/// name or kernel type, because then it will be instantiated for every
/// kernel, even though body of those instantiated functions could be almost
/// the same, thus unnecessary increasing compilation time.
template <bool IsESIMDKernel = false, typename PropertiesT,
          class = typename std::enable_if_t<
              ext::oneapi::experimental::is_property_list_v<PropertiesT>>>
constexpr KernelPropertyHolderStructTy
extractKernelProperties(PropertiesT Props) {
  validateKernelProperties<PropertiesT>();
  static_assert(
      !PropertiesT::template has_property<
          sycl::ext::intel::experimental::fp_control_key>() ||
          (PropertiesT::template has_property<
               sycl::ext::intel::experimental::fp_control_key>() &&
           IsESIMDKernel),
      "Floating point control property is supported for ESIMD kernels only.");
  static_assert(
      !PropertiesT::template has_property<
          sycl::ext::oneapi::experimental::indirectly_callable_key>(),
      "indirectly_callable property cannot be applied to SYCL kernels");

  return KernelPropertyHolderStructTy(Props);
}

#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
// sycl_khr_kernel_properties properties are applied through the kernel's IR
// attributes only.
template <bool IsESIMDKernel = false, typename... Props>
constexpr KernelPropertyHolderStructTy
extractKernelProperties(const khr::properties<Props...> &) {
  return {};
}
#endif
} // namespace kernel_launch_properties_v1

} // namespace detail
} // namespace _V1
} // namespace sycl
