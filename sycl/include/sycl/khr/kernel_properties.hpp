//==---- kernel_properties.hpp --- sycl_khr_kernel_properties extension ----==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of the sycl_khr_kernel_properties extension: the
// `khr::property::tag::kernel` tag type, the `work_group_size`,
// `work_group_size_hint` and `sub_group_size` kernel properties, and the
// machinery that extracts properties embedded in a named function object via
// a `sycl_khr_kernel_properties(khr::property::tag::kernel) const` member
// function.
//
// The device compiler lowers the kernel properties to the IR attributes given
// by `kernel_property_ir_attribute` below.
//
//===----------------------------------------------------------------------===//

#pragma once

#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

#include <sycl/feature_test.hpp> // for SYCL_KHR_KERNEL_PROPERTIES
#include <sycl/khr/properties.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace sycl {
inline namespace _V1 {
namespace khr {
namespace property {

namespace tag {
// Unlike the other tag types, this one is complete: it is also the parameter
// type of the `sycl_khr_kernel_properties` member function used to embed kernel
// properties.
struct kernel {};
} // namespace tag

namespace key {
struct work_group_size
    : property::detail::property_key_base<work_group_size, true> {};
struct work_group_size_hint
    : property::detail::property_key_base<work_group_size_hint, true> {};
struct sub_group_size
    : property::detail::property_key_base<sub_group_size, true> {};
} // namespace key

namespace detail {
template <std::size_t... Dims> constexpr bool all_non_zero() {
  return ((Dims != 0) && ...);
}

template <std::size_t... Dims>
struct work_group_size_property
    : property_base<work_group_size_property<Dims...>, key::work_group_size> {
  static_assert(sizeof...(Dims) >= 1 && sizeof...(Dims) <= 3,
                "sycl::khr::property::work_group_size requires 1, 2 or 3 "
                "dimensions.");
  static_assert(all_non_zero<Dims...>(),
                "sycl::khr::property::work_group_size must only contain "
                "non-zero values.");
  static constexpr std::size_t value[sizeof...(Dims)] = {Dims...};
};

template <std::size_t... Dims>
struct work_group_size_hint_property
    : property_base<work_group_size_hint_property<Dims...>,
                    key::work_group_size_hint> {
  static_assert(sizeof...(Dims) >= 1 && sizeof...(Dims) <= 3,
                "sycl::khr::property::work_group_size_hint requires 1, 2 or 3 "
                "dimensions.");
  static_assert(all_non_zero<Dims...>(),
                "sycl::khr::property::work_group_size_hint must only contain "
                "non-zero values.");
  static constexpr std::size_t value[sizeof...(Dims)] = {Dims...};
};

template <std::uint32_t Size>
struct sub_group_size_property
    : property_base<sub_group_size_property<Size>, key::sub_group_size> {
  static_assert(Size != 0, "sycl::khr::property::sub_group_size must be a "
                           "non-zero value.");
  static constexpr std::uint32_t value = Size;
};
} // namespace detail

template <std::size_t... Dims>
inline constexpr detail::work_group_size_property<Dims...> work_group_size;

template <std::size_t... Dims>
inline constexpr detail::work_group_size_hint_property<Dims...>
    work_group_size_hint;

template <std::uint32_t Size>
inline constexpr detail::sub_group_size_property<Size> sub_group_size;

} // namespace property

template <>
struct is_property_key_for<property::key::work_group_size,
                           property::tag::kernel> : std::true_type {};
template <>
struct is_property_key_for<property::key::work_group_size_hint,
                           property::tag::kernel> : std::true_type {};
template <>
struct is_property_key_for<property::key::sub_group_size, property::tag::kernel>
    : std::true_type {};

namespace property::detail {

// Return type of `declval<T>().sycl_khr_kernel_properties(tag::kernel{})`, if
// well formed, without cv-qualifiers: `sycl_khr_kernel_properties` may be
// declared to return the type of a property variable, e.g.
// `decltype(work_group_size<8>)`, which is const.
template <typename T, typename = void>
struct has_kernel_properties_get : std::false_type {};
template <typename T>
struct has_kernel_properties_get<
    T, std::void_t<decltype(std::declval<T>().sycl_khr_kernel_properties(
           std::declval<tag::kernel>()))>> : std::true_type {
  using return_type =
      std::remove_cv_t<decltype(std::declval<T>().sycl_khr_kernel_properties(
          std::declval<tag::kernel>()))>;
};

// The property or property list `R` as a property list.
template <typename R, typename = void> struct as_properties {
  using type = properties<>;
};
template <typename... Ps> struct as_properties<properties<Ps...>> {
  using type = properties<Ps...>;
};
template <typename R>
struct as_properties<R, std::enable_if_t<is_property_v<R>>> {
  using type = properties<R>;
};

// The kernel properties embedded in the (decayed) kernel function object type
// `KernelType`.
template <typename KernelType> struct embedded_kernel_properties_impl {
private:
  using const_get = has_kernel_properties_get<const KernelType &>;

  template <typename T, bool = T::value> struct return_type_of {
    using type = properties<>;
  };
  template <typename T> struct return_type_of<T, true> {
    using type = typename T::return_type;
  };

public:
  static constexpr bool has_non_const_get =
      !const_get::value && (has_kernel_properties_get<KernelType>::value ||
                            has_kernel_properties_get<KernelType &>::value);

  using return_type = typename return_type_of<const_get>::type;
  static constexpr bool is_valid =
      is_property_or_list_for_v<return_type, tag::kernel>;
  static constexpr bool has_valid_get = const_get::value && is_valid;

  // The embedded properties as a property list. Empty if there is no (valid)
  // getter, so that only the diagnostics below are reported.
  using properties_t = typename as_properties<
      std::conditional_t<is_valid, return_type, properties<>>>::type;
};

template <typename KernelType>
using embedded_kernel_properties = embedded_kernel_properties_impl<
    std::remove_cv_t<std::remove_reference_t<KernelType>>>;

// Library-side diagnostics of the getter of the (decayed) kernel function
// object type `KernelType`. Conflicts between the embedded properties and
// kernel attributes are diagnosed by the device compiler.
template <typename KernelType>
constexpr void diagnose_embedded_kernel_properties() {
  using Props = embedded_kernel_properties_impl<KernelType>;
  static_assert(!Props::has_non_const_get,
                "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel) "
                "member in kernel "
                "function object must be declared as a const member function.");
  static_assert(
      Props::is_valid,
      "The return type of "
      "sycl_khr_kernel_properties(sycl::khr::property::tag::kernel) must "
      "be a property or a property list for which "
      "sycl::khr::is_property_or_list_for_v<R, "
      "sycl::khr::property::tag::kernel> is true.");
}

constexpr std::size_t num_decimal_digits(std::size_t Value) {
  std::size_t NumDigits = 1;
  for (; Value >= 10; Value /= 10)
    ++NumDigits;
  return NumDigits;
}

// The comma-separated decimal representation of `Values`, e.g. "8,4".
template <std::size_t... Values> struct size_list_str {
private:
  // Including the commas and the null terminator.
  static constexpr std::size_t size = ((num_decimal_digits(Values) + 1) + ...);
  struct storage {
    char data[size] = {};
  };
  static constexpr storage make() {
    storage Str;
    const std::size_t List[] = {Values...};
    std::size_t Pos = 0;
    for (std::size_t Value : List) {
      if (Pos != 0)
        Str.data[Pos++] = ',';
      Pos += num_decimal_digits(Value);
      std::size_t End = Pos;
      do {
        Str.data[--End] = static_cast<char>('0' + Value % 10);
        Value /= 10;
      } while (Value != 0);
    }
    return Str;
  }
  // The device compiler reads IR attribute values from char arrays
  // initialized with character constants.
  template <char... Chars> struct chars {
    static constexpr char value[] = {Chars...};
  };
  template <std::size_t... Is>
  static constexpr const char *value_of(std::index_sequence<Is...>) {
    return chars<make().data[Is]...>::value;
  }

public:
  static constexpr const char *value =
      value_of(std::make_index_sequence<size>{});
};

// The name and value of the IR attribute the kernel property `Property` is
// lowered to.
template <typename Property> struct kernel_property_ir_attribute;
template <std::size_t... Dims>
struct kernel_property_ir_attribute<work_group_size_property<Dims...>> {
  static constexpr const char *name = "sycl-work-group-size";
  static constexpr const char *value = size_list_str<Dims...>::value;
};
template <std::size_t... Dims>
struct kernel_property_ir_attribute<work_group_size_hint_property<Dims...>> {
  static constexpr const char *name = "sycl-work-group-size-hint";
  static constexpr const char *value = size_list_str<Dims...>::value;
};
template <std::uint32_t Size>
struct kernel_property_ir_attribute<sub_group_size_property<Size>> {
  static constexpr const char *name = "sycl-sub-group-size";
  static constexpr std::uint32_t value = Size;
};

} // namespace property::detail
} // namespace khr
} // namespace _V1
} // namespace sycl

#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
