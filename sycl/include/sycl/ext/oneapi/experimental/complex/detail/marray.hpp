//===- marray.hpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "common.hpp"
#include "complex.hpp"

#include <sycl/detail/common.hpp>
#include <sycl/marray.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace sycl {
inline namespace _V1 {

/// Specialization of sycl::marray for the complex class of
/// sycl_ext_oneapi_complex. It has the interface of the primary template,
/// except that the operators complex does not support are deleted.
template <typename T, std::size_t NumElements>
class marray<ext::oneapi::experimental::complex<T>, NumElements> {
public:
  using value_type = ext::oneapi::experimental::complex<T>;
  using reference = value_type &;
  using const_reference = const value_type &;
  using iterator = value_type *;
  using const_iterator = const value_type *;

private:
  value_type MData[NumElements];

  // Trait for checking if an argument type is either convertible to the data
  // type or an array of types convertible to the data type.
  template <typename ArgT>
  struct IsSuitableArgType : std::is_convertible<ArgT, value_type> {};
  template <typename ArgT, std::size_t N>
  struct IsSuitableArgType<marray<ArgT, N>>
      : std::is_convertible<ArgT, value_type> {};

  template <typename... ArgTN>
  struct AllSuitableArgTypes : std::conjunction<IsSuitableArgType<ArgTN>...> {};

  // Utilities for creating an std::array from a constructor argument.
  template <typename DataT, typename ArgT, std::size_t... Is>
  static constexpr std::array<DataT, sizeof...(Is)>
  MArrayToArray(const marray<ArgT, sizeof...(Is)> &A,
                std::index_sequence<Is...>) {
    return {static_cast<DataT>(A.MData[Is])...};
  }
  template <typename DataT, typename ArgT, std::size_t N>
  static constexpr std::array<DataT, N>
  FlattenMArrayArgHelper(const marray<ArgT, N> &A) {
    return MArrayToArray<DataT>(A, std::make_index_sequence<N>());
  }
  template <typename DataT, typename ArgT>
  static constexpr auto FlattenMArrayArgHelper(const ArgT &A) {
    return std::array<DataT, 1>{static_cast<DataT>(A)};
  }
  template <typename DataT, typename ArgT> struct FlattenMArrayArg {
    constexpr auto operator()(const ArgT &A) const {
      return FlattenMArrayArgHelper<DataT>(A);
    }
  };

  template <typename... ArgTN>
  using MArrayArgArrayCreator =
      sycl::detail::ArrayCreator<value_type, FlattenMArrayArg, ArgTN...>;

  // The other marray types read MData when an marray of this type is passed
  // to their constructors.
  template <typename Type_, std::size_t NumElements_> friend class marray;

  template <std::size_t... Is>
  constexpr marray(const std::array<value_type, NumElements> &Arr,
                   std::index_sequence<Is...>)
      : MData{Arr[Is]...} {}

  template <std::size_t... Is>
  constexpr marray(const value_type &Arg, std::index_sequence<Is...>)
      : MData{((void)Is, Arg)...} {}

public:
  constexpr marray() = default;

  explicit constexpr marray(const value_type &Arg)
      : marray{Arg, std::make_index_sequence<NumElements>()} {}

  template <typename... ArgTN,
            typename = std::enable_if_t<AllSuitableArgTypes<ArgTN...>::value &&
                                        sycl::detail::GetMArrayArgsSize<
                                            ArgTN...>::value == NumElements>>
  constexpr marray(const ArgTN &...Args)
      : marray{MArrayArgArrayCreator<ArgTN...>::Create(Args...),
               std::make_index_sequence<NumElements>()} {}

  constexpr marray(const marray &Rhs) = default;
  constexpr marray(marray &&Rhs) = default;

  // Available only when: NumElements == 1
  template <std::size_t Size = NumElements,
            typename = std::enable_if_t<Size == 1>>
  operator value_type() const {
    return MData[0];
  }

  static constexpr std::size_t size() noexcept { return NumElements; }

  reference operator[](std::size_t Index) { return MData[Index]; }
  const_reference operator[](std::size_t Index) const { return MData[Index]; }

  marray &operator=(const marray &Rhs) = default;

  // broadcasting operator
  marray &operator=(const value_type &Rhs) {
    for (std::size_t I = 0; I < NumElements; ++I)
      MData[I] = Rhs;
    return *this;
  }

  iterator begin() { return MData; }
  const_iterator begin() const { return MData; }
  iterator end() { return MData + NumElements; }
  const_iterator end() const { return MData + NumElements; }

#ifdef __SYCL_CPLX_MARRAY_BINOP
#error "Undefine __SYCL_CPLX_MARRAY_BINOP macro"
#endif
#define __SYCL_CPLX_MARRAY_BINOP(BINOP, OPASSIGN)                              \
  friend marray operator BINOP(const marray &Lhs, const marray &Rhs) {         \
    marray Ret;                                                                \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs[I] BINOP Rhs[I];                                            \
    return Ret;                                                                \
  }                                                                            \
  friend marray operator BINOP(const marray &Lhs, const value_type &Rhs) {     \
    marray Ret;                                                                \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs[I] BINOP Rhs;                                               \
    return Ret;                                                                \
  }                                                                            \
  friend marray operator BINOP(const value_type &Lhs, const marray &Rhs) {     \
    marray Ret;                                                                \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs BINOP Rhs[I];                                               \
    return Ret;                                                                \
  }                                                                            \
  friend marray &operator OPASSIGN(marray &Lhs, const marray &Rhs) {           \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Lhs[I] OPASSIGN Rhs[I];                                                  \
    return Lhs;                                                                \
  }                                                                            \
  friend marray &operator OPASSIGN(marray &Lhs, const value_type &Rhs) {       \
    /* Rhs may refer to an element of Lhs, so copy it before modifying Lhs. */ \
    const value_type RhsCopy = Rhs;                                            \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Lhs[I] OPASSIGN RhsCopy;                                                 \
    return Lhs;                                                                \
  }

  __SYCL_CPLX_MARRAY_BINOP(+, +=)
  __SYCL_CPLX_MARRAY_BINOP(-, -=)
  __SYCL_CPLX_MARRAY_BINOP(*, *=)
  __SYCL_CPLX_MARRAY_BINOP(/, /=)
#undef __SYCL_CPLX_MARRAY_BINOP

#ifdef __SYCL_CPLX_MARRAY_RELOP
#error "Undefine __SYCL_CPLX_MARRAY_RELOP macro"
#endif
#define __SYCL_CPLX_MARRAY_RELOP(RELOP)                                        \
  friend marray<bool, NumElements> operator RELOP(const marray &Lhs,           \
                                                  const marray &Rhs) {         \
    marray<bool, NumElements> Ret;                                             \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs[I] RELOP Rhs[I];                                            \
    return Ret;                                                                \
  }                                                                            \
  friend marray<bool, NumElements> operator RELOP(const marray &Lhs,           \
                                                  const value_type &Rhs) {     \
    marray<bool, NumElements> Ret;                                             \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs[I] RELOP Rhs;                                               \
    return Ret;                                                                \
  }                                                                            \
  friend marray<bool, NumElements> operator RELOP(const value_type &Lhs,       \
                                                  const marray &Rhs) {         \
    marray<bool, NumElements> Ret;                                             \
    for (std::size_t I = 0; I < NumElements; ++I)                              \
      Ret[I] = Lhs RELOP Rhs[I];                                               \
    return Ret;                                                                \
  }

  __SYCL_CPLX_MARRAY_RELOP(==)
  __SYCL_CPLX_MARRAY_RELOP(!=)
#undef __SYCL_CPLX_MARRAY_RELOP

  friend marray operator+(const marray &Lhs) { return Lhs; }

  friend marray operator-(const marray &Lhs) {
    marray Ret;
    for (std::size_t I = 0; I < NumElements; ++I)
      Ret[I] = -Lhs[I];
    return Ret;
  }

  // The operators below are not supported by complex and are deleted.

#ifdef __SYCL_CPLX_MARRAY_DELETED_BINOP
#error "Undefine __SYCL_CPLX_MARRAY_DELETED_BINOP macro"
#endif
#define __SYCL_CPLX_MARRAY_DELETED_BINOP(RET, BINOP)                           \
  friend RET operator BINOP(const marray &Lhs, const marray &Rhs) = delete;    \
  friend RET operator BINOP(const marray &Lhs, const value_type &Rhs) =        \
      delete;                                                                  \
  friend RET operator BINOP(const value_type &Lhs, const marray &Rhs) = delete;

#ifdef __SYCL_CPLX_MARRAY_DELETED_OPASSIGN
#error "Undefine __SYCL_CPLX_MARRAY_DELETED_OPASSIGN macro"
#endif
#define __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(OPASSIGN)                          \
  friend marray &operator OPASSIGN(marray &Lhs, const marray &Rhs) = delete;   \
  friend marray &operator OPASSIGN(marray &Lhs, const value_type &Rhs) =       \
      delete;                                                                  \
  friend marray &operator OPASSIGN(value_type &Lhs, const marray &Rhs) = delete;

  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, %)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, &)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, |)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, ^)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, <<)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(marray, >>)

  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(%=)
  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(&=)
  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(|=)
  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(^=)
  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(<<=)
  __SYCL_CPLX_MARRAY_DELETED_OPASSIGN(>>=)

#define __SYCL_CPLX_MARRAY_BOOL marray<bool, NumElements>
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, <)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, >)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, <=)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, >=)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, &&)
  __SYCL_CPLX_MARRAY_DELETED_BINOP(__SYCL_CPLX_MARRAY_BOOL, ||)
#undef __SYCL_CPLX_MARRAY_BOOL
#undef __SYCL_CPLX_MARRAY_DELETED_BINOP
#undef __SYCL_CPLX_MARRAY_DELETED_OPASSIGN

  friend marray &operator++(marray &Lhs) = delete;
  friend marray operator++(marray &Lhs, int) = delete;
  friend marray &operator--(marray &Lhs) = delete;
  friend marray operator--(marray &Lhs, int) = delete;

  friend marray operator~(const marray &Lhs) = delete;
  friend marray<bool, NumElements> operator!(const marray &Lhs) = delete;
};

} // namespace _V1
} // namespace sycl
