//===- common.hpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <type_traits>

#include <sycl/detail/half_type_impl.hpp>

namespace sycl {
inline namespace _V1 {

namespace ext {
namespace oneapi {
namespace experimental {

////////////////////////////////////////////////////////////////////////////////
/// FORWARD DECLARATIONS
////////////////////////////////////////////////////////////////////////////////

template <class _Tp> struct is_genfloat;

template <class _Tp, class _Enable = void> class complex;

template <class _Tp>
class complex<_Tp, typename std::enable_if_t<is_genfloat<_Tp>::value>>;

////////////////////////////////////////////////////////////////////////////////
/// TRAITS
////////////////////////////////////////////////////////////////////////////////

template <class _Tp>
struct is_genfloat : std::bool_constant<std::is_same_v<_Tp, double> ||
                                        std::is_same_v<_Tp, float> ||
                                        std::is_same_v<_Tp, sycl::half>> {};

template <class _Tp>
struct is_gencomplex
    : std::bool_constant<std::is_same_v<_Tp, complex<double>> ||
                         std::is_same_v<_Tp, complex<float>> ||
                         std::is_same_v<_Tp, complex<sycl::half>>> {};

namespace cplx::detail {
// True for std::complex<T> where T is a genfloat. The primary template is
// always false; sycl/stl_wrappers/complex provides the partial specialization
// for std::complex, so that this header does not have to include <complex>.
template <class _Tp> struct __is_std_gencomplex : std::false_type {};
} // namespace cplx::detail

////////////////////////////////////////////////////////////////////////////////
/// DEFINES
////////////////////////////////////////////////////////////////////////////////

#if defined(_MSC_VER) && !defined(__clang__)
// cl.exe does not understand GCC-style __attribute__((...)); it is only a
// visibility/always-inline hint, so fall back to __forceinline for parity.
#define _SYCL_EXT_CPLX_INLINE_VISIBILITY __forceinline
#else
#define _SYCL_EXT_CPLX_INLINE_VISIBILITY                                       \
  inline __attribute__((__visibility__("hidden"), __always_inline__))
#endif

} // namespace experimental
} // namespace oneapi
} // namespace ext

} // namespace _V1
} // namespace sycl
