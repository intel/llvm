//===- marray_math.hpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "common.hpp"
#include "complex_math.hpp"
#include "marray.hpp"

#include <sycl/detail/type_traits/vec_marray_traits.hpp>
#include <sycl/marray.hpp>

#include <cstddef>
#include <type_traits>

namespace sycl {
inline namespace _V1 {

namespace ext {
namespace oneapi {
namespace experimental {

namespace cplx::detail {

// Returns the element of an marray argument, or the argument itself if it is a
// scalar, so that scalars are broadcast.
template <class _Arg>
_SYCL_EXT_CPLX_INLINE_VISIBILITY constexpr decltype(auto)
__marray_elem(const _Arg &__arg, std::size_t __i) {
  if constexpr (sycl::detail::is_marray_v<_Arg>)
    return __arg[__i];
  else
    return (__arg);
}

// Applies the scalar function __f element-wise. All the element-wise complex
// functions are implemented with it, similarly to how the SYCL builtins are
// implemented with sycl::detail::builtin_marray_impl.
template <std::size_t _NumElements, class _Func, class... _Args>
_SYCL_EXT_CPLX_INLINE_VISIBILITY auto __marray_impl(_Func __f,
                                                    const _Args &...__args) {
  using _RetElem = std::remove_cv_t<
      std::remove_reference_t<decltype(__f(__marray_elem(__args, 0)...))>>;
  sycl::marray<_RetElem, _NumElements> __ret;
  for (std::size_t __i = 0; __i < _NumElements; ++__i)
    __ret[__i] = __f(__marray_elem(__args, __i)...);
  return __ret;
}

// Makes a scalar parameter a non-deduced context, so that the genfloat type is
// deduced from the marray arguments only.
template <class _Tp> using __scalar_t = std::common_type_t<_Tp>;

} // namespace cplx::detail

#if defined(__SYCL_CPLX_MARRAY_FUNC_1) ||                                      \
    defined(__SYCL_CPLX_MARRAY_FUNC_2) || defined(__SYCL_CPLX_MA) ||           \
    defined(__SYCL_CPLX_SC)
#error "Undefine the __SYCL_CPLX_MARRAY_* helper macros"
#endif

// An marray parameter with element type ELEM and a scalar parameter of type
// ELEM.
#define __SYCL_CPLX_MA(ELEM) const sycl::marray<ELEM, _NumElements> &
#define __SYCL_CPLX_SC(ELEM) const cplx::detail::__scalar_t<ELEM> &

// NAME(marray<ARG>) -> marray<RET>
#define __SYCL_CPLX_MARRAY_FUNC_1(NAME, RET, ARG)                              \
  template <class _Tp, std::size_t _NumElements>                               \
  _SYCL_EXT_CPLX_INLINE_VISIBILITY std::enable_if_t<                           \
      is_genfloat<_Tp>::value, sycl::marray<RET, _NumElements>>                \
  NAME(__SYCL_CPLX_MA(ARG) __x) {                                              \
    return cplx::detail::__marray_impl<_NumElements>(                          \
        [](const ARG &__a) { return NAME(__a); }, __x);                        \
  }

// NAME(PARAM1(ARG1), PARAM2(ARG2)) -> marray<complex<_Tp>>, where PARAM1 and
// PARAM2 select between marray and scalar parameters. DEFAULT is the optional
// default argument of the second parameter.
#define __SYCL_CPLX_MARRAY_FUNC_2(NAME, PARAM1, ARG1, PARAM2, ARG2, DEFAULT)   \
  template <class _Tp, std::size_t _NumElements>                               \
  _SYCL_EXT_CPLX_INLINE_VISIBILITY std::enable_if_t<                           \
      is_genfloat<_Tp>::value, sycl::marray<complex<_Tp>, _NumElements>>       \
  NAME(PARAM1(ARG1) __x, PARAM2(ARG2) __y DEFAULT) {                           \
    return cplx::detail::__marray_impl<_NumElements>(                          \
        [](const ARG1 &__a, const ARG2 &__b) { return NAME(__a, __b); }, __x,  \
        __y);                                                                  \
  }

// VALUES:
__SYCL_CPLX_MARRAY_FUNC_1(real, _Tp, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(imag, _Tp, complex<_Tp>)

__SYCL_CPLX_MARRAY_FUNC_1(abs, _Tp, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(arg, _Tp, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(arg, _Tp, _Tp)
__SYCL_CPLX_MARRAY_FUNC_1(norm, _Tp, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(norm, _Tp, _Tp)
__SYCL_CPLX_MARRAY_FUNC_1(conj, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(conj, complex<_Tp>, _Tp)
__SYCL_CPLX_MARRAY_FUNC_1(proj, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(proj, complex<_Tp>, _Tp)

__SYCL_CPLX_MARRAY_FUNC_2(polar, __SYCL_CPLX_MA, _Tp, __SYCL_CPLX_SC, _Tp,
                          = _Tp())
__SYCL_CPLX_MARRAY_FUNC_2(polar, __SYCL_CPLX_MA, _Tp, __SYCL_CPLX_MA, _Tp, )
__SYCL_CPLX_MARRAY_FUNC_2(polar, __SYCL_CPLX_SC, _Tp, __SYCL_CPLX_MA, _Tp, )

// TRANSCENDENTALS:
__SYCL_CPLX_MARRAY_FUNC_1(log, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(log10, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(sqrt, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(exp, complex<_Tp>, complex<_Tp>)

// pow(complex, real)
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, complex<_Tp>, __SYCL_CPLX_MA,
                          _Tp, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, complex<_Tp>, __SYCL_CPLX_SC,
                          _Tp, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_SC, complex<_Tp>, __SYCL_CPLX_MA,
                          _Tp, )
// pow(complex, complex)
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, complex<_Tp>, __SYCL_CPLX_MA,
                          complex<_Tp>, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, complex<_Tp>, __SYCL_CPLX_SC,
                          complex<_Tp>, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_SC, complex<_Tp>, __SYCL_CPLX_MA,
                          complex<_Tp>, )
// pow(real, complex)
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, _Tp, __SYCL_CPLX_MA,
                          complex<_Tp>, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_MA, _Tp, __SYCL_CPLX_SC,
                          complex<_Tp>, )
__SYCL_CPLX_MARRAY_FUNC_2(pow, __SYCL_CPLX_SC, _Tp, __SYCL_CPLX_MA,
                          complex<_Tp>, )

__SYCL_CPLX_MARRAY_FUNC_1(asinh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(acosh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(atanh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(sinh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(cosh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(tanh, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(asin, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(acos, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(atan, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(sin, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(cos, complex<_Tp>, complex<_Tp>)
__SYCL_CPLX_MARRAY_FUNC_1(tan, complex<_Tp>, complex<_Tp>)

#undef __SYCL_CPLX_MARRAY_FUNC_1
#undef __SYCL_CPLX_MARRAY_FUNC_2
#undef __SYCL_CPLX_MA
#undef __SYCL_CPLX_SC

} // namespace experimental
} // namespace oneapi
} // namespace ext

} // namespace _V1
} // namespace sycl
