//==--------- bfloat16.hpp ------- SYCL bfloat16 conversion ----------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <sycl/aliases.hpp>
#include <sycl/bit_cast.hpp>
#include <sycl/detail/defines_elementary.hpp>
#include <sycl/detail/export.hpp>
#include <sycl/detail/fwd/bfloat16.hpp>
#include <sycl/half_type.hpp>

#include <cstdint>
#include <iosfwd> // for ostream, istream

#if defined(__SYCL_BITCAST_IS_CONSTEXPR)
#define __SYCL_CONSTEXPR_BFLOAT16 constexpr
#else
#define __SYCL_CONSTEXPR_BFLOAT16
#endif

// sycl::half is only constexpr under these conditions (see half_type_impl.hpp).
#if defined(__SYCL_DEVICE_ONLY__) || __cpp_lib_bit_cast ||                     \
    (defined(__has_builtin) && __has_builtin(__builtin_bit_cast))
#define __SYCL_CONSTEXPR_BFLOAT16_HALF __SYCL_CONSTEXPR_BFLOAT16
#else
#define __SYCL_CONSTEXPR_BFLOAT16_HALF
#endif

namespace sycl {
inline namespace _V1 {
namespace ext::oneapi {

namespace detail {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) &&                     \
    (__SYCL_CUDA_ARCH__ >= 800)
// asm can't be used in constant evaluation context
// so we need an out of line function
inline uint16_t negate_nvptx(const uint16_t &a) {
  uint16_t res;
  asm("neg.bf16 %0, %1;" : "=h"(res) : "h"(a));
  return res;
}
#endif
} // namespace detail

class bfloat16 {
public:
  bfloat16() = default;
  ~bfloat16() = default;
  constexpr bfloat16(const bfloat16 &) = default;
  constexpr bfloat16(bfloat16 &&) = default;
  constexpr bfloat16 &operator=(const bfloat16 &rhs) = default;

  // Implicit conversion from float to bfloat16
  __SYCL_CONSTEXPR_BFLOAT16 bfloat16(const float &a) : value(from_float(a)) {}

  __SYCL_CONSTEXPR_BFLOAT16 bfloat16 &operator=(const float &rhs) {
    value = from_float(rhs);
    return *this;
  }

  // Implicit conversion from sycl::half to bfloat16
  __SYCL_CONSTEXPR_BFLOAT16_HALF bfloat16(const sycl::half &a)
      : value(from_float(a)) {}

  __SYCL_CONSTEXPR_BFLOAT16_HALF bfloat16 &operator=(const sycl::half &rhs) {
    value = from_float(rhs);
    return *this;
  }

  // Implicit conversion from bfloat16 to float
  __SYCL_CONSTEXPR_BFLOAT16 operator float() const { return to_float(value); }

  // Implicit conversion from bfloat16 to sycl::half
  __SYCL_CONSTEXPR_BFLOAT16_HALF operator sycl::half() const {
    return to_float(value);
  }

  // Logical operators (!,||,&&) are covered if we can cast to bool
  __SYCL_CONSTEXPR_BFLOAT16 explicit operator bool() const {
    return to_float(value) != 0.0f;
  }

  // Unary minus operator overloading
  friend __SYCL_CONSTEXPR_BFLOAT16 bfloat16 operator-(const bfloat16 &lhs) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) &&                     \
    (__SYCL_CUDA_ARCH__ >= 800)
    if (!__builtin_is_constant_evaluated()) {
      // asm can't be used in constant evaluation context
      // even if this branch is not taken during constant evaluation
      // so we need an out of line function for negation
      const uint16_t res = detail::negate_nvptx(lhs.value);
      return bit_cast<bfloat16>(res);
    }
#endif
    return bfloat16{-to_float(lhs.value)};
  }

// Increment and decrement operators overloading
#define OP(op)                                                                 \
  friend __SYCL_CONSTEXPR_BFLOAT16 bfloat16 &operator op(bfloat16 &lhs) {      \
    float f = to_float(lhs.value);                                             \
    lhs.value = from_float(op f);                                              \
    return lhs;                                                                \
  }                                                                            \
  friend __SYCL_CONSTEXPR_BFLOAT16 bfloat16 operator op(bfloat16 &lhs, int) {  \
    bfloat16 old = lhs;                                                        \
    operator op(lhs);                                                          \
    return old;                                                                \
  }
  OP(++)
  OP(--)
#undef OP

  // Assignment operators overloading
#define OP(op)                                                                 \
  friend __SYCL_CONSTEXPR_BFLOAT16 bfloat16 &operator op(                      \
      bfloat16 &lhs, const bfloat16 &rhs) {                                    \
    float f = static_cast<float>(lhs);                                         \
    f op static_cast<float>(rhs);                                              \
    return lhs = f;                                                            \
  }
  OP(+=)
  OP(-=)
  OP(*=)
  OP(/=)
#undef OP

// Binary operators overloading
#define OP(type, op)                                                           \
  friend __SYCL_CONSTEXPR_BFLOAT16 type operator op(const bfloat16 &lhs,       \
                                                    const bfloat16 &rhs) {     \
    return type{static_cast<float>(lhs) op static_cast<float>(rhs)};           \
  }                                                                            \
  template <typename T>                                                        \
  friend __SYCL_CONSTEXPR_BFLOAT16                                             \
      std::enable_if_t<std::is_convertible_v<T, float>, type>                  \
      operator op(const bfloat16 &lhs, const T &rhs) {                         \
    return type{static_cast<float>(lhs) op static_cast<float>(rhs)};           \
  }                                                                            \
  template <typename T>                                                        \
  friend __SYCL_CONSTEXPR_BFLOAT16                                             \
      std::enable_if_t<std::is_convertible_v<T, float>, type>                  \
      operator op(const T &lhs, const bfloat16 &rhs) {                         \
    return type{static_cast<float>(lhs) op static_cast<float>(rhs)};           \
  }
  OP(bfloat16, +)
  OP(bfloat16, -)
  OP(bfloat16, *)
  OP(bfloat16, /)
  OP(bool, ==)
  OP(bool, !=)
  OP(bool, <)
  OP(bool, >)
  OP(bool, <=)
  OP(bool, >=)
#undef OP

  // Bitwise(|,&,~,^), modulo(%) and shift(<<,>>) operations are not supported
  // for floating-point types.

  // Stream operators are defined out-of-line in the SYCL runtime. The header
  // only carries forward declarations so that <ostream>/<istream> are not
  // pulled into device compilation. Consumers that print bfloat16 values
  // must include <iostream> (or <ostream>/<istream>) themselves.
  __SYCL_EXPORT friend std::ostream &operator<<(std::ostream &O,
                                                bfloat16 const &rhs);
  __SYCL_EXPORT friend std::istream &operator>>(std::istream &I, bfloat16 &rhs);

private:
  uint16_t value;

  // Private tag used to avoid constructor ambiguity.
  struct private_tag {
    explicit private_tag() = default;
  };

  constexpr bfloat16(uint16_t Value, private_tag) : value{Value} {}

  // Explicit conversion functions
  __SYCL_CONSTEXPR_BFLOAT16 static float to_float(const uint16_t &a);
  __SYCL_CONSTEXPR_BFLOAT16 static uint16_t from_float(const float &a);

  // Friend traits.
  friend std::numeric_limits<bfloat16>;

  // Friend classes for vector operations
  friend class sycl::vec<bfloat16, 1>;
  friend class sycl::vec<bfloat16, 2>;
  friend class sycl::vec<bfloat16, 3>;
  friend class sycl::vec<bfloat16, 4>;
  friend class sycl::vec<bfloat16, 8>;
  friend class sycl::vec<bfloat16, 16>;
};

// Conversion functions for bfloat16

// Helper functions for conversions between bfloat16 and float scalar types.
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
extern "C" __DPCPP_SYCL_EXTERNAL float
__devicelib_ConvertBF16ToFINTEL(const uint16_t &) noexcept;
#endif
__SYCL_CONSTEXPR_BFLOAT16 inline float bfloat16::to_float(const uint16_t &a) {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
  if (!__builtin_is_constant_evaluated())
    return __devicelib_ConvertBF16ToFINTEL(a);
#endif
  return bit_cast<float>(static_cast<uint32_t>(a) << 16u);
}

namespace detail {
__SYCL_CONSTEXPR_BFLOAT16 inline uint16_t
from_float_to_uint16_t(const float &a) {
  // We don't call sycl::isnan because we don't want a data type to depend on
  // builtins.
  if (a != a)
    return 0xffc1;

  uint32_t intStorage = bit_cast<uint32_t>(a);
  // Do RNE and truncate
  uint32_t roundingBias = ((intStorage >> 16) & 0x1) + 0x00007FFF;
  return static_cast<uint16_t>((intStorage + roundingBias) >> 16);
}
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) &&                     \
    (__SYCL_CUDA_ARCH__ >= 800)
inline uint16_t from_float_nvptx(const float &a) {
  uint16_t res;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(a));
  return res;
}
#endif
} // namespace detail

#if defined(__SYCL_DEVICE_ONLY__)
extern "C" __DPCPP_SYCL_EXTERNAL uint16_t
__devicelib_ConvertFToBF16INTEL(const float &) noexcept;
#endif
__SYCL_CONSTEXPR_BFLOAT16 inline uint16_t bfloat16::from_float(const float &a) {
#if defined(__SYCL_DEVICE_ONLY__)
  if (__builtin_is_constant_evaluated())
    return detail::from_float_to_uint16_t(a);
#if defined(__NVPTX__)
#if (__SYCL_CUDA_ARCH__ >= 800)
  return detail::from_float_nvptx(a);
#else
  return detail::from_float_to_uint16_t(a);
#endif
#elif defined(__AMDGCN__)
  return detail::from_float_to_uint16_t(a);
#else
  return __devicelib_ConvertFToBF16INTEL(a);
#endif
#endif
  return detail::from_float_to_uint16_t(a);
}

namespace detail {
// Helper functions for vector conversions from bfloat16 to float
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec1(const uint16_t *, float *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec2(const uint16_t *, float *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec3(const uint16_t *, float *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec4(const uint16_t *, float *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec8(const uint16_t *, float *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertBF16ToFINTELVec16(const uint16_t *, float *) noexcept;
#endif

/// \brief Converts a vector of bfloat16 to a vector of floats.
/// \tparam N The size of the vector. Supported sizes are 1, 2, 3, 4, 8, and 16.
/// \param src The source vector of bfloat16.
/// \param dst The destination vector of floats.
template <int N>
inline void BF16VecToFloatVec(const bfloat16 src[N], float dst[N]) {
  static_assert(N == 1 || N == 2 || N == 3 || N == 4 || N == 8 || N == 16,
                "Unsupported vector size for bfloat16 conversion");
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
  const uint16_t *src_i16 = sycl::bit_cast<const uint16_t *>(src);
  if constexpr (N == 1)
    __devicelib_ConvertBF16ToFINTELVec1(src_i16, dst);
  else if constexpr (N == 2)
    __devicelib_ConvertBF16ToFINTELVec2(src_i16, dst);
  else if constexpr (N == 3)
    __devicelib_ConvertBF16ToFINTELVec3(src_i16, dst);
  else if constexpr (N == 4)
    __devicelib_ConvertBF16ToFINTELVec4(src_i16, dst);
  else if constexpr (N == 8)
    __devicelib_ConvertBF16ToFINTELVec8(src_i16, dst);
  else if constexpr (N == 16)
    __devicelib_ConvertBF16ToFINTELVec16(src_i16, dst);
#else
  for (int i = 0; i < N; ++i) {
    dst[i] = (float)src[i];
  }
#endif
}

// Helper functions for vector conversions from float to bfloat16
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec1(const float *, uint16_t *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec2(const float *, uint16_t *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec3(const float *, uint16_t *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec4(const float *, uint16_t *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec8(const float *, uint16_t *) noexcept;
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_ConvertFToBF16INTELVec16(const float *, uint16_t *) noexcept;
#endif

/// \brief Converts a vector of floats to a vector of bfloat16.
/// \tparam N The size of the vector.
/// \param src The source vector of floats.
/// \param dst The destination vector of bfloat16.
template <int N> inline void FloatVecToBF16Vec(float src[N], bfloat16 dst[N]) {
  static_assert(N == 1 || N == 2 || N == 3 || N == 4 || N == 8 || N == 16,
                "Unsupported vector size");
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
  uint16_t *dst_i16 = sycl::bit_cast<uint16_t *>(dst);
  if constexpr (N == 1)
    __devicelib_ConvertFToBF16INTELVec1(src, dst_i16);
  else if constexpr (N == 2)
    __devicelib_ConvertFToBF16INTELVec2(src, dst_i16);
  else if constexpr (N == 3)
    __devicelib_ConvertFToBF16INTELVec3(src, dst_i16);
  else if constexpr (N == 4)
    __devicelib_ConvertFToBF16INTELVec4(src, dst_i16);
  else if constexpr (N == 8)
    __devicelib_ConvertFToBF16INTELVec8(src, dst_i16);
  else if constexpr (N == 16)
    __devicelib_ConvertFToBF16INTELVec16(src, dst_i16);
#else
  for (int i = 0; i < N; ++i) {
    // No need to cast as bfloat16 has an assignment operator overload that
    // takes a float.
    dst[i] = src[i];
  }
#endif
}

// Conversion functions from different data types to Bfloat16 with different
// rounding modes.
namespace ConvertToBfloat16 {
// The automatic rounding mode is RTE.
enum SYCLRoundingMode { automatic = 0, rte = 1, rtz = 2, rtp = 3, rtn = 4 };

// Helper function to get BF16 from float with different rounding modes.
// Reference:
// https://github.com/intel/llvm/blob/sycl/libdevice/imf_bf16.hpp#L30
inline bfloat16
getBFloat16FromFloatWithRoundingMode(const float &f,
                                     SYCLRoundingMode roundingMode) {

  if (roundingMode == SYCLRoundingMode::automatic ||
      roundingMode == SYCLRoundingMode::rte) {
    // Use the default rounding mode.
    return bfloat16{f};
  }
  uint32_t u32_val = sycl::bit_cast<uint32_t>(f);
  uint16_t bf16_sign = static_cast<uint16_t>((u32_val >> 31) & 0x1);
  uint16_t bf16_exp = static_cast<uint16_t>((u32_val >> 23) & 0x7FF);
  uint32_t f_mant = u32_val & 0x7F'FFFF;
  uint16_t bf16_mant = static_cast<uint16_t>(f_mant >> 16);
  // +/-infinity and NAN
  if (bf16_exp == 0xFF) {
    if (!f_mant)
      return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0xFF80 : 0x7F80);
    return bit_cast<bfloat16, uint16_t>((bf16_sign << 15) | (bf16_exp << 7) |
                                        bf16_mant);
  }

  // +/-0
  if (!bf16_exp && !f_mant) {
    return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0x8000 : 0x0);
  }

  uint16_t mant_discard = static_cast<uint16_t>(f_mant & 0xFFFF);
  switch (roundingMode) {
  case SYCLRoundingMode::rtn:
    if (bf16_sign && mant_discard)
      bf16_mant++;
    break;
  case SYCLRoundingMode::rtz:
    break;
  case SYCLRoundingMode::rtp:
    if (!bf16_sign && mant_discard)
      bf16_mant++;
    break;

  // Should not reach here. Adding these just to suppress the warning.
  case SYCLRoundingMode::automatic:
  case SYCLRoundingMode::rte:
    break;
  }

  // if overflow happens, bf16_exp will be 0xFF and bf16_mant will be 0,
  // infinity will be returned.
  if (bf16_mant == 0x80) {
    bf16_mant = 0;
    bf16_exp++;
  }

  return bit_cast<bfloat16, uint16_t>((bf16_sign << 15) | (bf16_exp << 7) |
                                      bf16_mant);
}

// Helper function to get BF16 from double with RTE rounding modes.
// Reference:
// https://github.com/intel/llvm/blob/sycl/libdevice/imf_bf16.hpp#L79
inline bfloat16 getBFloat16FromDoubleWithRTE(const double &d) {

  uint64_t u64_val = sycl::bit_cast<uint64_t>(d);
  int16_t bf16_sign = (u64_val >> 63) & 0x1;
  uint16_t fp64_exp = static_cast<uint16_t>((u64_val >> 52) & 0x7FF);
  uint64_t fp64_mant = (u64_val & 0xF'FFFF'FFFF'FFFF);
  uint16_t bf16_mant;
  // handling +/-infinity and NAN for double input
  if (fp64_exp == 0x7FF) {
    if (!fp64_mant)
      return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0xFF80 : 0x7F80);

    // returns a quiet NaN
    return bit_cast<bfloat16, uint16_t>(0x7FC0);
  }

  // Subnormal double precision is converted to 0
  if (fp64_exp == 0)
    return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0x8000 : 0x0);

  fp64_exp -= 1023;

  // handling overflow, convert to +/-infinity
  if (static_cast<int16_t>(fp64_exp) > 127)
    return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0xFF80 : 0x7F80);

  // handling underflow
  if (static_cast<int16_t>(fp64_exp) < -133)
    return bit_cast<bfloat16, uint16_t>(bf16_sign ? 0x8000 : 0x0);

  //-133 <= fp64_exp <= 127, 1.signicand * 2^fp64_exp
  // For these numbers, they are NOT subnormal double-precision numbers but
  // will turn into subnormal when converting to bfloat16
  uint64_t discard_bits;
  if (static_cast<int16_t>(fp64_exp) < -126) {
    fp64_mant |= 0x10'0000'0000'0000;
    fp64_mant >>= -126 - static_cast<int16_t>(fp64_exp) - 1;
    discard_bits = fp64_mant & 0x3FFF'FFFF'FFFF;
    bf16_mant = static_cast<uint16_t>(fp64_mant >> 46);
    if (discard_bits > 0x2000'0000'0000 ||
        ((discard_bits == 0x2000'0000'0000) && ((bf16_mant & 0x1) == 0x1)))
      bf16_mant += 1;
    fp64_exp = 0;
    if (bf16_mant == 0x80) {
      bf16_mant = 0;
      fp64_exp = 1;
    }
    return bit_cast<bfloat16, uint16_t>((bf16_sign << 15) | (fp64_exp << 7) |
                                        bf16_mant);
  }

  // For normal value, discard 45 bits from mantissa
  discard_bits = fp64_mant & 0x1FFF'FFFF'FFFF;
  bf16_mant = static_cast<uint16_t>(fp64_mant >> 45);
  if (discard_bits > 0x1000'0000'0000 ||
      ((discard_bits == 0x1000'0000'0000) && ((bf16_mant & 0x1) == 0x1)))
    bf16_mant += 1;

  if (bf16_mant == 0x80) {
    if (fp64_exp == 127)
      return bf16_sign ? 0xFF80 : 0x7F80;
    bf16_mant = 0;
    fp64_exp++;
  }
  fp64_exp += 127;

  return bit_cast<bfloat16, uint16_t>((bf16_sign << 15) | (fp64_exp << 7) |
                                      bf16_mant);
}

// Function to get the most significant bit position of a number.
template <typename Ty> inline size_t get_msb_pos(const Ty &x) {
  assert(x != 0);
  size_t idx = 0;
  Ty mask = ((Ty)1 << (sizeof(Ty) * 8 - 1));
  for (idx = 0; idx < (sizeof(Ty) * 8); ++idx) {
    if ((x & mask) == mask)
      break;
    mask >>= 1;
  }

  return (sizeof(Ty) * 8 - 1 - idx);
}

// Helper function to get BF16 from unsigned integral data types
// with different rounding modes.
// Reference:
// https://github.com/intel/llvm/blob/sycl/libdevice/imf_bf16.hpp#L302
template <typename T>
inline bfloat16
getBFloat16FromUIntegralWithRoundingMode(const T &u,
                                         SYCLRoundingMode roundingMode) {

  size_t msb_pos = get_msb_pos(u);
  // return half representation for 1
  if (msb_pos == 0)
    return bit_cast<bfloat16, uint16_t>(0x3F80);

  T mant = u & ((static_cast<T>(1) << msb_pos) - 1);
  // Unsigned integral value can be represented by 1.mant * (2^msb_pos),
  // msb_pos is also the bit number of mantissa, 0 < msb_pos < sizeof(Ty) * 8,
  // exponent of bfloat16 precision value range is [-126, 127].

  uint16_t b_exp = msb_pos;
  uint16_t b_mant;

  if (msb_pos <= 7) {
    // No need to round off if we can losslessly fit the input value in
    // mantissa of bfloat16.
    mant <<= (7 - msb_pos);
    b_mant = static_cast<uint16_t>(mant);
  } else {
    b_mant = static_cast<uint16_t>(mant >> (msb_pos - 7));
    T mant_discard = mant & ((static_cast<T>(1) << (msb_pos - 7)) - 1);
    T mid = static_cast<T>(1) << (msb_pos - 8);
    switch (roundingMode) {
    case SYCLRoundingMode::automatic:
    case SYCLRoundingMode::rte:
      if ((mant_discard > mid) ||
          ((mant_discard == mid) && ((b_mant & 0x1) == 0x1)))
        b_mant++;
      break;
    case SYCLRoundingMode::rtp:
      if (mant_discard)
        b_mant++;
      break;
    case SYCLRoundingMode::rtn:
    case SYCLRoundingMode::rtz:
      break;
    }
  }
  if (b_mant == 0x80) {
    b_exp++;
    b_mant = 0;
  }

  b_exp += 127;
  return bit_cast<bfloat16, uint16_t>((b_exp << 7) | b_mant);
}

// Helper function to get BF16 from signed integral data types.
// Reference:
// https://github.com/intel/llvm/blob/sycl/libdevice/imf_bf16.hpp#L353
template <typename T>
inline bfloat16
getBFloat16FromSIntegralWithRoundingMode(const T &i,
                                         SYCLRoundingMode roundingMode) {
  // Get unsigned type corresponding to T.
  typedef typename std::make_unsigned_t<T> UTy;

  uint16_t b_sign = (i >= 0) ? 0 : 0x8000;
  UTy ui = (i > 0) ? static_cast<UTy>(i) : static_cast<UTy>(-i);
  size_t msb_pos = get_msb_pos<UTy>(ui);
  if (msb_pos == 0)
    return bit_cast<bfloat16, uint16_t>(b_sign ? 0xBF80 : 0x3F80);
  UTy mant = ui & ((static_cast<UTy>(1) << msb_pos) - 1);

  uint16_t b_exp = msb_pos;
  uint16_t b_mant;
  if (msb_pos <= 7) {
    mant <<= (7 - msb_pos);
    b_mant = static_cast<uint16_t>(mant);
  } else {
    b_mant = static_cast<uint16_t>(mant >> (msb_pos - 7));
    T mant_discard = mant & ((static_cast<T>(1) << (msb_pos - 7)) - 1);
    T mid = static_cast<T>(1) << (msb_pos - 8);
    switch (roundingMode) {
    case SYCLRoundingMode::automatic:
    case SYCLRoundingMode::rte:
      if ((mant_discard > mid) ||
          ((mant_discard == mid) && ((b_mant & 0x1) == 0x1)))
        b_mant++;
      break;
    case SYCLRoundingMode::rtp:
      if (mant_discard && !b_sign)
        b_mant++;
      break;
    case SYCLRoundingMode::rtn:
      if (mant_discard && b_sign)
        b_mant++;
    case SYCLRoundingMode::rtz:
      break;
    }
  }

  if (b_mant == 0x80) {
    b_exp++;
    b_mant = 0;
  }
  b_exp += 127;
  return bit_cast<bfloat16, uint16_t>(b_sign | (b_exp << 7) | b_mant);
}

/// \brief Converts a given value to bfloat16 with a specified rounding mode.
/// \tparam rm The rounding mode to be used for conversion.
/// \param a The input value to be converted.
/// \return The converted bfloat16 value.
template <typename Ty, int rm>
inline bfloat16 getBfloat16WithRoundingMode(const Ty &a) {
  if (a == 0)
    return bfloat16{0.0f};

  constexpr SYCLRoundingMode roundingMode = static_cast<SYCLRoundingMode>(rm);

  // Float.
  if constexpr (std::is_same_v<Ty, float>) {
    return getBFloat16FromFloatWithRoundingMode(a, roundingMode);
  }
  // Double.
  else if constexpr (std::is_same_v<Ty, double>) {
    static_assert(
        roundingMode == SYCLRoundingMode::automatic ||
            roundingMode == SYCLRoundingMode::rte,
        "Only automatic/RTE rounding mode is supported for double type.");
    return getBFloat16FromDoubleWithRTE(a);
  }
  // Half
  else if constexpr (std::is_same_v<Ty, sycl::half>) {
    // Convert half to float and then convert to bfloat16.
    // Conversion of half to float is lossless as the latter
    // have a wider dynamic range.
    return getBFloat16FromFloatWithRoundingMode(static_cast<float>(a),
                                                roundingMode);
  }
  // Unsigned integral types.
  else if constexpr (std::is_integral_v<Ty> && std::is_unsigned_v<Ty>) {
    return getBFloat16FromUIntegralWithRoundingMode<Ty>(a, roundingMode);
  }
  // Signed integral types.
  else if constexpr (std::is_integral_v<Ty> && std::is_signed_v<Ty>) {
    return getBFloat16FromSIntegralWithRoundingMode<Ty>(a, roundingMode);
  } else {
    static_assert(std::is_integral_v<Ty> || std::is_floating_point_v<Ty>,
                  "Only integral and floating-point types are supported for "
                  "conversion to bfloat16.");
  }
}
} // namespace ConvertToBfloat16
} // namespace detail

} // namespace ext::oneapi
} // namespace _V1
} // namespace sycl

// Specialization of some functions in namespace `std`.
namespace std {

// Specialization of `std::hash<sycl::ext::oneapi::bfloat16>`.
template <> struct hash<sycl::ext::oneapi::bfloat16> {
  size_t operator()(sycl::ext::oneapi::bfloat16 const &Key) const noexcept {
    return hash<uint16_t>{}(sycl::bit_cast<uint16_t>(Key));
  }
};

// Specialization of `std::numeric_limits<sycl::ext::oneapi::bfloat16>`.
template <> struct numeric_limits<sycl::ext::oneapi::bfloat16> {
  // All following values are calculated based on description of each
  // function/value on https://en.cppreference.com/w/cpp/types/numeric_limits.
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr float_denorm_style has_denorm = denorm_present;
  static constexpr bool has_denorm_loss = false;
  static constexpr bool tinyness_before = false;
  static constexpr bool traps = false;
  static constexpr int max_exponent10 = 35;
  static constexpr int max_exponent = 127;
  static constexpr int min_exponent10 = -37;
  static constexpr int min_exponent = -126;
  static constexpr int radix = 2;
  static constexpr int max_digits10 = 4;
  static constexpr int digits = 8;
  static constexpr bool is_bounded = true;
  static constexpr int digits10 = 2;
  static constexpr bool is_modulo = false;
  static constexpr bool is_iec559 = true;
  static constexpr float_round_style round_style = round_to_nearest;

  static constexpr const sycl::ext::oneapi::bfloat16(min)() noexcept {
    return {uint16_t(0x80), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16(max)() noexcept {
    return {uint16_t(0x7f7f), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 lowest() noexcept {
    return {uint16_t(0xff7f), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 epsilon() noexcept {
    return {uint16_t(0x3c00), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 round_error() noexcept {
    return {uint16_t(0x3f00), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 infinity() noexcept {
    return {uint16_t(0x7f80), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 quiet_NaN() noexcept {
    return {uint16_t(0x7fc0), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 signaling_NaN() noexcept {
    return {uint16_t(0xff81), sycl::ext::oneapi::bfloat16::private_tag{}};
  }

  static constexpr const sycl::ext::oneapi::bfloat16 denorm_min() noexcept {
    return {uint16_t(0x1), sycl::ext::oneapi::bfloat16::private_tag{}};
  }
};

} // namespace std

#undef __SYCL_CONSTEXPR_BFLOAT16_HALF
#undef __SYCL_CONSTEXPR_BFLOAT16
