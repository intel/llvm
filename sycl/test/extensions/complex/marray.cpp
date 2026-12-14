// RUN: %clangxx -fsycl -fsyntax-only %s

// Checks the interface of the sycl::marray specialization for complex and of
// the element-wise complex math functions of sycl_ext_oneapi_complex.

#include <sycl/sycl.hpp>

#include <type_traits>
#include <utility>

namespace syclex = sycl::ext::oneapi::experimental;

// Detection of valid expressions.
#define DEFINE_BINOP_TRAIT(NAME, OP)                                           \
  template <typename L, typename R, typename = void>                           \
  struct NAME : std::false_type {};                                            \
  template <typename L, typename R>                                            \
  struct NAME<L, R,                                                            \
              std::void_t<decltype(std::declval<L>() OP std::declval<R>())>>   \
      : std::true_type {};

#define DEFINE_UNOP_TRAIT(NAME, EXPR)                                          \
  template <typename X, typename = void> struct NAME : std::false_type {};     \
  template <typename X>                                                        \
  struct NAME<X, std::void_t<decltype(EXPR)>> : std::true_type {};

DEFINE_BINOP_TRAIT(has_mod, %)
DEFINE_BINOP_TRAIT(has_and, &)
DEFINE_BINOP_TRAIT(has_or, |)
DEFINE_BINOP_TRAIT(has_xor, ^)
DEFINE_BINOP_TRAIT(has_shl, <<)
DEFINE_BINOP_TRAIT(has_shr, >>)
DEFINE_BINOP_TRAIT(has_mod_assign, %=)
DEFINE_BINOP_TRAIT(has_and_assign, &=)
DEFINE_BINOP_TRAIT(has_or_assign, |=)
DEFINE_BINOP_TRAIT(has_xor_assign, ^=)
DEFINE_BINOP_TRAIT(has_shl_assign, <<=)
DEFINE_BINOP_TRAIT(has_shr_assign, >>=)
DEFINE_BINOP_TRAIT(has_lt, <)
DEFINE_BINOP_TRAIT(has_gt, >)
DEFINE_BINOP_TRAIT(has_le, <=)
DEFINE_BINOP_TRAIT(has_ge, >=)
DEFINE_BINOP_TRAIT(has_logical_and, &&)
DEFINE_BINOP_TRAIT(has_logical_or, ||)

DEFINE_UNOP_TRAIT(has_pre_inc, ++std::declval<X>())
DEFINE_UNOP_TRAIT(has_post_inc, std::declval<X>()++)
DEFINE_UNOP_TRAIT(has_pre_dec, --std::declval<X>())
DEFINE_UNOP_TRAIT(has_post_dec, std::declval<X>()--)
DEFINE_UNOP_TRAIT(has_bitwise_not, ~std::declval<X>())
DEFINE_UNOP_TRAIT(has_logical_not, !std::declval<X>())

template <typename T, std::size_t N> void check_class() {
  using C = syclex::complex<T>;
  using M = sycl::marray<C, N>;
  using MB = sycl::marray<bool, N>;

  static_assert(std::is_same_v<typename M::value_type, C>);
  static_assert(std::is_same_v<typename M::reference, C &>);
  static_assert(std::is_same_v<typename M::const_reference, const C &>);
  static_assert(std::is_same_v<typename M::iterator, C *>);
  static_assert(std::is_same_v<typename M::const_iterator, const C *>);
  static_assert(M::size() == N);
  static_assert(sizeof(M) == N * sizeof(C));

  static_assert(std::is_trivially_copyable_v<M>);
  static_assert(sycl::is_device_copyable_v<M>);

  static_assert(std::is_default_constructible_v<M>);
  static_assert(std::is_constructible_v<M, const C &>);
  // The constructor from a single element is explicit, unless the marray has
  // one element.
  static_assert(std::is_convertible_v<const C &, M> == (N == 1));
  static_assert(std::is_assignable_v<M &, const C &>);
  static_assert(std::is_assignable_v<M &, const M &>);
  // Only marrays of one element convert to their element.
  static_assert(std::is_convertible_v<M, C> == (N == 1));

  // Supported operators.
#define CHECK_BINOP(OP, RET)                                                   \
  static_assert(                                                               \
      std::is_same_v<RET, decltype(std::declval<const M &>()                   \
                                       OP std::declval<const M &>())>);        \
  static_assert(                                                               \
      std::is_same_v<RET, decltype(std::declval<const M &>()                   \
                                       OP std::declval<const C &>())>);        \
  static_assert(                                                               \
      std::is_same_v<RET, decltype(std::declval<const C &>()                   \
                                       OP std::declval<const M &>())>);
  CHECK_BINOP(+, M)
  CHECK_BINOP(-, M)
  CHECK_BINOP(*, M)
  CHECK_BINOP(/, M)
  CHECK_BINOP(==, MB)
  CHECK_BINOP(!=, MB)
#undef CHECK_BINOP

#define CHECK_OPASSIGN(OP)                                                     \
  static_assert(                                                               \
      std::is_same_v<M &, decltype(std::declval<M &>()                         \
                                       OP std::declval<const M &>())>);        \
  static_assert(                                                               \
      std::is_same_v<M &, decltype(std::declval<M &>()                         \
                                       OP std::declval<const C &>())>);
  CHECK_OPASSIGN(+=)
  CHECK_OPASSIGN(-=)
  CHECK_OPASSIGN(*=)
  CHECK_OPASSIGN(/=)
#undef CHECK_OPASSIGN

  static_assert(std::is_same_v<M, decltype(+std::declval<const M &>())>);
  static_assert(std::is_same_v<M, decltype(-std::declval<const M &>())>);

  // A real operand is treated as a complex number. An marray of one element
  // is excluded: it converts to and from its element, which makes the mixed
  // expression ambiguous.
  if constexpr (N != 1) {
    static_assert(std::is_same_v<M, decltype(std::declval<const M &>() * T())>);
    static_assert(std::is_same_v<M, decltype(T() * std::declval<const M &>())>);
  }

  // Operators that complex does not support are deleted.
#define CHECK_DELETED_BINOP(TRAIT)                                             \
  static_assert(!TRAIT<const M &, const M &>::value);                          \
  static_assert(!TRAIT<const M &, const C &>::value);                          \
  static_assert(!TRAIT<const C &, const M &>::value);
  CHECK_DELETED_BINOP(has_mod)
  CHECK_DELETED_BINOP(has_and)
  CHECK_DELETED_BINOP(has_or)
  CHECK_DELETED_BINOP(has_xor)
  CHECK_DELETED_BINOP(has_shl)
  CHECK_DELETED_BINOP(has_shr)
  CHECK_DELETED_BINOP(has_lt)
  CHECK_DELETED_BINOP(has_gt)
  CHECK_DELETED_BINOP(has_le)
  CHECK_DELETED_BINOP(has_ge)
  CHECK_DELETED_BINOP(has_logical_and)
  CHECK_DELETED_BINOP(has_logical_or)
#undef CHECK_DELETED_BINOP

#define CHECK_DELETED_OPASSIGN(TRAIT)                                          \
  static_assert(!TRAIT<M &, const M &>::value);                                \
  static_assert(!TRAIT<M &, const C &>::value);                                \
  static_assert(!TRAIT<C &, const M &>::value);
  CHECK_DELETED_OPASSIGN(has_mod_assign)
  CHECK_DELETED_OPASSIGN(has_and_assign)
  CHECK_DELETED_OPASSIGN(has_or_assign)
  CHECK_DELETED_OPASSIGN(has_xor_assign)
  CHECK_DELETED_OPASSIGN(has_shl_assign)
  CHECK_DELETED_OPASSIGN(has_shr_assign)
#undef CHECK_DELETED_OPASSIGN

  static_assert(!has_pre_inc<M &>::value);
  static_assert(!has_post_inc<M &>::value);
  static_assert(!has_pre_dec<M &>::value);
  static_assert(!has_post_dec<M &>::value);
  static_assert(!has_bitwise_not<const M &>::value);
  static_assert(!has_logical_not<const M &>::value);
}

template <typename T, std::size_t N> void check_math() {
  using C = syclex::complex<T>;
  using M = sycl::marray<C, N>;
  using MT = sycl::marray<T, N>;

  const M m{};
  const MT r{};
  const C c{};
  const T s{};

#define CHECK_RET(RET, EXPR) static_assert(std::is_same_v<RET, decltype(EXPR)>);

  CHECK_RET(MT, syclex::real(m))
  CHECK_RET(MT, syclex::imag(m))
  CHECK_RET(MT, syclex::abs(m))
  CHECK_RET(MT, syclex::arg(m))
  CHECK_RET(MT, syclex::arg(r))
  CHECK_RET(MT, syclex::norm(m))
  CHECK_RET(MT, syclex::norm(r))
  CHECK_RET(M, syclex::conj(m))
  CHECK_RET(M, syclex::conj(r))
  CHECK_RET(M, syclex::proj(m))
  CHECK_RET(M, syclex::proj(r))

  CHECK_RET(M, syclex::polar(r))
  CHECK_RET(M, syclex::polar(r, s))
  CHECK_RET(M, syclex::polar(r, r))
  CHECK_RET(M, syclex::polar(s, r))

  CHECK_RET(M, syclex::log(m))
  CHECK_RET(M, syclex::log10(m))
  CHECK_RET(M, syclex::sqrt(m))
  CHECK_RET(M, syclex::exp(m))

  CHECK_RET(M, syclex::pow(m, r))
  CHECK_RET(M, syclex::pow(m, s))
  CHECK_RET(M, syclex::pow(c, r))
  CHECK_RET(M, syclex::pow(m, m))
  CHECK_RET(M, syclex::pow(m, c))
  CHECK_RET(M, syclex::pow(c, m))
  CHECK_RET(M, syclex::pow(r, m))
  CHECK_RET(M, syclex::pow(r, c))
  CHECK_RET(M, syclex::pow(s, m))

  CHECK_RET(M, syclex::asinh(m))
  CHECK_RET(M, syclex::acosh(m))
  CHECK_RET(M, syclex::atanh(m))
  CHECK_RET(M, syclex::sinh(m))
  CHECK_RET(M, syclex::cosh(m))
  CHECK_RET(M, syclex::tanh(m))
  CHECK_RET(M, syclex::asin(m))
  CHECK_RET(M, syclex::acos(m))
  CHECK_RET(M, syclex::atan(m))
  CHECK_RET(M, syclex::sin(m))
  CHECK_RET(M, syclex::cos(m))
  CHECK_RET(M, syclex::tan(m))
#undef CHECK_RET

  // The scalar overloads are still selected for scalars.
  static_assert(std::is_same_v<C, decltype(syclex::sqrt(c))>);
  static_assert(std::is_same_v<C, decltype(syclex::pow(c, s))>);
  static_assert(std::is_same_v<C, decltype(syclex::polar(s, s))>);
}

template <typename T> void check_constructors() {
  using C = syclex::complex<T>;

  // Construction from a mix of elements and marrays.
  constexpr sycl::marray<C, 2> m2{C{1, 2}, C{3, 4}};
  constexpr sycl::marray<C, 4> m4{m2, C{5, 6}, C{7, 8}};
  static_assert(std::is_constructible_v<sycl::marray<C, 4>, C, C, C, C>);
  static_assert(std::is_constructible_v<sycl::marray<C, 4>, sycl::marray<C, 2>,
                                        sycl::marray<C, 2>>);
  static_assert(!std::is_constructible_v<sycl::marray<C, 4>, C, C, C>);
  static_assert(
      !std::is_constructible_v<sycl::marray<C, 4>, sycl::marray<C, 2>, C>);
  // Elements convertible to complex are accepted.
  static_assert(std::is_constructible_v<sycl::marray<C, 2>, T, T>);
  static_assert(
      std::is_constructible_v<sycl::marray<C, 2>, sycl::marray<T, 2>>);

  constexpr sycl::marray<C, 3> filled{C{1, 2}};
  constexpr sycl::marray<C, 3> zeros{};
  (void)m4;
  (void)filled;
  (void)zeros;
}

template <typename T> void check_all() {
  check_class<T, 1>();
  check_class<T, 3>();
  check_class<T, 4>();
  check_math<T, 1>();
  check_math<T, 3>();
  check_math<T, 4>();
  check_constructors<T>();
}

int main() {
  check_all<float>();
  check_all<double>();
  check_all<sycl::half>();
  return 0;
}
