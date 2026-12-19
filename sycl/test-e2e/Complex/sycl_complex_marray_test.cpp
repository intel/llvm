// DEFINE: %{mathflags} = %if cl_options %{/clang:-fno-fast-math%} %else %{-fno-fast-math%}

// RUN: %{build} -fsycl-device-code-split=per_kernel %{mathflags} -o %t.out
// RUN: %{run} %t.out

// Tests the sycl::marray specialization for complex and the element-wise
// complex math functions of sycl_ext_oneapi_complex, on host and on device.
// Every element-wise result is compared against the scalar operation applied
// to the corresponding elements; the accuracy of the scalar operations is
// covered by the other tests in this directory.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/complex/complex.hpp>

#include <iostream>
#include <limits>

namespace syclex = sycl::ext::oneapi::experimental;

constexpr std::size_t N = 4;

// Comparison helpers usable in device code. The marray and the scalar results
// come from the same scalar function, but the compiler may still contract
// floating-point operations differently, hence the tolerance.
template <typename T> bool is_close(T X, T Y) {
  T Tol = T(16) * std::numeric_limits<T>::epsilon();
  T Diff = X - Y;
  T Mag = Y < T(0) ? -Y : Y;
  if (Diff < T(0))
    Diff = -Diff;
  return Diff <= Tol * Mag + std::numeric_limits<T>::min();
}

template <typename T>
bool is_close(const syclex::complex<T> &X, const syclex::complex<T> &Y) {
  T Tol = T(16) * std::numeric_limits<T>::epsilon();
  syclex::complex<T> Diff = X - Y;
  T DiffSq = Diff.real() * Diff.real() + Diff.imag() * Diff.imag();
  T MagSq = Y.real() * Y.real() + Y.imag() * Y.imag();
  return DiffSq <= Tol * Tol * MagSq + std::numeric_limits<T>::min();
}

inline bool is_close(bool X, bool Y) { return X == Y; }

// Records the line of the first failing check.
#define CHECK(COND)                                                            \
  do {                                                                         \
    if (Fail == 0 && !(COND))                                                  \
      Fail = __LINE__;                                                         \
  } while (0)

// Checks that each element of the marray MARRAY_EXPR matches SCALAR_EXPR,
// which may use the element index I.
#define CHECK_EACH(MARRAY_EXPR, SCALAR_EXPR)                                   \
  do {                                                                         \
    auto Res = (MARRAY_EXPR);                                                  \
    CHECK(Res.size() == N);                                                    \
    for (std::size_t I = 0; I < N; ++I)                                        \
      CHECK(is_close(Res[I], (SCALAR_EXPR)));                                  \
  } while (0)

// Returns 0 on success, or the line of the first failing check.
template <typename T> int run_checks() {
  using C = syclex::complex<T>;
  using M = sycl::marray<C, N>;
  using MT = sycl::marray<T, N>;

  int Fail = 0;

  const M A{C{T(1), T(2)}, C{T(-3), T(0.5)}, C{T(0.25), T(-1)}, C{T(2), T(2)}};
  const M B{C{T(0.5), T(-1.5)}, C{T(2), T(1)}, C{T(-1), T(-0.75)},
            C{T(2), T(2)}};
  const MT R{T(0.5), T(1), T(1.5), T(2)};
  const MT Theta{T(0), T(0.5), T(-1), T(2.5)};
  const C S{T(1.5), T(-0.5)};
  const T X = T(2);

  // Constructors, assignment and element access.
  {
    M Default{};
    for (std::size_t I = 0; I < N; ++I)
      CHECK(Default[I] == C{});

    M Filled{S};
    for (std::size_t I = 0; I < N; ++I)
      CHECK(Filled[I] == S);

    sycl::marray<C, 2> Half{A[0], A[1]};
    M Mixed{Half, A[2], A[3]};
    M FromReal{R};
    M Copy{A};
    for (std::size_t I = 0; I < N; ++I) {
      CHECK(Mixed[I] == A[I]);
      CHECK(FromReal[I] == C{R[I]});
      CHECK(Copy[I] == A[I]);
    }

    M Assigned;
    Assigned = B;
    for (std::size_t I = 0; I < N; ++I)
      CHECK(Assigned[I] == B[I]);
    Assigned = S;
    for (std::size_t I = 0; I < N; ++I)
      CHECK(Assigned[I] == S);

    Assigned[1] = A[1];
    CHECK(Assigned[1] == A[1]);

    std::size_t Count = 0;
    for (const C &Elem : A)
      CHECK(Elem == A[Count++]);
    CHECK(Count == N);
    CHECK(M::size() == N);

    sycl::marray<C, 1> One{S};
    C FromOne = One;
    CHECK(FromOne == S);
  }

  // Operators.
  CHECK_EACH(A + B, A[I] + B[I]);
  CHECK_EACH(A - B, A[I] - B[I]);
  CHECK_EACH(A * B, A[I] * B[I]);
  CHECK_EACH(A / B, A[I] / B[I]);

  CHECK_EACH(A + S, A[I] + S);
  CHECK_EACH(A - S, A[I] - S);
  CHECK_EACH(A * S, A[I] * S);
  CHECK_EACH(A / S, A[I] / S);

  CHECK_EACH(S + B, S + B[I]);
  CHECK_EACH(S - B, S - B[I]);
  CHECK_EACH(S * B, S * B[I]);
  CHECK_EACH(S / B, S / B[I]);

  CHECK_EACH(A * X, A[I] * X);
  CHECK_EACH(X / B, X / B[I]);

  {
    M Tmp = A;
    CHECK_EACH(Tmp += B, A[I] + B[I]);
    Tmp = A;
    CHECK_EACH(Tmp -= B, A[I] - B[I]);
    Tmp = A;
    CHECK_EACH(Tmp *= B, A[I] * B[I]);
    Tmp = A;
    CHECK_EACH(Tmp /= B, A[I] / B[I]);
    Tmp = A;
    CHECK_EACH(Tmp += S, A[I] + S);
    Tmp = A;
    CHECK_EACH(Tmp -= S, A[I] - S);
    Tmp = A;
    CHECK_EACH(Tmp *= S, A[I] * S);
    Tmp = A;
    CHECK_EACH(Tmp /= S, A[I] / S);
  }

  // The scalar operand may refer to an element of the marray being modified.
  {
    M Tmp = A;
    CHECK_EACH(Tmp += Tmp[0], A[I] + A[0]);
    Tmp = A;
    CHECK_EACH(Tmp -= Tmp[1], A[I] - A[1]);
    Tmp = A;
    CHECK_EACH(Tmp *= Tmp[0], A[I] * A[0]);
    Tmp = A;
    CHECK_EACH(Tmp /= Tmp[1], A[I] / A[1]);
    Tmp = A;
    CHECK_EACH(Tmp = Tmp[2], A[2]);
  }

  CHECK_EACH(+A, A[I]);
  CHECK_EACH(-A, -A[I]);

  // A and B only have their last element in common.
  CHECK_EACH(A == B, I == N - 1);
  CHECK_EACH(A != B, I != N - 1);
  CHECK_EACH(A == A[2], I == 2);
  CHECK_EACH(A[2] != A, I != 2);

  // Element-wise math functions.
  CHECK_EACH(syclex::real(A), A[I].real());
  CHECK_EACH(syclex::imag(A), A[I].imag());
  CHECK_EACH(syclex::abs(A), syclex::abs(A[I]));
  CHECK_EACH(syclex::arg(A), syclex::arg(A[I]));
  CHECK_EACH(syclex::arg(R), syclex::arg(R[I]));
  CHECK_EACH(syclex::norm(A), syclex::norm(A[I]));
  CHECK_EACH(syclex::norm(R), syclex::norm(R[I]));
  CHECK_EACH(syclex::conj(A), syclex::conj(A[I]));
  CHECK_EACH(syclex::conj(R), syclex::conj(R[I]));
  CHECK_EACH(syclex::proj(A), syclex::proj(A[I]));
  CHECK_EACH(syclex::proj(R), syclex::proj(R[I]));

  CHECK_EACH(syclex::polar(R), syclex::polar(R[I]));
  CHECK_EACH(syclex::polar(R, X), syclex::polar(R[I], X));
  CHECK_EACH(syclex::polar(R, Theta), syclex::polar(R[I], Theta[I]));
  CHECK_EACH(syclex::polar(X, Theta), syclex::polar(X, Theta[I]));

  CHECK_EACH(syclex::log(A), syclex::log(A[I]));
  CHECK_EACH(syclex::log10(A), syclex::log10(A[I]));
  CHECK_EACH(syclex::sqrt(A), syclex::sqrt(A[I]));
  CHECK_EACH(syclex::exp(A), syclex::exp(A[I]));

  CHECK_EACH(syclex::pow(A, R), syclex::pow(A[I], R[I]));
  CHECK_EACH(syclex::pow(A, X), syclex::pow(A[I], X));
  CHECK_EACH(syclex::pow(S, R), syclex::pow(S, R[I]));
  CHECK_EACH(syclex::pow(A, B), syclex::pow(A[I], B[I]));
  CHECK_EACH(syclex::pow(A, S), syclex::pow(A[I], S));
  CHECK_EACH(syclex::pow(S, B), syclex::pow(S, B[I]));
  CHECK_EACH(syclex::pow(R, B), syclex::pow(R[I], B[I]));
  CHECK_EACH(syclex::pow(R, S), syclex::pow(R[I], S));
  CHECK_EACH(syclex::pow(X, B), syclex::pow(X, B[I]));

  CHECK_EACH(syclex::asinh(A), syclex::asinh(A[I]));
  CHECK_EACH(syclex::acosh(A), syclex::acosh(A[I]));
  CHECK_EACH(syclex::atanh(A), syclex::atanh(A[I]));
  CHECK_EACH(syclex::sinh(A), syclex::sinh(A[I]));
  CHECK_EACH(syclex::cosh(A), syclex::cosh(A[I]));
  CHECK_EACH(syclex::tanh(A), syclex::tanh(A[I]));
  CHECK_EACH(syclex::asin(A), syclex::asin(A[I]));
  CHECK_EACH(syclex::acos(A), syclex::acos(A[I]));
  CHECK_EACH(syclex::atan(A), syclex::atan(A[I]));
  CHECK_EACH(syclex::sin(A), syclex::sin(A[I]));
  CHECK_EACH(syclex::cos(A), syclex::cos(A[I]));
  CHECK_EACH(syclex::tan(A), syclex::tan(A[I]));

  return Fail;
}

template <typename T> bool test_host(const char *TypeName) {
  int Fail = run_checks<T>();
  if (Fail)
    std::cerr << "Host check at line " << Fail << " failed for " << TypeName
              << std::endl;
  return Fail == 0;
}

template <typename T> bool test_device(sycl::queue &Q, const char *TypeName) {
  int Fail = -1;
  {
    sycl::buffer<int> FailBuf{&Fail, 1};
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor FailAcc{FailBuf, CGH, sycl::write_only};
      CGH.single_task([=] { FailAcc[0] = run_checks<T>(); });
    });
  }
  if (Fail)
    std::cerr << "Device check at line " << Fail << " failed for " << TypeName
              << std::endl;
  return Fail == 0;
}

// An marray of complex can be captured by a kernel and stored in a buffer.
bool test_device_copy(sycl::queue &Q) {
  using C = syclex::complex<float>;
  using M = sycl::marray<C, N>;

  const M In{C{1.0f, 2.0f}, C{-3.0f, 0.5f}, C{0.25f, -1.0f}, C{2.0f, 2.0f}};
  M Out{};
  {
    sycl::buffer<M> OutBuf{&Out, 1};
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor OutAcc{OutBuf, CGH, sycl::write_only};
      CGH.single_task([=] { OutAcc[0] = syclex::conj(In) * C{0.0f, 1.0f}; });
    });
  }

  bool Pass = true;
  for (std::size_t I = 0; I < N; ++I)
    Pass &= is_close(Out[I], syclex::conj(In[I]) * C{0.0f, 1.0f});

  if (!Pass)
    std::cerr << "Device copy check failed" << std::endl;
  return Pass;
}

int main() {
  sycl::queue Q;
  bool Pass = true;

  Pass &= test_host<float>("float");
  Pass &= test_host<double>("double");
  Pass &= test_host<sycl::half>("sycl::half");

  Pass &= test_device<float>(Q, "float");
  if (Q.get_device().has(sycl::aspect::fp64))
    Pass &= test_device<double>(Q, "double");
  if (Q.get_device().has(sycl::aspect::fp16))
    Pass &= test_device<sycl::half>(Q, "sycl::half");

  Pass &= test_device_copy(Q);

  if (Pass)
    std::cout << "Passed" << std::endl;
  return Pass ? 0 : 1;
}
