// RUN: %clang_cc1 -fsycl-is-device -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected,device,cxx17 %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++17 -fno-spell-checking -fsyntax-only -verify=expected,cxx17 %s
// RUN: %clang_cc1 -fsycl-is-device -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++20 -fno-spell-checking -fsyntax-only -verify=expected %s

// __builtin_sycl_resolve_kernel_function(kernel-name, args...) resolves the
// kernel the way the call kernel-name(args...) would: kernel-name is looked up
// as the callee of a call, so argument-dependent lookup applies (as for a CUDA
// kernel launch kernel-name<<<...>>>(args...)), and a leading placeholder
// argument whose class names a type with __sycl_khr_argument_type stands for a
// value of that type.

#define KERNEL                                                                 \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]

namespace sycl {
template <int D = 1> class nd_item {
  nd_item() = delete;
};
namespace khr {
template <int D> struct nd_item_arg_t {
  using __sycl_khr_argument_type = nd_item<D>;
};
template <int D> inline constexpr nd_item_arg_t<D> nd_item_arg{};
} // namespace khr
} // namespace sycl

template <auto *F> struct kernel_function_s {};
template <auto *F> constexpr kernel_function_s<F> kernel_function{};

#define CALL(NAME, ...)                                                        \
  kernel_function<__builtin_sycl_resolve_kernel_function(NAME, ##__VA_ARGS__)>

template <typename T, typename U> constexpr bool is_same_v = false;
template <typename T> constexpr bool is_same_v<T, T> = true;
#define RESOLVES(L, ...)                                                       \
  is_same_v<decltype(L), const kernel_function_s<__VA_ARGS__>>

using sycl::nd_item;
using sycl::khr::nd_item_arg;

// The placeholder deduces the dimensions and selects an overload by them.
KERNEL void dims(nd_item<1>, float *) {}
KERNEL void dims(nd_item<2>, float *) {}
template <int D> KERNEL void tdims(nd_item<D>, float *) {}
template void tdims<1>(nd_item<1>, float *);

// The other arguments are converted as in a call.
KERNEL void conv(nd_item<1>, const float *, unsigned long) {}

KERNEL void plain(int *) {}
KERNEL void none() {}

void placeholder(float *f, int *i) {
  static_assert(RESOLVES(CALL(dims, nd_item_arg<1>, f),
                         static_cast<void (*)(nd_item<1>, float *)>(dims)));
  static_assert(RESOLVES(CALL(dims, nd_item_arg<2>, f),
                         static_cast<void (*)(nd_item<2>, float *)>(dims)));
  static_assert(RESOLVES(CALL(tdims, nd_item_arg<1>, f), tdims<1>));
  static_assert(RESOLVES(CALL(conv, nd_item_arg<1>, f, 4), conv));
  static_assert(RESOLVES(CALL(plain, i), plain));
  static_assert(RESOLVES(CALL(none), none));
  // The old operand form, a call, is still accepted.
  static_assert(RESOLVES(CALL(plain(i)), plain));

  (void)CALL(dims, nd_item_arg<3>, f); // expected-error {{no matching function for call to 'dims'}}
  (void)CALL(plain, f); // expected-error {{no matching function for call to 'plain'}}
  // The placeholder only stands for an nd_item as the first argument.
  (void)CALL(dims, f, nd_item_arg<1>); // expected-error {{no matching function for call to 'dims'}}
  // expected-note@* 0+ {{candidate}}
}

// The placeholder is not an nd_item and does not convert to one.
void misuse(float *f) {
  dims(nd_item_arg<1>, f); // expected-error {{no matching function for call to 'dims'}}
  nd_item<1> copy = nd_item_arg<1>; // expected-error {{no viable conversion}}
  const nd_item<1> &ref = nd_item_arg<1>; // expected-error {{no viable conversion}}
}

namespace associated {
struct buf {
  float *p;
};
KERNEL void kernel(nd_item<1>, buf) {}
template <typename T> KERNEL void tkernel(nd_item<1>, buf, T) {}
template void tkernel<int>(nd_item<1>, buf, int);
void host_function(buf); // expected-note 0+ {{declared here}}
} // namespace associated

// Found by argument-dependent lookup at the point of instantiation.
template <typename B> auto launch_late(B b) {
  return CALL(late, nd_item_arg<1>, b);
}
template <typename B> auto launch_late_template_id(B b) {
  // cxx17-warning@+1 {{use of function template name with no prior declaration in function call with explicit template arguments is a C++20 extension}}
  return CALL(tlate<int>, nd_item_arg<1>, b, 1);
}

namespace associated {
KERNEL void late(nd_item<1>, buf) {}
template <typename T> KERNEL void tlate(nd_item<1>, buf, T) {}
template void tlate<int>(nd_item<1>, buf, int);
} // namespace associated

void adl(associated::buf b) {
  static_assert(RESOLVES(CALL(kernel, nd_item_arg<1>, b), associated::kernel));
  static_assert(RESOLVES(CALL(tkernel, nd_item_arg<1>, b, 1),
                         associated::tkernel<int>));
  static_assert(is_same_v<decltype(launch_late(b)),
                          kernel_function_s<associated::late>>);

  // An ADL-only template-id, as in a call: a C++20 feature.
  // cxx17-warning@+1 {{use of function template name with no prior declaration in function call with explicit template arguments is a C++20 extension}}
  static_assert(RESOLVES(CALL(tkernel<int>, nd_item_arg<1>, b, 1),
                         associated::tkernel<int>));
  // cxx17-note@+1 {{in instantiation of function template specialization}}
  static_assert(is_same_v<decltype(launch_late_template_id(b)),
                          kernel_function_s<associated::tlate<int>>>);

  // Parentheses and qualification suppress argument-dependent lookup.
  (void)CALL((kernel), nd_item_arg<1>, b); // expected-error {{use of undeclared identifier 'kernel'}}
  (void)CALL(::kernel, nd_item_arg<1>, b); // expected-error {{no member named 'kernel' in the global namespace}}
  // Only the first operand names the callee.
  (void)CALL(associated::kernel, nd_item_arg<1>, host_function); // expected-error {{use of undeclared identifier 'host_function'}}
  // Finding a function by argument-dependent lookup does not make it a kernel.
  (void)CALL(host_function, b); // device-error {{not a SYCL free function kernel}}
}
