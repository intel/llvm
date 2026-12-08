// RUN: %clangxx -fsycl -fsyntax-only -D__DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS -Xclang -verify %s
// expected-no-diagnostics

// Checks that the sycl_khr_free_function_kernels launch functions accept the
// kernels and arguments the extension allows, including the nd_item_arg
// placeholder and SYCL_KHR_KERNEL_CALL, and that the
// sycl_khr_free_function_commands overloads still accept a lambda.

#include <sycl/sycl.hpp>

#ifndef SYCL_KHR_FREE_FUNCTION_KERNELS
#error "SYCL_KHR_FREE_FUNCTION_KERNELS is not defined"
#endif
#ifndef SYCL_KHR_KERNEL_CALL
#error "SYCL_KHR_KERNEL_CALL is not defined"
#endif

namespace khr = sycl::khr;

SYCL_KHR_KERNEL()
void plain(float *p, float v) {}

SYCL_KHR_KERNEL()
void with_item(sycl::nd_item<1> it, float *p, float v) {}

template <int Dims, typename T>
SYCL_KHR_KERNEL()
void fill(sycl::nd_item<Dims> it, T *p, T v) {}

SYCL_KHR_KERNEL()
void ping(sycl::nd_item<1>, float *) {}
SYCL_KHR_KERNEL()
void ping(sycl::nd_item<2>, float *) {}

SYCL_KHR_KERNEL()
void no_args() {}

namespace user {
struct buf {
  float *p;
};
// Found only by argument-dependent lookup.
SYCL_KHR_KERNEL()
void adl_only(sycl::nd_item<1>, buf) {}
} // namespace user

// The kernel is declared after the template and found by argument-dependent
// lookup at the point of instantiation.
template <typename T> void launch_late(sycl::queue q, T b) {
  khr::launch_grouped(q, sycl::range<1>{8}, sycl::range<1>{4},
                      SYCL_KHR_KERNEL_CALL(late, khr::nd_item_arg<1>, b));
}

namespace user {
SYCL_KHR_KERNEL()
void late(sycl::nd_item<1>, buf) {}
} // namespace user

void test(sycl::queue q, sycl::handler &h, float *f, int *i, user::buf b) {
  sycl::range<1> g1{8}, l1{4};
  sycl::range<2> g2{8, 8}, l2{4, 4};

  khr::launch_task(q, khr::kernel_function<plain>, f, 1.0f);
  khr::launch_task(h, khr::kernel_function<plain>, f, 1);
  khr::launch_task(q, khr::kernel_function<no_args>);
  khr::launch_grouped(q, g1, l1, khr::kernel_function<plain>, f, 1.0f);
  khr::launch_grouped(h, g2, l2, khr::kernel_function<plain>, f, 1.0f);

  khr::launch_grouped(q, g1, l1, khr::kernel_function<with_item>,
                      khr::nd_item_arg<1>, f, 1.0f);
  khr::launch_grouped(h, g1, l1, khr::kernel_function<with_item>,
                      khr::nd_item_arg<1>, f, 1);
  khr::launch_grouped(q, g2, l2, khr::kernel_function<fill<2, int>>,
                      khr::nd_item_arg<2>, i, 1);

  khr::launch_task(q, SYCL_KHR_KERNEL_CALL(plain, f, 1.0f));
  khr::launch_task(q, SYCL_KHR_KERNEL_CALL(no_args));
  // The placeholder resolves as an nd_item: it deduces Dims and selects the
  // overload by dimension.
  khr::launch_grouped(q, g1, l1,
                      SYCL_KHR_KERNEL_CALL(fill, khr::nd_item_arg<1>, i, 1));
  khr::launch_grouped(q, g2, l2,
                      SYCL_KHR_KERNEL_CALL(ping, khr::nd_item_arg<2>, f));
  khr::launch_grouped(
      h, g1, l1, SYCL_KHR_KERNEL_CALL(with_item, khr::nd_item_arg<1>, f, 1));
  khr::launch_grouped(q, g1, l1,
                      SYCL_KHR_KERNEL_CALL(adl_only, khr::nd_item_arg<1>, b));
  launch_late(q, b);

  khr::launch_grouped(q, g1, l1, [=](sycl::nd_item<1>) {});
  khr::launch_grouped(h, g1, l1, [=](sycl::nd_item<1>) {});
  khr::launch_task(q, [=]() {});
  khr::launch_task(h, [=]() {});
}
