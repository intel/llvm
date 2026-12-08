// RUN: %clangxx -fsycl -fsyntax-only -D__DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS -Xclang -verify -Xclang -verify-ignore-unexpected=note %s

// Checks that the sycl_khr_free_function_kernels launch functions reject
// arguments that do not match the kernel, and an nd_item_arg placeholder that
// does not stand for the kernel's leading nd_item.

#include <sycl/sycl.hpp>

namespace khr = sycl::khr;
namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_KHR_KERNEL()
void plain(float *p) {}

SYCL_KHR_KERNEL()
void with_item(sycl::nd_item<1> it, float *p) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void oneapi_kernel(float *p) {}

void test(sycl::queue q, float *f, int *i) {
  sycl::range<1> g1{8}, l1{4};
  sycl::range<2> g2{8, 8}, l2{4, 4};

  // Argument of the wrong type.
  khr::launch_task(q, khr::kernel_function<plain>, i); // expected-error {{no matching function for call to 'launch_task'}}
  // The nd_item is not passed.
  khr::launch_grouped(q, g1, l1, khr::kernel_function<with_item>, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // The placeholder's dimensions differ from the kernel's nd_item.
  khr::launch_grouped(q, g2, l2, khr::kernel_function<with_item>, khr::nd_item_arg<2>, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // The kernel has no nd_item parameter.
  khr::launch_grouped(q, g1, l1, khr::kernel_function<plain>, khr::nd_item_arg<1>, f); // expected-error {{no matching function for call to 'launch_grouped'}}
  // A single task has no nd_item.
  khr::launch_task(q, khr::kernel_function<with_item>, khr::nd_item_arg<1>, f); // expected-error {{no matching function for call to 'launch_task'}}
  // The placeholder is not the first kernel argument.
  khr::launch_grouped(q, g1, l1, SYCL_KHR_KERNEL_CALL(with_item, f, khr::nd_item_arg<1>)); // expected-error {{no matching function for call to 'with_item'}}

  // The placeholder is not an nd_item and does not convert to one.
  with_item(khr::nd_item_arg<1>, f); // expected-error {{no matching function for call to 'with_item'}}
  sycl::nd_item<1> copy = khr::nd_item_arg<1>; // expected-error {{no viable conversion}}
  const sycl::nd_item<1> &ref = khr::nd_item_arg<1>; // expected-error {{no viable conversion}}

#ifndef __SYCL_DEVICE_ONLY__
  // Only the host compilation knows which functions are SYCL_KHR_KERNEL
  // kernels.
  khr::launch_task(q, khr::kernel_function<oneapi_kernel>, f); // expected-error {{no matching function for call to 'launch_task'}}
#endif
}
