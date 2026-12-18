// RUN: %clangxx -fsycl -fsyntax-only -Xclang -verify %s -Xclang -verify-ignore-unexpected=note
// GCC diagnoses binding a host atomic_ref through an unrelated std::atomic<T>
// or uintptr_t type. Keep the SYCL headers non-system for this check.
// RUN: %if linux && !libcxx %{ g++ -std=c++17 -O2 -Werror=strict-aliasing -Wstrict-aliasing=1 -I%sycl_include -fsyntax-only %s %}
// expected-no-diagnostics
#include <sycl/atomic_ref.hpp>

struct A {};

int main() {
  double d = 10.0;
  auto ref_d = sycl::atomic_ref<double, sycl::memory_order_acq_rel,
                                sycl::memory_scope_device,
                                sycl::access::address_space::local_space>(d);


  int i = 10;
  auto ref_i = sycl::atomic_ref<int, sycl::memory_order_acq_rel,
                                sycl::memory_scope_device,
                                sycl::access::address_space::local_space>(i);

  A a;
  A* p = &a;
  auto ref_p = sycl::atomic_ref<A *, sycl::memory_order_acq_rel,
                                sycl::memory_scope_device>(p);
  A *expected = nullptr;
  ref_p.compare_exchange_strong(expected, &a);
  ref_p.compare_exchange_weak(expected, &a);
  return 0;
}
