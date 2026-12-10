// RUN: %clangxx %fsycl-host-only -fsyntax-only -Xclang -verify %s -I %sycl_include
// expected-no-diagnostics

// This is a regression test for conversion between integer types and bfloat16 on the host.
// This used to fail to compiler in the past.

#include <sycl/sycl.hpp>

void foo() {
  using sycl::ext::oneapi::bfloat16;

  sycl::vec<unsigned int, 2> V_uint{1, 2};
  sycl::vec<int, 2> V_int{1, 2};
  (void)V_uint.template convert<bfloat16>();
  (void)V_int.template convert<bfloat16>();
}
