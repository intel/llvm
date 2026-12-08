// RUN: %clang_cc1 -fsycl-is-device -internal-isystem %S/Inputs -triple spir64 \
// RUN:   -fsyntax-only -verify %s

// Checks that the device compiler diagnoses a leading nd_item parameter of a
// sycl_khr_free_function_kernels kernel that it cannot initialize, because the
// nd_item type does not provide nd_item::__get_current_nd_item.

namespace sycl {
template <int Dims> class [[__sycl_detail__::sycl_type(nd_item)]] nd_item {};
} // namespace sycl

[[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]] void
kernel(sycl::nd_item<1> it, int *p) {} // expected-error {{the SYCL implementation cannot initialize the leading 'sycl::nd_item<1>' parameter of the free function kernel}}
