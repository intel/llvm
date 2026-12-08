// RUN: %clang_cc1 -fsycl-is-device -triple spir64 -internal-isystem %S/Inputs \
// RUN:   -fsycl-int-header=%t.h -emit-llvm %s -o - | FileCheck %s
// RUN: FileCheck --check-prefix=INT-HEADER %s < %t.h

// Checks that the leading nd_item parameter of a sycl_khr_free_function_kernels
// kernel is not a kernel argument: the kernel initializes it with
// nd_item::__get_current_nd_item and the integration header describes only the
// remaining parameters. An nd_item that is not the leading parameter, or that
// belongs to a sycl_ext_oneapi_free_function_kernels kernel, stays a kernel
// argument.

#include "sycl.hpp"

namespace sycl {
template <int Dims> class [[__sycl_detail__::sycl_type(nd_item)]] nd_item {
public:
  static nd_item __get_current_nd_item();
  int get_id() const;
};
} // namespace sycl

#define KHR_KERNEL                                                             \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]
#define ONEAPI_ND_KERNEL                                                       \
  [[__sycl_detail__::add_ir_attributes_function("sycl-nd-range-kernel", 1)]]

KHR_KERNEL void khr_leading(sycl::nd_item<1> it, int *p, float v) {
  p[it.get_id()] = v;
}
// CHECK: define {{.*}}spir_kernel void @{{.*}}__sycl_kernel_khr_leading{{[^(]*}}(ptr addrspace(1) noundef align 4 %__arg_p, float noundef %__arg_v) {{.*}}#[[KHR_ATTRS:[0-9]+]]
// CHECK: call spir_func void @_ZN4sycl7nd_itemILi1EE21__get_current_nd_itemEv(

template <int Dims, typename T>
KHR_KERNEL void khr_template(sycl::nd_item<Dims> it, T *p) {}
template void khr_template<2, int>(sycl::nd_item<2>, int *);
// CHECK: define {{.*}}spir_kernel void @{{.*}}__sycl_kernel_khr_templateILi2EiE{{[^(]*}}(ptr addrspace(1) noundef align 4 %__arg_p)
// CHECK: call spir_func void @_ZN4sycl7nd_itemILi2EE21__get_current_nd_itemEv(

KHR_KERNEL void khr_not_leading(int *p, sycl::nd_item<1> it) {}
// CHECK: define {{.*}}spir_kernel void @{{.*}}__sycl_kernel_khr_not_leading{{[^(]*}}(ptr addrspace(1) noundef align 4 %__arg_p, ptr noundef byval(%"class.sycl::nd_item") align 1 %__arg_it)

ONEAPI_ND_KERNEL void oneapi_leading(sycl::nd_item<1> it, int *p) {}
// CHECK: define {{.*}}spir_kernel void @{{.*}}__sycl_kernel_oneapi_leading{{[^(]*}}(ptr noundef byval(%"class.sycl::nd_item") align 1 %__arg_it, ptr addrspace(1) noundef align 4 %__arg_p)

// CHECK: attributes #[[KHR_ATTRS]] = {{.*}}"sycl-khr-kernel"="1"

// INT-HEADER:      const kernel_param_desc_t kernel_signatures[] = {
// INT-HEADER-NEXT:   //--- _Z25__sycl_kernel_khr_leadingN4sycl7nd_itemILi1EEEPif
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_pointer, 8, 0 },
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_std_layout, 4, 0 },
// INT-HEADER-EMPTY:
// INT-HEADER-NEXT:   //--- _Z26__sycl_kernel_khr_templateILi2EiEvN4sycl7nd_itemIXT_EEEPT0_
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_pointer, 8, 0 },
// INT-HEADER-EMPTY:
// INT-HEADER-NEXT:   //--- _Z29__sycl_kernel_khr_not_leadingPiN4sycl7nd_itemILi1EEE
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_pointer, 8, 0 },
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_std_layout, 1, 0 },
// INT-HEADER-EMPTY:
// INT-HEADER-NEXT:   //--- _Z28__sycl_kernel_oneapi_leadingN4sycl7nd_itemILi1EEEPi
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_std_layout, 1, 0 },
// INT-HEADER-NEXT:   { kernel_param_kind_t::kind_pointer, 8, 0 },

// The forward declaration keeps the C++ signature, so that the host resolves
// the kernel as the device does.
// INT-HEADER: void khr_leading(sycl::nd_item<1> it, int * p, float v);
// INT-HEADER: static constexpr unsigned getNumParams() { return 2; }
// INT-HEADER: struct detail::is_khr_kernel<__sycl_shim1()> {
// INT-HEADER-NEXT:   static constexpr bool value = true;
// INT-HEADER: struct ext::oneapi::experimental::is_nd_range_kernel<__sycl_shim4(), 1> {
