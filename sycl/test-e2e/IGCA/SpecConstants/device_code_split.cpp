// With -fsycl-device-code-split=per_kernel, each kernel is built into its own
// module, and a kernel that uses only FloatId must still find its value: the
// specialization constant IDs are assigned before the split, so they match the
// host's IDs in every module and, for several targets, in every sub-module.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10 -fsycl-device-code-split=per_kernel %s -o %t1.out
// RUN: %{run} %t1.out
// RUN: %{igca} --offload-arch=igca_10,igca_20ca,igca_40r -fsycl-device-code-split=per_kernel %s -o %t2.out
// RUN: %{run} %t2.out

#include "../Inputs/spec_constants.hpp"

#include <type_traits>

using namespace igca_test;

template <auto &Id>
using spec_type = typename std::remove_reference_t<decltype(Id)>::value_type;

// Launches a kernel that reads only the specialization constant Id. With
// Value, the host first sets it.
template <typename KernelName, auto &Id>
spec_type<Id> read_spec_constant(sycl::queue &Q,
                                 std::optional<spec_type<Id>> Value = {}) {
  spec_type<Id> Result{};
  {
    sycl::buffer<spec_type<Id>> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      if (Value)
        CGH.set_specialization_constant<Id>(*Value);
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task<KernelName>([=](sycl::kernel_handler KH) {
        Acc[0] = KH.get_specialization_constant<Id>();
      });
    });
  }
  return Result;
}

int main() {
  sycl::queue Q;
  bool OK = read_spec_constant<class int_kernel, IntId>(Q) == Defaults.i &&
            read_spec_constant<class int_kernel, IntId>(Q, NonDefaults.i) ==
                NonDefaults.i &&
            read_spec_constant<class float_kernel, FloatId>(Q) == Defaults.f &&
            read_spec_constant<class float_kernel, FloatId>(Q, NonDefaults.f) ==
                NonDefaults.f;
  return OK ? 0 : 1;
}
