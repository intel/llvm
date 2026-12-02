// Without --offload-arch (legacy -fsycl-targets mode) device code sees
// __OFFLOAD_ARCH_INTEL_GENERIC__ and none of the __OFFLOAD_ARCH_IGCA*__ macros.

// REQUIRES: level_zero
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

#include "Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  // No IGCA macros: the kernel reports number 0, Core, not exact.
  if (!(igca_test::launch_igca_kernel(Q) == igca_test::target{}))
    return 1;

  int Generic = 0;
  {
    sycl::buffer<int> Buf(&Generic, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=] {
        Acc[0] = 0;
#ifdef __OFFLOAD_ARCH_INTEL_GENERIC__
        Acc[0] = __OFFLOAD_ARCH_INTEL_GENERIC__;
#endif
      });
    });
  }
  return Generic == 1 ? 0 : 1;
}
