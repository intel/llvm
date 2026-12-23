// Only the igca_20 and newer code of the kernel uses double, so only that
// code requires aspect::fp64. Built for igca_10 and igca_20c, the compute
// device (PVC) runs the igca_20c code, which needs fp64; every other device
// runs the igca_10 code, which needs nothing and must launch even without
// fp64. This checks that the runtime checks the aspects of the code the device
// loaded, not of another target in the binary or of all of them together.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20c %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

using namespace igca_test;

int main(int argc, char **) {
  sycl::queue Q;
  // A run-time value, so the compiler cannot fold the double math away.
  [[maybe_unused]] int One = argc;
  bool Uses20 = can_run_on(parse_target("igca_20c"),
                           Q.get_device().get_info<intel_info::device::igca>());

  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=] {
        Acc[0] = 1;
#if defined(__OFFLOAD_ARCH_IGCA__) && __OFFLOAD_ARCH_IGCA__ >= 20
        double D = One / 3.0;
        Acc[0] = static_cast<int>(D * 6.0 + 0.5);
#endif
      });
    });
  }
  return Result == (Uses20 ? 2 : 1) ? 0 : 1;
}
