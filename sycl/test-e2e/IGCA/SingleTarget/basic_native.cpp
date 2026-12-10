// --offload-arch=native compiles for the GPU in this machine, so the kernel
// must report that GPU's IGCA target.
// The build uses %{run-aux} so it runs on the machine that has the GPU.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: The driver does not define the IGCA macros yet
// (llvm/llvm-project#227877). They cannot be defined by hand here, since the
// IGCA target of the GPU is only known when the test runs, so this test relies
// on the driver defining them.

// RUN: %{run-aux} %{igca} --offload-arch=native %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

using namespace igca_test;

int main() {
  sycl::queue Q;
  sycl::device Dev = Q.get_device();
  intel_info::igca DeviceTarget = Dev.get_info<intel_info::device::igca>();
  target ReportedTarget = launch_igca_kernel(Q);
  // Native code is built for the device's own IGCA target: the same number and
  // the same feature set.
  // The device query has no "exact" bit, so the exact suffix is not compared:
  // on PVC the kernel reports igca_20ca and the device reports 20 compute.
  feature_set DeviceSet = has_compute(DeviceTarget)  ? feature_set::compute
                          : has_render(DeviceTarget) ? feature_set::render
                                                     : feature_set::core;
  bool OK = ReportedTarget.number == DeviceTarget.target &&
            ReportedTarget.set == DeviceSet;
  return OK ? 0 : 1;
}
