// Builds for real device names (AOT) with --no-offload-embed-virtual-arch: the
// binary holds native code for the named devices and no IR for their targets,
// so that code runs only on the named devices. IR is kept only for virtual
// targets that are also requested. The kernel must report the target
// expected_target() picks. It treats a non-exact target such as igca_40r as
// runnable on every compatible device, so a RUN line passes 0 on devices that
// have no code they can run, from the lit features of the device.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=xe-dg2,xe-bmg-g21 --no-offload-embed-virtual-arch -DIGCA_TARGETS='"igca_15ra,igca_40r"' %s -o %tdg2bmg.out
// RUN: %{run} %tdg2bmg.out %if gpu-intel-dg2 || arch-intel_gpu_bmg_g21 %{ 1 %} %else %{ 0 %}
// RUN: %{igca} --offload-arch=igca_10,xe-dg2 --no-offload-embed-virtual-arch -DIGCA_TARGETS='"igca_10,igca_15ra"' %s -o %t10.out
// RUN: %{run} %t10.out
// The kept igca_40r IR runs on devices compatible with it, not only on DG2.
// RUN: %{igca} --offload-arch=igca_40r,xe-dg2 --no-offload-embed-virtual-arch -DIGCA_TARGETS='"igca_15ra,igca_40r"' %s -o %t40r.out
// RUN: %{run} %t40r.out

#include "../Inputs/igca_common.hpp"

#include <string_view>

using namespace igca_test;

int main(int Argc, char *Argv[]) {
  sycl::queue Q;
  auto DeviceTarget = Q.get_device().get_info<intel_info::device::igca>();
  std::optional<target> Expected = expected_target(IGCA_TARGETS, DeviceTarget);
  if (Argc > 1 && std::string_view(Argv[1]) == "0")
    Expected.reset();
  try {
    target ReportedTarget = launch_igca_kernel(Q);
    return Expected && ReportedTarget == *Expected ? 0 : 1;
  } catch (const sycl::exception &) {
    return Expected ? 1 : 0;
  }
}
