// AOT build with --no-offload-embed-virtual-arch: the binary holds only native
// code, so it runs only on the device it was built for, and there is no IR to
// recompile from. The default specialization constant values work, also when
// the host sets them explicitly (Level Zero reuses the native code), and
// setting other values makes the launch throw. The same holds for values set
// on a kernel bundle. Each binary runs only on its own kind of device.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=xe-tgl --no-offload-embed-virtual-arch %s -o %ttgl.out
// RUN: %if arch-intel_gpu_tgllp %{ %{run} %ttgl.out %}
// RUN: %{igca} --offload-arch=xe-dg2 --no-offload-embed-virtual-arch %s -o %tdg2.out
// RUN: %if gpu-intel-dg2 %{ %{run} %tdg2.out %}
// RUN: %{igca} --offload-arch=xe-pvc --no-offload-embed-virtual-arch %s -o %tpvc.out
// RUN: %if arch-intel_gpu_pvc %{ %{run} %tpvc.out %}
// RUN: %{igca} --offload-arch=xe-bmg-g21 --no-offload-embed-virtual-arch %s -o %tbmg.out
// RUN: %if arch-intel_gpu_bmg_g21 %{ %{run} %tbmg.out %}

#include "../Inputs/spec_constants.hpp"

using namespace igca_test;

// Checks the defaults, the defaults set explicitly, and other values with
// Launch, which sets the values for one launch.
template <typename LaunchFn> bool check(sycl::queue &Q, LaunchFn Launch) {
  if (Launch(Q, std::nullopt) != Defaults || Launch(Q, Defaults) != Defaults)
    return false;
  try {
    // Expected to throw: there is no IR to recompile the native code from with
    // the new values.
    Launch(Q, NonDefaults);
    return false;
  } catch (const sycl::exception &) {
  }
  // The failed launch must not break the next one.
  return Launch(Q, std::nullopt) == Defaults;
}

int main() {
  sycl::queue Q;
  return check(Q, launch_spec_const_kernel) &&
                 check(Q, launch_with_kernel_bundle)
             ? 0
             : 1;
}
