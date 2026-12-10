// AOT build with --no-offload-embed-virtual-arch: the binary holds only native
// code, so it runs only on the device it was built for, and there is no IR to
// recompile from. The default specialization constant values work, and
// setting other values makes the launch throw. Each binary runs only on its
// own kind of device.

// REQUIRES: level_zero, ocloc
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: The driver (NEO) does not apply the specialization constant values to
// native modules yet (see Link/spec_constants_native.cpp). Once it does,
// setting other values must work here too instead of throwing.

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

int main() {
  sycl::queue Q;
  spec_values Default = launch_spec_const_kernel(Q, false);
  if (Default.i != 1 || Default.f != 2.5f)
    return 1;
  try {
    launch_spec_const_kernel(Q, true);
  } catch (const sycl::exception &) {
    // TODO: check the error code once the runtime settles it.
    return 0;
  }
  // Not reached: launching with non-default values must throw, since there is
  // no IR to recompile the native code from.
  return 1;
}
