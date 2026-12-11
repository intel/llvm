// AOT build for real device names with the IR embedded (the default
// --offload-embed-virtual-arch). Non-default specialization constant values
// still work: Level Zero recompiles the native code from the embedded IR.
// igca_10 is in the build so that the kernel runs on every IGCA device.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: The device images are combined with ocloc concat into a native module,
// and the driver (NEO) does not apply the specialization constant values to
// native modules yet, even when it recompiles from the embedded IR, so the
// kernel sees the defaults. Have NEO apply them (see
// Link/spec_constants_native.cpp).

// RUN: %{igca} --offload-arch=igca_10,xe-tgl,xe-dg2,xe-pvc,xe-bmg-g21 %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/spec_constants.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_spec_constants(Q);
}
