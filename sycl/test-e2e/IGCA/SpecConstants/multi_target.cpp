// Several IGCA targets in one binary share the specialization constant IDs:
// the values set by the host must reach whichever target Level Zero picks.
// The list includes igca_10, so the kernel runs on every IGCA device; which
// target is picked is checked in MultiTarget/selection.cpp.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: Several IGCA targets are combined with ocloc concat into a native
// module, and the driver (NEO) does not apply the specialization constant
// values to native modules yet, so the kernel sees the defaults. Have NEO apply
// them (see Link/spec_constants_native.cpp).

// RUN: %{igca} --offload-arch=igca_10,igca_20ca,igca_40r %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/spec_constants.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_spec_constants(Q);
}
