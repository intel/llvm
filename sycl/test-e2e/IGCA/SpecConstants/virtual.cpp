// Specialization constants with a virtual IGCA target: the default values and
// the values set by the host reach the kernel. igca_10 runs on every IGCA
// device, so the kernel must run everywhere.

// REQUIRES: level_zero, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10 %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/spec_constants.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_spec_constants(Q);
}
