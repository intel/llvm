// Specialization constants set on a kernel bundle: the input bundle of an
// --offload-arch kernel reports native specialization constants (the runtime
// passes them to Level Zero for every Intel GPU), and both the default values
// and the values set on the bundle reach whichever code Level Zero picks.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10 %s -o %t1.out
// RUN: %{run} %t1.out
// RUN: %{igca} --offload-arch=igca_10,igca_20ca,igca_40r %s -o %t2.out
// RUN: %{run} %t2.out
// RUN: %{igca} --offload-arch=igca_10,xe-tgl,xe-dg2,xe-pvc,xe-bmg-g21 %s -o %t3.out
// RUN: %{run} %t3.out

#include "../Inputs/spec_constants.hpp"

using namespace igca_test;

int main() {
  sycl::queue Q;
  auto Input = get_input_bundle(Q);
  if (!Input.contains_specialization_constants() ||
      !Input.native_specialization_constant() ||
      !Input.has_specialization_constant<IntId>() ||
      !Input.has_specialization_constant<FloatId>() ||
      !Input.has_specialization_constant<StructId>())
    return 1;
  return launch_with_kernel_bundle(Q) == Defaults &&
                 launch_with_kernel_bundle(Q, NonDefaults) == NonDefaults
             ? 0
             : 1;
}
