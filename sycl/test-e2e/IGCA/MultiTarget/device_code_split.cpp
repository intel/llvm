// With -fsycl-device-code-split=per_kernel, each kernel is built into its own
// module for every target. All kernels must still be found, and each must run
// the code for the same expected target.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20ca,igca_40r -fsycl-device-code-split=per_kernel -DIGCA_TARGETS='"igca_10,igca_20ca,igca_40r"' %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

using namespace igca_test;

int main() {
  sycl::queue Q;
  return check_multiple_targets<class kernel_1>(Q) +
         check_multiple_targets<class kernel_2>(Q) +
         check_multiple_targets<class kernel_3>(Q);
}
