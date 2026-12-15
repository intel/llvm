// Mixes real device names (AOT) with virtual targets in one binary. Each RUN
// line passes the target the driver infers for a device name (e.g. xe-pvc ->
// igca_20ca). On the named device its native code is used; anywhere else the
// best compatible target is picked as usual. The IGCA macros cannot tell
// native code from IR for the same target, so the test checks the target.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,xe-pvc -DIGCA_TARGETS='"igca_10,igca_20ca"' %s -o %t1.out
// RUN: %{run} %t1.out
// RUN: %{igca} --offload-arch=igca_10r,igca_30r,xe-bmg-g21 -DIGCA_TARGETS='"igca_10r,igca_30r,igca_40r"' %s -o %t2.out
// RUN: %{run} %t2.out
// RUN: %{igca} --offload-arch=xe-tgl,xe-dg2,xe-pvc,xe-bmg-g21 -DIGCA_TARGETS='"igca_10r,igca_15ra,igca_20ca,igca_40r"' %s -o %t3.out
// RUN: %{run} %t3.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_multiple_targets(Q);
}
