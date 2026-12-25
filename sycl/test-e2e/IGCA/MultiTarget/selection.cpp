// Builds one source for several virtual IGCA targets at once. Level Zero must
// pick the best target the device can run: the highest number, then the most
// specific suffix ("ca"/"ra" over "c"/"r" over none). If the device can run
// none of them, launching the kernel must fail. check_multiple_targets() works
// out the expected outcome for each device.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20ca,igca_40r -DIGCA_TARGETS='"igca_10,igca_20ca,igca_40r"' %s -o %t1.out
// RUN: %{run} %t1.out
// RUN: %{igca} --offload-arch=igca_10,igca_10r -DIGCA_TARGETS='"igca_10,igca_10r"' %s -o %t2.out
// RUN: %{run} %t2.out
// RUN: %{igca} --offload-arch=igca_15,igca_15r,igca_15ra -DIGCA_TARGETS='"igca_15,igca_15r,igca_15ra"' %s -o %t3.out
// RUN: %{run} %t3.out
// RUN: %{igca} --offload-arch=igca_20,igca_20c,igca_20ca -DIGCA_TARGETS='"igca_20,igca_20c,igca_20ca"' %s -o %t4.out
// RUN: %{run} %t4.out
// RUN: %{igca} --offload-arch=igca_30r,igca_35r,igca_35ra,igca_40r -DIGCA_TARGETS='"igca_30r,igca_35r,igca_35ra,igca_40r"' %s -o %t5.out
// RUN: %{run} %t5.out
// A higher number beats a more specific suffix: render devices from igca_20 up
// must pick igca_20 over igca_10r.
// RUN: %{igca} --offload-arch=igca_10r,igca_20 -DIGCA_TARGETS='"igca_10r,igca_20"' %s -o %t6.out
// RUN: %{run} %t6.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_multiple_targets(Q);
}
