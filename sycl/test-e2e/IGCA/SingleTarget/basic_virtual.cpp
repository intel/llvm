// Builds the same kernel for one virtual IGCA target at a time and checks
// that each binary either runs the image for that target (when the device is
// compatible with it) or fails to launch (when it is not). The same RUN lines
// cover every device: check_target() works out which outcome to expect.
// The igca_10 build must run on every IGCA device, including newer ones: this
// is the portability promise of IGCA.

// REQUIRES: level_zero, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: The driver does not define the IGCA macros yet
// (llvm/llvm-project#227877), so each RUN line defines them by hand for its
// target. Drop the -D flags for the __OFFLOAD_ARCH_IGCA*__ macros once the
// driver defines them.

// RUN: %{igca} --offload-arch=igca_10 -DIGCA_TARGET='"igca_10"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=10 %s -o %t10.out
// RUN: %{run} %t10.out
// RUN: %{igca} --offload-arch=igca_10r -DIGCA_TARGET='"igca_10r"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=10 -D__OFFLOAD_ARCH_IGCA_RENDER__ \
// RUN:   %s -o %t10r.out
// RUN: %{run} %t10r.out
// RUN: %{igca} --offload-arch=igca_20c -DIGCA_TARGET='"igca_20c"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=20 -D__OFFLOAD_ARCH_IGCA_COMPUTE__ \
// RUN:   %s -o %t20c.out
// RUN: %{run} %t20c.out
// RUN: %{igca} --offload-arch=igca_20ca -DIGCA_TARGET='"igca_20ca"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=20 -D__OFFLOAD_ARCH_IGCA_COMPUTE__ \
// RUN:   -D__OFFLOAD_ARCH_IGCA_COMPUTE_EXACT__ %s -o %t20ca.out
// RUN: %{run} %t20ca.out
// RUN: %{igca} --offload-arch=igca_40r -DIGCA_TARGET='"igca_40r"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=40 -D__OFFLOAD_ARCH_IGCA_RENDER__ \
// RUN:   %s -o %t40r.out
// RUN: %{run} %t40r.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_target(Q);
}
