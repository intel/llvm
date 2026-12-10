// Builds for real device names (AOT). The driver infers the IGCA target from
// the name (e.g. xe-pvc -> igca_20ca), and each RUN line passes that target as
// IGCA_TARGET. The binary holds native code for the named device plus the IR
// for its target, so it must run and report that target on every device
// compatible with it, and must not run anywhere else.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// TODO: The driver does not define the IGCA macros yet
// (llvm/llvm-project#227877), so each RUN line defines them by hand for its
// target. Drop the -D flags for the __OFFLOAD_ARCH_IGCA*__ macros once the
// driver defines them.

// RUN: %{igca} --offload-arch=xe-tgl -DIGCA_TARGET='"igca_10r"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=10 -D__OFFLOAD_ARCH_IGCA_RENDER__ \
// RUN:   %s -o %ttgl.out
// RUN: %{run} %ttgl.out
// RUN: %{igca} --offload-arch=xe-dg2 -DIGCA_TARGET='"igca_15ra"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=15 -D__OFFLOAD_ARCH_IGCA_RENDER__ \
// RUN:   -D__OFFLOAD_ARCH_IGCA_RENDER_EXACT__ %s -o %tdg2.out
// RUN: %{run} %tdg2.out
// RUN: %{igca} --offload-arch=xe-pvc -DIGCA_TARGET='"igca_20ca"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=20 -D__OFFLOAD_ARCH_IGCA_COMPUTE__ \
// RUN:   -D__OFFLOAD_ARCH_IGCA_COMPUTE_EXACT__ %s -o %tpvc.out
// RUN: %{run} %tpvc.out
// RUN: %{igca} --offload-arch=xe-bmg-g21 -DIGCA_TARGET='"igca_40r"' \
// RUN:   -D__OFFLOAD_ARCH_IGCA__=40 -D__OFFLOAD_ARCH_IGCA_RENDER__ \
// RUN:   %s -o %tbmg.out
// RUN: %{run} %tbmg.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_target(Q);
}
