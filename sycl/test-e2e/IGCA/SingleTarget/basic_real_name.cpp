// Builds for real device names (AOT). The driver infers the IGCA target from
// the name (e.g. xe-pvc -> igca_20ca), and each RUN line passes that target as
// IGCA_TARGET. The binary holds native code for the named device plus the IR
// for its target, so it must run and report that target on every device
// compatible with that target, and must not run on any other device.
// The names cover the plain device names, a numeric IP version (xe_12.60.7 is
// xe-pvc; the driver checks only its first two parts), compatibility names
// for a device family (xe-bmg, xe-mtl), an exact target other than xe-pvc's
// (xe-arl-h) and the device with a Core-only target (xe-cri).
// The name to target mapping comes from
// llvm/TargetParser/IntelGPUTargetParser.def.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=xe-tgl -DIGCA_TARGET='"igca_10r"' %s -o %ttgl.out
// RUN: %{run} %ttgl.out
// RUN: %{igca} --offload-arch=xe-dg2 -DIGCA_TARGET='"igca_15ra"' %s -o %tdg2.out
// RUN: %{run} %tdg2.out
// RUN: %{igca} --offload-arch=xe-pvc -DIGCA_TARGET='"igca_20ca"' %s -o %tpvc.out
// RUN: %{run} %tpvc.out
// RUN: %{igca} --offload-arch=xe_12.60.7 -DIGCA_TARGET='"igca_20ca"' %s -o %tpvcip.out
// RUN: %{run} %tpvcip.out
// RUN: %{igca} --offload-arch=xe-mtl -DIGCA_TARGET='"igca_30r"' %s -o %tmtl.out
// RUN: %{run} %tmtl.out
// RUN: %{igca} --offload-arch=xe-arl-h -DIGCA_TARGET='"igca_35ra"' %s -o %tarlh.out
// RUN: %{run} %tarlh.out
// RUN: %{igca} --offload-arch=xe-bmg-g21 -DIGCA_TARGET='"igca_40r"' %s -o %tbmg21.out
// RUN: %{run} %tbmg21.out
// RUN: %{igca} --offload-arch=xe-bmg -DIGCA_TARGET='"igca_40r"' %s -o %tbmg.out
// RUN: %{run} %tbmg.out
// RUN: %{igca} --offload-arch=xe-cri -DIGCA_TARGET='"igca_60"' %s -o %tcri.out
// RUN: %{run} %tcri.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_target(Q);
}
