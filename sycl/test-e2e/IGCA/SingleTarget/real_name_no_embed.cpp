// Builds for real device names (AOT) with --no-offload-embed-virtual-arch: the
// binary holds only native code for the named device and no IR to recompile
// from, so it must run only on that device, and must not run on any other
// device, even one with the same IGCA target (e.g. xe-bmg-g21 and xe-lnl-m are
// both igca_40r). Every binary runs on every device; the second argument says
// whether the binary was built for this device, from its lit features.
// The name to target mapping comes from
// llvm/TargetParser/IntelGPUTargetParser.def.

// REQUIRES: level_zero, ocloc
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=xe-tgl --no-offload-embed-virtual-arch -DIGCA_TARGET='"igca_10r"' %s -o %ttgl.out
// RUN: %{run} %ttgl.out %if arch-intel_gpu_tgllp %{ 1 %} %else %{ 0 %}
// RUN: %{igca} --offload-arch=xe-dg2 --no-offload-embed-virtual-arch -DIGCA_TARGET='"igca_15ra"' %s -o %tdg2.out
// RUN: %{run} %tdg2.out %if gpu-intel-dg2 %{ 1 %} %else %{ 0 %}
// RUN: %{igca} --offload-arch=xe-pvc --no-offload-embed-virtual-arch -DIGCA_TARGET='"igca_20ca"' %s -o %tpvc.out
// RUN: %{run} %tpvc.out %if arch-intel_gpu_pvc %{ 1 %} %else %{ 0 %}
// RUN: %{igca} --offload-arch=xe-pvc-vg --no-offload-embed-virtual-arch -DIGCA_TARGET='"igca_20ca"' %s -o %tpvcvg.out
// RUN: %{run} %tpvcvg.out %if arch-intel_gpu_pvc_vg %{ 1 %} %else %{ 0 %}
// RUN: %{igca} --offload-arch=xe-bmg-g21 --no-offload-embed-virtual-arch -DIGCA_TARGET='"igca_40r"' %s -o %tbmg21.out
// RUN: %{run} %tbmg21.out %if arch-intel_gpu_bmg_g21 %{ 1 %} %else %{ 0 %}

#include "../Inputs/igca_common.hpp"

#include <string_view>

using namespace igca_test;

int main(int Argc, char *Argv[]) {
  bool BuiltForThisDevice = Argc > 1 && std::string_view(Argv[1]) == "1";
  constexpr target KernelTarget = parse_target(IGCA_TARGET);

  sycl::queue Q;
  try {
    target ReportedTarget = launch_igca_kernel(Q);
    return BuiltForThisDevice && ReportedTarget == KernelTarget ? 0 : 1;
  } catch (const sycl::exception &) {
    return BuiltForThisDevice ? 1 : 0;
  }
}
