// Several Intel GPUs in --offload-arch can map to the same IGCA target, e.g.
// xe-pvc and xe-pvc-vg to igca_20ca, or xe-mtl-u and xe-mtl-h to igca_30r. The
// device code is linked once for that IGCA target and compiled for all of its
// GPUs together, whatever their order, and combined with the device images of
// the other IGCA targets.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=xe-pvc,xe-pvc-vg %s -o %t-pvc.out
// RUN: %{run} %t-pvc.out
// RUN: %{igca} --offload-arch=xe-pvc-vg,xe-pvc %s -o %t-pvc-reversed.out
// RUN: %{run} %t-pvc-reversed.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u,xe-mtl-h %s -o %t-mtl.out
// RUN: %{run} %t-mtl.out

// The same GPU can be given twice, by name and by IP version. The device code
// is then compiled for it twice, as ocloc gets -device pvc,12.60.7: the Intel
// GPUs of an IGCA target are not canonicalized and deduplicated yet. The binary
// still runs, it is only bigger and slower to build than it has to be.
// RUN: %{igca} --offload-arch=xe-pvc,xe_12.60.7 %s -o %t-twice.out
// RUN: %{run} %t-twice.out

// An IGCA target can be given along with one of its GPUs. The device code is
// compiled for the GPU and also keeps the SPIR-V for the IGCA target.
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_20ca %s -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

#include "Inputs/link_common.hpp"

int main() {
  sycl::queue Q;
  return igca_link_test::run_and_check<class same_target_kernel>(
             Q, [] { return 5; }, 5)
             ? 0
             : 1;
}
