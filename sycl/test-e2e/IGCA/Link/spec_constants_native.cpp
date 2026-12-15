// Specialization constants of IGCA targets are lowered natively, and the
// device images of IGCA targets compiled ahead of time and of several IGCA
// targets combined with ocloc concat are native modules. The SYCL runtime sets
// the values and Level Zero passes them in ze_module_desc_t::pConstants when it
// creates the module, but the driver only applies them to SPIR-V modules. This
// holds even when the driver picks a SPIR-V sub-module of an ocloc concat fat
// binary, so the kernels see the default value. The fix is either emulated
// specialization constants for the IGCA images that become native modules,
// like for spir64_gen, or driver support for the values in native modules.
// See spec_constants.cpp for the case that works.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target
// XFAIL: *
// XFAIL-TRACKER: NEO-20218
// Specialization constants are not applied to native modules.

// TODO: Have the driver (NEO) apply the specialization constant values of
// ze_module_desc_t::pConstants to native modules, both to the ones built from
// several SPIR-V modules with ocloc concat and to the ones compiled ahead of
// time, and remove the XFAIL.

// RUN: %{igca} --offload-arch=xe-pvc %s -o %t-aot.out
// RUN: %{run} %t-aot.out
// RUN: %{igca} --offload-arch=xe-pvc,xe-mtl-u %s -o %t-multi.out
// RUN: %{run} %t-multi.out
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=igca_20ca,igca_30r %s -o %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-multi-spirv.out %}
// RUN: %if ocloc-concat-spirv %{ %{igca} --offload-arch=xe-pvc,igca_10 %s -o %t-mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t-mixed.out %}

#include <sycl/detail/core.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/specialization_id.hpp>

constexpr sycl::specialization_id<int> SpecConst(1);

int main() {
  sycl::queue Q;
  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.set_specialization_constant<SpecConst>(42);
      CGH.single_task([=](sycl::kernel_handler KH) {
        Acc[0] = KH.get_specialization_constant<SpecConst>();
      });
    });
  }
  return Result == 42 ? 0 : 1;
}
