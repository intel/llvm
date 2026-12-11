// Specialization constants are lowered natively for IGCA targets. Their values
// are set when the module is created, so a kernel sees the value set by the
// host instead of the default.
//
// Only a single IGCA target kept as SPIR-V is tested here. The device images of
// IGCA targets compiled ahead of time and of several IGCA targets combined with
// ocloc concat are native modules, for which the values are not applied yet.
// Those are tested in spec_constants_native.cpp, which is expected to fail.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target

// RUN: %{igca} --offload-arch=igca_20ca %s -o %t-spirv.out
// RUN: %{run} %t-spirv.out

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
