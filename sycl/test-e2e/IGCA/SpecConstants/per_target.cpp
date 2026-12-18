// One kernel reads different specialization constants for different IGCA
// targets: the compute code reads only FloatId, the igca_10 code only IntId.
// The spec constant property sets are then per target, and the runtime must use
// the ones of the code Level Zero picks. The host sets both constants, so the
// picked code must build although it does not use one of them, and the two
// constants must keep distinct IDs although each target uses only one.
// With xe-pvc, the compute code is native code; set values make Level Zero
// rebuild it from the embedded IR.
// The kernels of spec_constants.hpp read every constant, so the builds split
// per kernel to keep them out of this kernel's modules.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20c -fsycl-device-code-split=per_kernel -DIGCA_TARGETS='"igca_10,igca_20c"' %s -o %t1.out
// RUN: %{run} %t1.out
// RUN: %{igca} --offload-arch=igca_10,xe-pvc -fsycl-device-code-split=per_kernel -DIGCA_TARGETS='"igca_10,igca_20ca"' %s -o %t2.out
// RUN: %{run} %t2.out

#include "../Inputs/igca_common.hpp"
#include "../Inputs/spec_constants.hpp"

using namespace igca_test;

struct result {
  bool compute = false;
  int i = 0;
  float f = 0;
};

result launch(sycl::queue &Q,
              std::optional<spec_values> Values = std::nullopt) {
  result Result;
  {
    sycl::buffer<result> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      if (Values) {
        CGH.set_specialization_constant<IntId>(Values->i);
        CGH.set_specialization_constant<FloatId>(Values->f);
      }
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=](sycl::kernel_handler KH) {
        Acc[0] = result{};
#ifdef __OFFLOAD_ARCH_IGCA_COMPUTE__
        Acc[0].compute = true;
        Acc[0].f = KH.get_specialization_constant<FloatId>();
#else
        Acc[0].i = KH.get_specialization_constant<IntId>();
#endif
      });
    });
  }
  return Result;
}

int main() {
  sycl::queue Q;
  auto DeviceTarget = Q.get_device().get_info<intel_info::device::igca>();
  std::optional<target> Expected = expected_target(IGCA_TARGETS, DeviceTarget);
  bool Compute = Expected && Expected->set == feature_set::compute;
  auto Check = [&](const result &R, const spec_values &Values) {
    if (R.compute != Compute)
      return false;
    return Compute ? R.f == Values.f && R.i == 0 : R.i == Values.i && R.f == 0;
  };
  return Check(launch(Q), Defaults) &&
                 Check(launch(Q, NonDefaults), NonDefaults)
             ? 0
             : 1;
}
