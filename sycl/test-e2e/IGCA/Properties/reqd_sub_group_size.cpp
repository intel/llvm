// The required sub-group size differs per IGCA target: 32 in the igca_20c
// code, 16 in the igca_10 code. The kernel query must report the size of the
// code the device loaded, not of another target in the binary.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20c %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

#include <sycl/kernel_bundle.hpp>
#include <sycl/sub_group.hpp>

using namespace igca_test;

#if defined(__OFFLOAD_ARCH_IGCA__) && __OFFLOAD_ARCH_IGCA__ >= 20
#define SG_SIZE 32
#else
#define SG_SIZE 16
#endif

class sg_kernel;

int main() {
  sycl::queue Q;
  sycl::device Dev = Q.get_device();
  bool Uses20 = can_run_on(parse_target("igca_20c"),
                           Dev.get_info<intel_info::device::igca>());

  Q.parallel_for<sg_kernel>(sycl::nd_range<1>{64, 64},
                            [=](sycl::nd_item<1>)
                                [[sycl::reqd_sub_group_size(SG_SIZE)]] {})
      .wait();

  auto Bundle =
      sycl::get_kernel_bundle<sycl::bundle_state::executable>(Q.get_context());
  sycl::kernel K = Bundle.get_kernel<sg_kernel>();
  uint32_t Size =
      K.get_info<sycl::info::kernel_device_specific::compile_sub_group_size>(
          Dev);
  return Size == (Uses20 ? 32u : 16u) ? 0 : 1;
}
