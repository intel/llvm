// A device_global is used only in the igca_20 and newer code. Built for
// igca_10 and igca_20c, the compute device (PVC) runs the igca_20c code. The
// host copies to and from the device_global around a kernel that updates it;
// the runtime finds the variable through the device globals property of the
// code it loaded, so the copies only work if it reads the igca_20c code's
// property. Devices that run the igca_10 code have nothing to check.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20c %s -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

#include <sycl/ext/oneapi/device_global/device_global.hpp>

using namespace igca_test;

sycl::ext::oneapi::experimental::device_global<int> DG;

int main() {
  sycl::queue Q;
  if (!can_run_on(parse_target("igca_20c"),
                  Q.get_device().get_info<intel_info::device::igca>()))
    return 0;

  int Init = 5;
  Q.memcpy(DG, &Init).wait();
  Q.single_task([=] {
#if defined(__OFFLOAD_ARCH_IGCA__) && __OFFLOAD_ARCH_IGCA__ >= 20
     DG += 2;
#endif
   }).wait();
  int Result = 0;
  Q.memcpy(&Result, DG).wait();
  return Result == 7 ? 0 : 1;
}
