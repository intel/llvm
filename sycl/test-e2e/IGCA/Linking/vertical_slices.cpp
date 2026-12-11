// rdc objects built for different target sets: obj1 holds kernels K1 and K2
// for igca_10 and igca_20, obj2 holds K3 for igca_10 only. All modules in one
// uber-module must define the same kernels, so the link has to group the
// images into slices: {K1, K2} for both targets and {K3} for igca_10. Each
// kernel must run and report the target its own object was built for.

// REQUIRES: level_zero, ocloc, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10,igca_20 -fsycl-rdc -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} --offload-arch=igca_10 -fsycl-rdc -DSOURCE2 -c %s -o %t2.o
// RUN: %{igca} %t1.o %t2.o -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

using namespace igca_test;

target launch_k3(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  auto DeviceTarget = Q.get_device().get_info<intel_info::device::igca>();
  // obj1 was built for igca_10 and igca_20: K1 and K2 must run the igca_20
  // code where the device supports it, and the igca_10 code otherwise.
  target Obj1Target = can_run_on(parse_target("igca_20"), DeviceTarget)
                          ? parse_target("igca_20")
                          : parse_target("igca_10");
  bool OK = launch_igca_kernel<class k1>(Q) == Obj1Target &&
            launch_igca_kernel<class k2>(Q) == Obj1Target &&
            launch_k3(Q) == parse_target("igca_10");
  return OK ? 0 : 1;
}
#endif

#ifdef SOURCE2
// obj2 was built for igca_10 only.
target launch_k3(sycl::queue &Q) { return launch_igca_kernel<class k3>(Q); }
#endif
