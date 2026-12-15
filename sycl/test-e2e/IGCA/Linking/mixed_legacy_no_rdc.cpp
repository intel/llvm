// A non-rdc --offload-arch object and a legacy object (no --offload-arch) in
// one executable: each keeps its own device images, so each kernel must run
// the code from its own object's image.

// REQUIRES: level_zero, aspect-ext_intel_igca
// XFAIL: *
// XFAIL-TRACKER: CMPLRLLVM-78148
// Non-rdc --offload-arch and legacy objects cannot be linked together yet.

// RUN: %{igca} --offload-arch=igca_10 -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} -DSOURCE2 -c %s -o %t2.o
// RUN: %{igca} %t1.o %t2.o -o %t.out
// RUN: %{run} %t.out

#include "../Inputs/igca_common.hpp"

using namespace igca_test;

bool legacy_kernel_ok(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  // obj1's kernel must run the igca_10 code from obj1's image.
  bool OK =
      launch_igca_kernel<class igca_obj_kernel>(Q) == parse_target("igca_10") &&
      legacy_kernel_ok(Q);
  return OK ? 0 : 1;
}
#endif

#ifdef SOURCE2
// obj2's kernels must run legacy code: no IGCA macros, and
// __OFFLOAD_ARCH_INTEL_GENERIC__ defined.
bool legacy_kernel_ok(sycl::queue &Q) {
  if (!(launch_igca_kernel<class legacy_kernel>(Q) == target{}))
    return false;
  int Generic = 0;
  {
    sycl::buffer<int> Buf(&Generic, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task<class legacy_generic_kernel>([=] {
        Acc[0] = 0;
#ifdef __OFFLOAD_ARCH_INTEL_GENERIC__
        Acc[0] = __OFFLOAD_ARCH_INTEL_GENERIC__;
#endif
      });
    });
  }
  return Generic == 1;
}
#endif
