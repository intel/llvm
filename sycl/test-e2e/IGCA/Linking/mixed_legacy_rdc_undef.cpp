// rdc device code from --offload-arch objects is not linked with rdc device
// code from legacy objects, so a SYCL_EXTERNAL call from one to the other is
// an undefined symbol at link time.

// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10 -fsycl-rdc -DSOURCE1 -c %s -o %t1.o
// RUN: %{igca} -fsycl-rdc -DSOURCE2 -c %s -o %t2.o
// RUN: not %{igca} %t1.o %t2.o -o %t.out 2>&1 | FileCheck %s
// CHECK: {{[Uu]ndefined}}{{.*}}external_add

#include <sycl/detail/core.hpp>

SYCL_EXTERNAL int external_add(int A, int B);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  int Result = 0;
  {
    sycl::buffer<int> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task([=] { Acc[0] = external_add(1, 2); });
    });
  }
  return Result == 3 ? 0 : 1;
}
#endif

#ifdef SOURCE2
SYCL_EXTERNAL int external_add(int A, int B) { return A + B; }
#endif
