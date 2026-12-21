// REQUIRES: native_cpu_ock
// RUN: %clangxx -fsycl -fsycl-targets=native_cpu %s -o %t
// RUN: env ONEAPI_DEVICE_SELECTOR="native_cpu:cpu" %t

// Regression test: a work-group reduction in a kernel with no other values
// live across the barrier crashed WorkItemLoopsPass (no barrier struct, so no
// work-item count to loop over), and a reduction over a local-ID-derived value
// was rematerialized outside the work-item loops, giving wrong results.

#include <sycl/sycl.hpp>

using namespace sycl;

int main() {
  queue q;
  int *P = malloc_shared<int>(2, q);
  q.parallel_for(nd_range<1>{7, 7}, [=](nd_item<1> It) {
     int V =
         reduce_over_group(It.get_group(), (int)It.get_local_id(0), plus<>());
     if (It.get_local_linear_id() == 0)
       P[0] = V;
   }).wait();
  q.parallel_for(nd_range<1>{7, 7}, [=](nd_item<1> It) {
     int V = reduce_over_group(It.get_group(), 1, plus<>());
     if (It.get_local_linear_id() == 0)
       P[1] = V;
   }).wait();
  int Res0 = P[0], Res1 = P[1];
  free(P, q);
  if (Res0 != 21 || Res1 != 7) {
    std::cout << "FAILED: " << Res0 << " " << Res1 << "\n";
    return 1;
  }
  return 0;
}
