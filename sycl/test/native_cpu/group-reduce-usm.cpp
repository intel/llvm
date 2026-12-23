// REQUIRES: native_cpu_ock
// RUN: %clangxx -fsycl -fsycl-targets=native_cpu %s -o %t
// RUN: env ONEAPI_DEVICE_SELECTOR="native_cpu:cpu" %t

// Work-group reductions in kernels with no values live across the barrier
// crashed the compiler, and reductions over a local ID gave wrong results.
// They need separate kernels: one result would be live across the other's
// barrier.

#include <cassert>
#include <sycl/sycl.hpp>

using namespace sycl;

int main() {
  queue q;
  int *P = malloc_shared<int>(2, q);
  q.parallel_for(nd_range<1>{7, 7}, [=](nd_item<1> It) {
     int V = reduce_over_group(It.get_group(), 1, plus<>());
     if (It.get_local_linear_id() == 0)
       P[0] = V;
   }).wait();
  q.parallel_for(nd_range<1>{7, 7}, [=](nd_item<1> It) {
     P[1] =
         reduce_over_group(It.get_group(), (int)It.get_local_id(0), plus<>());
   }).wait();
  assert(P[0] == 7 && P[1] == 21);
  free(P, q);
}
