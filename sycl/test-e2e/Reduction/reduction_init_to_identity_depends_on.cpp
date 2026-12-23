// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Checks that a reduction that initializes its USM variable to the identity
// does not overwrite the variable before the commands it depends on have read
// it.

#include <sycl/detail/core.hpp>
#include <sycl/reduction.hpp>
#include <sycl/usm.hpp>

#include <iostream>

using namespace sycl;

int main() {
  queue Q; // Out-of-order.
  int *Sum = malloc_device<int>(1, Q);
  int *Seen = malloc_device<int>(1, Q);
  int NumErrors = 0;
  for (int Iter = 0; Iter < 10; ++Iter) {
    Q.single_task([=] { *Sum = 42; }).wait();
    // Read the variable late, so that an init that ignores the dependency
    // overwrites it first.
    event Read = Q.single_task([=] {
      volatile int Delay = 0;
      for (int I = 0; I < 1000000; ++I)
        Delay = Delay + 1;
      *Seen = *Sum;
    });
    Q.submit([&](handler &CGH) {
       CGH.depends_on(Read);
       CGH.parallel_for(
           nd_range<1>{256, 64},
           reduction(Sum, plus<int>(),
                     property::reduction::initialize_to_identity{}),
           [=](nd_item<1>, auto &Red) { Red += 1; });
     }).wait();
    int SeenHost = 0, SumHost = 0;
    Q.memcpy(&SeenHost, Seen, sizeof(int)).wait();
    Q.memcpy(&SumHost, Sum, sizeof(int)).wait();
    if (SeenHost != 42 || SumHost != 256) {
      std::cout << "Iteration " << Iter << ": read " << SeenHost
                << " (expected 42), sum " << SumHost << " (expected 256)\n";
      ++NumErrors;
    }
  }
  free(Seen, Q);
  free(Sum, Q);
  return NumErrors;
}
