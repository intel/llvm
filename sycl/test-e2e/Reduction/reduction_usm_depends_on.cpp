// REQUIRES: aspect-usm_device_allocations, aspect-usm_shared_allocations
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Checks that a USM reduction does not write its variable before the commands
// it depends on have read it, however the dependency is expressed. Reductions
// that initialize the variable to the identity and reductions that update a
// device USM variable take different paths.

#include <sycl/detail/core.hpp>
#include <sycl/reduction.hpp>
#include <sycl/usm.hpp>

#include <chrono>
#include <iostream>
#include <thread>

using namespace sycl;

constexpr int Init = 42;
constexpr int N = 256;

// Reads the variable late, so that a write that ignores the dependency
// happens first.
void delay() {
  volatile int Delay = 0;
  for (int I = 0; I < 1000000; ++I)
    Delay = Delay + 1;
}

struct Var {
  queue &Q;
  bool Update;
  int *Ptr;
  Var(queue &Q, bool Update)
      : Q(Q), Update(Update),
        Ptr(malloc<int>(1, Q,
                        Update ? usm::alloc::device : usm::alloc::shared)) {
    Q.copy(&Init, Ptr, 1).wait();
  }
  ~Var() { free(Ptr, Q); }

  void reduce(handler &CGH) {
    int *Sum = Ptr;
    auto Kernel = [=](nd_item<1>, auto &Red) { Red += 1; };
    if (Update)
      CGH.parallel_for(nd_range<1>{N, 64}, reduction(Sum, plus<int>()), Kernel);
    else
      CGH.parallel_for(nd_range<1>{N, 64},
                       reduction(Sum, plus<int>(),
                                 property::reduction::initialize_to_identity{}),
                       Kernel);
  }

  int check(const char *Name, int Seen) {
    int Sum = 0;
    Q.copy(Ptr, &Sum, 1).wait();
    int Want = Update ? Init + N : N;
    if (Seen == Init && Sum == Want)
      return 0;
    std::cout << Name << (Update ? " (update)" : " (initialize)") << ": read "
              << Seen << " (expected " << Init << "), sum " << Sum
              << " (expected " << Want << ")\n";
    return 1;
  }
};

// depends_on before or after parallel_for.
int testDependsOn(bool Update, bool Late) {
  queue Q;
  Var V(Q, Update);
  int *Seen = malloc_device<int>(1, Q);
  int *Sum = V.Ptr;
  event Read = Q.single_task([=] {
    delay();
    *Seen = *Sum;
  });
  Q.submit([&](handler &CGH) {
     if (!Late)
       CGH.depends_on(Read);
     V.reduce(CGH);
     if (Late)
       CGH.depends_on(Read);
   }).wait();
  int SeenHost = 0;
  Q.copy(Seen, &SeenHost, 1).wait();
  free(Seen, Q);
  return V.check(Late ? "depends_on after parallel_for" : "depends_on",
                 SeenHost);
}

// The previous command in an in-order queue is a host task, which needs a
// shared variable.
int testInOrderHostTask() {
  queue Q{property::queue::in_order{}};
  Var V(Q, false);
  int *Sum = V.Ptr;
  int Seen = 0;
  Q.submit([&](handler &CGH) {
    CGH.host_task([=, &Seen] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      Seen = *Sum;
    });
  });
  Q.submit([&](handler &CGH) { V.reduce(CGH); }).wait();
  return V.check("in-order host_task", Seen);
}

// The dependency comes from a buffer that both commands access.
int testBuffer(bool Update) {
  queue Q;
  Var V(Q, Update);
  int *Sum = V.Ptr;
  buffer<int> Buf{range<1>{1}};
  Q.submit([&](handler &CGH) {
    accessor Acc{Buf, CGH, write_only};
    CGH.single_task([=] {
      delay();
      Acc[0] = *Sum;
    });
  });
  Q.submit([&](handler &CGH) {
     accessor Acc{Buf, CGH, read_only}; // Orders this after the writer.
     V.reduce(CGH);
   }).wait();
  return V.check("buffer", host_accessor{Buf}[0]);
}

int main() {
  int Errors = 0;
  for (int Iter = 0; Iter < 5; ++Iter) {
    for (bool Update : {false, true})
      Errors += testDependsOn(Update, false) + testDependsOn(Update, true) +
                testBuffer(Update);
    Errors += testInOrderHostTask();
  }
  return Errors;
}
