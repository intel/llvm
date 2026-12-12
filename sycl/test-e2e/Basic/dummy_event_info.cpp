// REQUIRES: aspect-queue_profiling
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

#include <sycl/detail/core.hpp>

#include <sycl/properties/queue_properties.hpp>
#include <sycl/usm.hpp>

#include <cassert>
#include <cstdint>

using namespace sycl;

// Check that events returned by zero-size USM operations can be waited on and
// support information and profiling queries, and that on an in-order queue
// such an event does not complete ahead of earlier work.

void checkEvent(event E) {
  E.wait();
  assert(E.get_info<info::event::command_execution_status>() ==
         info::event_command_status::complete);
  // Submit time is a host-side estimate and may be slightly ahead of the
  // device start time, so only check that it can be queried.
  (void)E.get_profiling_info<info::event_profiling::command_submit>();
  uint64_t StartTime =
      E.get_profiling_info<info::event_profiling::command_start>();
  uint64_t EndTime = E.get_profiling_info<info::event_profiling::command_end>();
  assert(StartTime <= EndTime);
}

void checkZeroSizeOps(queue &Q) {
  int *Ptr = malloc_device<int>(1, Q);
  int Pattern = 42;

  checkEvent(Q.memcpy(nullptr, nullptr, 0));
  checkEvent(Q.memcpy(Ptr, Ptr, 0));
  checkEvent(Q.copy(Ptr, Ptr, 0));
  checkEvent(Q.memset(Ptr, 0, 0));
  checkEvent(Q.fill(Ptr, Pattern, 0));

  free(Ptr, Q);
}

// The zero-size operation is submitted without explicit dependencies, so on an
// in-order queue its completion must still imply completion of the preceding
// kernel.
void checkInOrderCompletion(queue &Q) {
  constexpr size_t N = 1024;
  constexpr int Iters = 100000;
  int *Data = malloc_device<int>(N, Q);

  for (int Rep = 0; Rep < 10; ++Rep) {
    event KernelEvent = Q.parallel_for(range<1>{N}, [=](id<1> I) {
      int Acc = static_cast<int>(I[0]);
      for (int J = 0; J < Iters; ++J)
        Acc = Acc * 1103515245 + 12345;
      Data[I] = Acc;
    });
    event ZeroSizeEvent = Q.memcpy(Data, Data, 0);

    // Query the zero-size event first: if it has completed, the kernel must
    // already have completed too.
    bool ZeroSizeDone =
        ZeroSizeEvent.get_info<info::event::command_execution_status>() ==
        info::event_command_status::complete;
    bool KernelDone =
        KernelEvent.get_info<info::event::command_execution_status>() ==
        info::event_command_status::complete;
    assert((!ZeroSizeDone || KernelDone) &&
           "zero-size operation completed before preceding kernel");

    checkEvent(ZeroSizeEvent);
    assert(KernelEvent.get_info<info::event::command_execution_status>() ==
           info::event_command_status::complete);
  }

  free(Data, Q);
}

int main() {
  queue Q{{property::queue::enable_profiling()}};
  queue InOrderQ{
      {property::queue::enable_profiling(), property::queue::in_order()}};

  checkZeroSizeOps(Q);
  checkZeroSizeOps(InOrderQ);
  checkInOrderCompletion(InOrderQ);
  return 0;
}
