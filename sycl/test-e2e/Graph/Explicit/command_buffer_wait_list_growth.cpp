// RUN: %{build} -o %t.out
// Force the L0 wait-event command-buffer path (the one that accumulated
// wait-list events across submissions before the fix).
// RUN: env UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH=0 %{run} %t.out

// REQUIRES: level_zero
// REQUIRES: aspect-usm_device_allocations
// The accumulation bug lived in the L0 v1 wait-event enqueue path.
// UNSUPPORTED: level_zero_v2_adapter
// UNSUPPORTED-INTENDED: V1-only; wait-list growth was in the v1 wait-event
// command-buffer enqueue path (see 55aecd766607).

// Regression for https://github.com/intel/llvm/pull/23917:
// Every urEnqueueCommandBufferExp() with a wait list on the L0 wait-event
// path appended dependencies to the command-buffer's WaitEvent WaitList.
// The dependency barrier therefore waited on events from all previous
// submissions of that command-buffer as well. After about 13000 submissions
// the barrier no longer fit in the driver's command stream (LinearStream
// abort).
//
// This is the SYCL equivalent of
// unified-runtime/test/adapters/level_zero/command_buffer_wait_list.cpp:
// one finalized graph is resubmitted many times, each time depending on an
// event from another queue. Completing without abort is the pass condition;
// the fill result is checked as a sanity check.
//
// E2E cannot inspect zeCommandListAppendBarrier's numWaitEvents the way the
// UR adapter test does, so the accumulated wait-event count is pushed past
// the overflow threshold instead.

#include "../graph_common.hpp"

int main() {
  queue GraphQueue;
  queue DepQueue{GraphQueue.get_context(), GraphQueue.get_device()};

  constexpr size_t AllocSize = 1024;
  constexpr int Pattern = 42;
  // The barrier's wait list grew by the size of each submission's wait list,
  // and duplicate events are not filtered, so one event repeated
  // DepsPerSubmission times passes the ~13000-event LinearStream overflow in
  // far fewer submissions (300 * 64 = 19200 events).
  constexpr size_t DepsPerSubmission = 64;
  constexpr size_t NumSubmissions = 300;

  int *Ptr = malloc_device<int>(AllocSize, GraphQueue);
  GraphQueue.fill(Ptr, int{0}, AllocSize).wait();

  exp_ext::command_graph Graph{GraphQueue.get_context(),
                               GraphQueue.get_device()};
  Graph.add([&](handler &CGH) {
    CGH.parallel_for(range<1>(AllocSize), [=](id<1> I) { Ptr[I] = Pattern; });
  });
  auto GraphExec = Graph.finalize();

  for (size_t I = 0; I < NumSubmissions; ++I) {
    // Cross-queue dependency so each graph enqueue carries a non-empty wait
    // list into urEnqueueCommandBufferExp (same pattern as the UR CTS).
    event Dep = DepQueue.ext_oneapi_submit_barrier();
    std::vector<event> Deps(DepsPerSubmission, Dep);
    GraphQueue.submit([&](handler &CGH) {
      CGH.depends_on(Deps);
      CGH.ext_oneapi_graph(GraphExec);
    });
  }

  GraphQueue.wait_and_throw();
  DepQueue.wait_and_throw();

  std::vector<int> Host(AllocSize, 0);
  GraphQueue.copy(Ptr, Host.data(), AllocSize).wait();
  free(Ptr, GraphQueue);

  for (size_t I = 0; I < AllocSize; ++I)
    assert(check_value(I, Pattern, Host[I], "Ptr"));

  return 0;
}
