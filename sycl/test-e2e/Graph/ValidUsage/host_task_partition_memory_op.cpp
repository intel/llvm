// RUN: %{build} -o %t.out
// The test needs the host tasks to run one after another, in submission order.
// RUN: env SYCL_QUEUE_THREAD_POOL_SIZE=1 %{run} %t.out

// Tests that a queue memory shortcut that depends on the event of an
// executable graph execution is ordered behind every partition of the graph,
// including a device partition that is not the one the event was created for.
//
// The graph is:
//   HostTaskA -> SlowKernel
//   HostTaskB
// which makes three partitions: [HostTaskA], [SlowKernel], [HostTaskB]. The
// execution event is the event of the last one, [HostTaskB], and the event of
// [SlowKernel] is only attached to it. The copy is submitted once HostTaskB
// has finished and SlowKernel has been enqueued to the backend, so the
// execution event is a completed host event, and the copy is passed to the
// backend directly. It is submitted to another queue, so the dependency on
// the execution event is the only thing that orders it behind SlowKernel.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/usm.hpp>

#include <iostream>
#include <vector>

namespace exp_ext = sycl::ext::oneapi::experimental;

constexpr size_t N = 256;
// Long enough for the copy to be submitted while the kernel is running.
constexpr unsigned Iterations = 4000000;

int main() {
  sycl::device Dev;
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};
  sycl::queue OtherQueue{Ctx, Dev};

  int *Data = sycl::malloc_device<int>(N, Queue);
  Queue.fill(Data, 0, N).wait();

  exp_ext::command_graph Graph{Ctx, Dev};
  Graph.begin_recording(Queue);
  sycl::event HostTaskA =
      Queue.submit([&](sycl::handler &CGH) { CGH.host_task([] {}); });
  Queue.submit([&](sycl::handler &CGH) {
    CGH.depends_on(HostTaskA);
    CGH.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> Id) {
      unsigned X = static_cast<unsigned>(Id[0]) + 1;
      for (unsigned I = 0; I < Iterations; ++I)
        X = X * 1664525u + 1013904223u;
      // Never 0, the value the memory is filled with.
      Data[Id] = static_cast<int>(X | 1u);
    });
  });
  Queue.submit([&](sycl::handler &CGH) { CGH.host_task([] {}); });
  Graph.end_recording(Queue);
  auto ExecGraph = Graph.finalize();

  sycl::event ExecEvent = Queue.ext_oneapi_graph(ExecGraph);

  // The only pool thread runs HostTaskA, enqueues SlowKernel, runs HostTaskB,
  // and only then picks up this host task.
  OtherQueue.submit([](sycl::handler &CGH) { CGH.host_task([] {}); }).wait();

  std::vector<int> Result(N, 0);
  OtherQueue.memcpy(Result.data(), Data, N * sizeof(int), ExecEvent).wait();

  size_t Stale = 0;
  for (int Value : Result)
    Stale += Value == 0;

  ExecEvent.wait();
  sycl::free(Data, Queue);

  if (Stale != 0)
    std::cout << "The copy ran before the kernel partition of the graph had "
              << "finished: " << Stale << " of " << N
              << " elements were not written yet" << std::endl;
  return Stale != 0;
}
