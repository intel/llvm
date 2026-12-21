// REQUIRES: aspect-ext_oneapi_device_wait, aspect-ext_oneapi_limited_graph

// RUN: %{build} -o %t.out %threads_lib
// The test needs a host task thread pool of exactly two threads: one for the
// host task that stays blocked, and one for everything else, in order.
// RUN: env SYCL_QUEUE_THREAD_POOL_SIZE=2 %{run} %t.out

// Tests that device::ext_oneapi_wait() and queue::wait() wait for every
// host-task partition of an executable graph, not only for the partition whose
// event is reported to the queue.
//
// The graph has two independent chains, a host task that stays blocked and a
// fast host task that is optionally followed by a kernel:
//   BlockedHostTask
//   FastHostTask [-> Kernel]
// Each host task is a partition of its own, and so is the kernel. The event of
// the last partition stands for the whole execution and the event of
// [BlockedHostTask] is only attached to it. The wait under test is called
// once the last partition is done with the runtime: the kernel has been
// enqueued to the backend, so the execution event is a regular backend event,
// or FastHostTask has finished, so the execution event is a completed host
// event. BlockedHostTask is still running in both cases, and is released only
// after the test has seen whether the wait returned without it.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/properties/all_properties.hpp>
#include <sycl/usm.hpp>

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <thread>

namespace exp_ext = sycl::ext::oneapi::experimental;
using namespace std::chrono_literals;

constexpr size_t N = 16;

// State the blocked host task works with. It is shared, not a local of the
// test function, so that a host task the runtime failed to wait for does not
// end up with dangling references.
struct HostTaskState {
  std::atomic<bool> Release{false};
  std::atomic<int> Finished{0};
};

enum class GraphShape {
  // BlockedHostTask ; FastHostTask -> Kernel
  // The last partition, whose event stands for the execution, is a kernel.
  KernelLast,
  // BlockedHostTask ; FastHostTask
  // The last partition, whose event stands for the execution, is a host task
  // that has already finished.
  HostTaskLast
};

enum class WaitKind {
  Queue,
  Device,
  // queue::wait() after the caller dropped the execution event and the same
  // graph was submitted to another queue. The graph only keeps the events of
  // an execution until the next one.
  QueueAfterResubmit
};

const char *toString(WaitKind Kind) {
  switch (Kind) {
  case WaitKind::Queue:
    return "queue::wait()";
  case WaitKind::Device:
    return "device::ext_oneapi_wait()";
  case WaitKind::QueueAfterResubmit:
    return "queue::wait() after a resubmission to another queue";
  }
  return "";
}

int runTest(GraphShape Shape, bool InOrder, WaitKind Kind) {
  sycl::device Dev;
  sycl::context Ctx{Dev};
  auto MakeQueue = [&] {
    return InOrder ? sycl::queue{Ctx, Dev, sycl::property::queue::in_order{}}
                   : sycl::queue{Ctx, Dev};
  };
  sycl::queue Queue = MakeQueue();
  sycl::queue OtherQueue = MakeQueue();
  // The graph is recorded on an out-of-order queue in both cases: recording on
  // an in-order queue would chain the three nodes.
  sycl::queue RecordQueue{Ctx, Dev};

  auto State = std::make_shared<HostTaskState>();
  int *Data = sycl::malloc_device<int>(N, Queue);

  exp_ext::command_graph Graph{Ctx, Dev};
  Graph.begin_recording(RecordQueue);
  RecordQueue.submit([&](sycl::handler &CGH) {
    CGH.host_task([State] {
      while (!State->Release.load())
        std::this_thread::sleep_for(1ms);
      State->Finished++;
    });
  });
  sycl::event FastHostTask =
      RecordQueue.submit([&](sycl::handler &CGH) { CGH.host_task([] {}); });
  if (Shape == GraphShape::KernelLast)
    RecordQueue.submit([&](sycl::handler &CGH) {
      CGH.depends_on(FastHostTask);
      CGH.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> Id) {
        Data[Id] = static_cast<int>(Id[0]);
      });
    });
  Graph.end_recording(RecordQueue);
  auto ExecGraph = Graph.finalize();

  // The execution event is dropped on purpose.
  Queue.ext_oneapi_graph(ExecGraph);

  // One of the two pool threads is held by BlockedHostTask. The other one runs
  // FastHostTask, enqueues the kernel partition that was waiting for it (if
  // any), and only then picks up this host task. So once it is done,
  // FastHostTask has finished and the kernel partition has reached the backend.
  RecordQueue.submit([](sycl::handler &CGH) { CGH.host_task([] {}); }).wait();

  int Executions = 1;
  if (Kind == WaitKind::QueueAfterResubmit) {
    OtherQueue.ext_oneapi_graph(ExecGraph);
    Executions = 2;
  }

  std::atomic<bool> WaitReturned{false};
  std::thread Waiter([&] {
    if (Kind == WaitKind::Device)
      Dev.ext_oneapi_wait();
    else
      Queue.wait();
    WaitReturned.store(true);
  });

  // A wait that does not account for BlockedHostTask returns right away. Give
  // it plenty of time to do so; the host task stays blocked meanwhile.
  const auto Deadline = std::chrono::steady_clock::now() + 1s;
  while (!WaitReturned.load() && std::chrono::steady_clock::now() < Deadline)
    std::this_thread::sleep_for(1ms);
  const bool ReturnedEarly = WaitReturned.load();

  State->Release.store(true);
  Waiter.join();
  // Do not rely on the waits under test for the cleanup.
  while (State->Finished.load() != Executions)
    std::this_thread::sleep_for(1ms);
  Queue.wait();
  OtherQueue.wait();
  sycl::free(Data, Queue);

  if (ReturnedEarly)
    std::cout << toString(Kind) << " returned while a host task of a graph "
              << "submitted to an " << (InOrder ? "in-order" : "out-of-order")
              << " queue was still running ("
              << (Shape == GraphShape::KernelLast ? "kernel" : "host task")
              << " as the last partition)" << std::endl;
  return ReturnedEarly ? 1 : 0;
}

int main() {
  int Failures = 0;
  for (GraphShape Shape : {GraphShape::KernelLast, GraphShape::HostTaskLast})
    for (bool InOrder : {false, true})
      for (WaitKind Kind :
           {WaitKind::Queue, WaitKind::Device, WaitKind::QueueAfterResubmit})
        Failures += runTest(Shape, InOrder, Kind);
  return Failures;
}
