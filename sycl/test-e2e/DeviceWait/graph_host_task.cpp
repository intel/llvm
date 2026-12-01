// REQUIRES: aspect-ext_oneapi_device_wait, aspect-ext_oneapi_limited_graph

// RUN: %{build} -o %t.out
// The two host tasks of the graph have to run concurrently, which the default
// host task thread pool of one thread does not allow.
// RUN: env SYCL_QUEUE_THREAD_POOL_SIZE=2 %{run} %t.out

// Tests that device::ext_oneapi_wait() and queue::wait() wait for every
// host-task partition of an executable graph, not only for the partition whose
// event is reported to the queue.
//
// The graph has two independent chains:
//   SlowHostTask
//   FastHostTask -> Kernel
// which makes three partitions: [SlowHostTask], [FastHostTask], [Kernel]. The
// event of the last one, [Kernel], stands for the whole execution and the
// event of [SlowHostTask] is only attached to it. The test calls wait once
// the kernel partition has completed on the backend, so the execution event
// is a finished backend event by then, while SlowHostTask is still running.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/properties/all_properties.hpp>
#include <sycl/usm.hpp>

#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

namespace exp_ext = sycl::ext::oneapi::experimental;
using namespace std::chrono_literals;

constexpr size_t N = 16;

int runTest(bool InOrder, bool DeviceWait) {
  sycl::device Dev;
  sycl::context Ctx{Dev};
  sycl::queue Queue =
      InOrder ? sycl::queue{Ctx, Dev, sycl::property::queue::in_order{}}
              : sycl::queue{Ctx, Dev};
  // The graph is recorded on an out-of-order queue in both cases: recording on
  // an in-order queue would chain the three nodes.
  sycl::queue RecordQueue{Ctx, Dev};

  std::atomic<bool> KernelPartitionDone{false};
  std::atomic<bool> SlowHostTaskDone{false};
  int *Data = sycl::malloc_device<int>(N, Queue);

  exp_ext::command_graph Graph{Ctx, Dev};
  Graph.begin_recording(RecordQueue);
  RecordQueue.submit([&](sycl::handler &CGH) {
    CGH.host_task([&] {
      // Keep running until the kernel partition is done, and then long enough
      // for the wait call under test to be made.
      while (!KernelPartitionDone.load())
        std::this_thread::sleep_for(1ms);
      std::this_thread::sleep_for(1s);
      SlowHostTaskDone.store(true);
    });
  });
  sycl::event FastHostTask =
      RecordQueue.submit([&](sycl::handler &CGH) { CGH.host_task([] {}); });
  RecordQueue.submit([&](sycl::handler &CGH) {
    CGH.depends_on(FastHostTask);
    CGH.parallel_for(sycl::range<1>{N}, [=](sycl::id<1> Id) {
      Data[Id] = static_cast<int>(Id[0]);
    });
  });
  Graph.end_recording(RecordQueue);
  auto ExecGraph = Graph.finalize();

  sycl::event ExecEvent = Queue.ext_oneapi_graph(ExecGraph);

  // The execution status is the one of the kernel partition alone; it does not
  // account for the attached host-task partition.
  bool KernelCompleted = false;
  const auto Deadline = std::chrono::steady_clock::now() + 30s;
  while (!KernelCompleted && std::chrono::steady_clock::now() < Deadline) {
    KernelCompleted =
        ExecEvent.get_info<sycl::info::event::command_execution_status>() ==
        sycl::info::event_command_status::complete;
    if (!KernelCompleted)
      std::this_thread::sleep_for(1ms);
  }
  KernelPartitionDone.store(true);

  if (DeviceWait)
    Dev.ext_oneapi_wait();
  else
    Queue.wait();
  const bool Done = SlowHostTaskDone.load();

  const char *QueueKind = InOrder ? "in-order" : "out-of-order";
  if (!KernelCompleted)
    std::cout << "The kernel partition of a graph submitted to an " << QueueKind
              << " queue did not complete in time" << std::endl;
  if (!Done) {
    std::cout << (DeviceWait ? "device::ext_oneapi_wait()" : "queue::wait()")
              << " returned while a host task of a graph submitted to an "
              << QueueKind << " queue was still running" << std::endl;
    // The host task references locals of this function.
    while (!SlowHostTaskDone.load())
      std::this_thread::sleep_for(10ms);
  }
  Queue.wait();
  sycl::free(Data, Queue);
  return (Done && KernelCompleted) ? 0 : 1;
}

int main() {
  int Failures = 0;
  for (bool InOrder : {false, true})
    for (bool DeviceWait : {false, true})
      Failures += runTest(InOrder, DeviceWait);
  return Failures;
}
