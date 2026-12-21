// RUN: %{build} -o %t.out %threads_lib
// The test needs a host task thread pool of exactly two threads: one for the
// host task that stays blocked, and one for everything else, in order.
// RUN: env SYCL_QUEUE_THREAD_POOL_SIZE=2 %{run} %t.out

// Tests that a command that depends on the event of an executable graph
// execution, through depends_on or as the next command of an in-order queue,
// does not start before every partition of the graph has finished.
//
// The graph has two independent chains, a host task that stays blocked and a
// fast host task that is optionally followed by a kernel:
//   BlockedHostTask
//   FastHostTask [-> Kernel]
// Each host task is a partition of its own, and so is the kernel. The
// execution event is the event of the last partition, and the event of
// [BlockedHostTask] is only attached to it. The dependent command is
// submitted once the last partition is done with the runtime (the kernel has
// been enqueued to the backend, or FastHostTask has finished), and
// BlockedHostTask is released only after the test has seen whether the
// dependent command started without it.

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

// State the host tasks work with. It is shared, not a local of the test
// function, so that a host task the runtime failed to wait for does not end
// up with dangling references.
struct HostTaskState {
  std::atomic<bool> Release{false};
  std::atomic<bool> BlockedFinished{false};
  std::atomic<bool> DependentStarted{false};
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

enum class DependentKind {
  // On another queue, with depends_on(execution event).
  HostTaskDependsOn,
  KernelDependsOn,
  // Next command on the in-order queue the graph was submitted to.
  HostTaskNextInOrder,
  KernelNextInOrder
};

const char *toString(DependentKind Kind) {
  switch (Kind) {
  case DependentKind::HostTaskDependsOn:
    return "A host task that depends on the graph event";
  case DependentKind::KernelDependsOn:
    return "A kernel that depends on the graph event";
  case DependentKind::HostTaskNextInOrder:
    return "A host task that follows the graph on an in-order queue";
  case DependentKind::KernelNextInOrder:
    return "A kernel that follows the graph on an in-order queue";
  }
  return "";
}

int runTest(GraphShape Shape, DependentKind Kind) {
  const bool NextInOrder = Kind == DependentKind::HostTaskNextInOrder ||
                           Kind == DependentKind::KernelNextInOrder;
  const bool IsHostTask = Kind == DependentKind::HostTaskDependsOn ||
                          Kind == DependentKind::HostTaskNextInOrder;

  sycl::device Dev;
  sycl::context Ctx{Dev};
  sycl::queue Queue =
      NextInOrder ? sycl::queue{Ctx, Dev, sycl::property::queue::in_order{}}
                  : sycl::queue{Ctx, Dev};
  sycl::queue OtherQueue{Ctx, Dev};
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
      State->BlockedFinished.store(true);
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

  sycl::event ExecEvent = Queue.ext_oneapi_graph(ExecGraph);

  // One of the two pool threads is held by BlockedHostTask. The other one runs
  // FastHostTask, enqueues the kernel partition that was waiting for it (if
  // any), and only then picks up this host task. So once it is done,
  // FastHostTask has finished and the kernel partition has reached the backend.
  RecordQueue.submit([](sycl::handler &CGH) { CGH.host_task([] {}); }).wait();

  sycl::queue &DependentQueue = NextInOrder ? Queue : OtherQueue;
  sycl::event Dependent = DependentQueue.submit([&](sycl::handler &CGH) {
    if (!NextInOrder)
      CGH.depends_on(ExecEvent);
    if (IsHostTask)
      CGH.host_task([State] { State->DependentStarted.store(true); });
    else
      CGH.parallel_for(sycl::range<1>{N},
                       [=](sycl::id<1> Id) { Data[Id] = 1; });
  });

  // A dependent command that is not ordered behind BlockedHostTask starts
  // right away. Give it plenty of time to do so; the host task stays blocked
  // meanwhile.
  auto HasStarted = [&] {
    if (IsHostTask)
      return State->DependentStarted.load();
    return Dependent.get_info<sycl::info::event::command_execution_status>() ==
           sycl::info::event_command_status::complete;
  };
  const auto Deadline = std::chrono::steady_clock::now() + 1s;
  while (!HasStarted() && std::chrono::steady_clock::now() < Deadline)
    std::this_thread::sleep_for(1ms);
  const bool StartedEarly = HasStarted();

  State->Release.store(true);
  // Do not rely on the ordering under test for the cleanup.
  while (!State->BlockedFinished.load())
    std::this_thread::sleep_for(1ms);
  Dependent.wait();
  ExecEvent.wait();
  sycl::free(Data, Queue);

  if (StartedEarly)
    std::cout << toString(Kind) << " started while a host task of the graph "
              << "was still running ("
              << (Shape == GraphShape::KernelLast ? "kernel" : "host task")
              << " as the last partition)" << std::endl;
  return StartedEarly ? 1 : 0;
}

int main() {
  int Failures = 0;
  for (GraphShape Shape : {GraphShape::KernelLast, GraphShape::HostTaskLast})
    for (DependentKind Kind :
         {DependentKind::HostTaskDependsOn, DependentKind::KernelDependsOn,
          DependentKind::HostTaskNextInOrder, DependentKind::KernelNextInOrder})
      Failures += runTest(Shape, Kind);
  return Failures;
}
