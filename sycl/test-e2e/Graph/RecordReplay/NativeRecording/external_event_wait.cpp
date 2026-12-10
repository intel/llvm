// REQUIRES: level_zero_v2_adapter && (arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_cri)
// REQUIRES: aspect-usm_host_allocations
// REQUIRES-INTEL-DRIVER: lin: 40928

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out
// Extra run to check for leaks in Level Zero using UR_L0_LEAKS_DEBUG
// RUN: %if level_zero %{%{l0_leak_check} %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not=%{leak_check_not} %}

// Tests that a graph_external wait recorded in a native graph honors the
// signal it binds to on replay. The graph adds an operand that a producer
// queue sets to 1 and then signals:
// - Signaled before recording: the single replay waits on that signal.
// - Signaled after the first replay: the first replay finds no signal and
//   adds the zero operand; the second replay waits on the signal.
// Either way, Data must end up all ones.

#include "../../graph_common.hpp"

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

constexpr size_t N = 1024;
constexpr int SpinCount = 10000;

void test(bool SignalBeforeRecording) {
  device Dev;
  context Ctx{Dev};

  queue Queue{Ctx, Dev, {property::queue::in_order{}}};
  // Never takes part in the recording.
  queue Producer{Ctx, Dev, {property::queue::in_order{}}};

  event ExtEvent = exp_ext::make_event(Ctx);

  int *Data = malloc_device<int>(N, Dev, Ctx);
  int *Operand = malloc_device<int>(N, Dev, Ctx);
  int *Ones = malloc_host<int>(N, Ctx);
  std::fill(Ones, Ones + N, 1);
  Queue.fill(Data, 0, N);
  Queue.fill(Operand, 0, N).wait();

  // The spin delays the upload of the ones, so a replay that does not wait on
  // the signal reads a value other than 1.
  auto ProduceOperand = [&](const std::vector<event> &Deps) {
    Producer.submit([&](handler &CGH) {
      CGH.depends_on(Deps);
      CGH.parallel_for(range<1>{N}, [=](id<1> Idx) {
        volatile int *Elem = Operand + Idx;
        for (int K = 0; K < SpinCount; ++K)
          *Elem = *Elem + 1;
      });
    });
    Producer.memcpy(Operand, Ones, N * sizeof(int));
    exp_ext::enqueue_signal_event(Producer, ExtEvent);
  };

  if (SignalBeforeRecording)
    ProduceOperand({});

  exp_ext::command_graph Graph{
      Ctx, Dev, {exp_ext::property::graph::enable_native_recording{}}};
  Graph.begin_recording(Queue);
  exp_ext::enqueue_wait_event(Queue, ExtEvent,
                              exp_ext::properties{exp_ext::graph_external{}});
  Queue.parallel_for(range<1>{N},
                     [=](id<1> Idx) { Data[Idx] += Operand[Idx]; });
  Graph.end_recording();
  auto ExecGraph = Graph.finalize();

  if (!SignalBeforeRecording) {
    // The event has never been signaled, so this replay's wait is trivially
    // complete. The producer must not touch the operand until it finishes.
    event FirstReplay = Queue.ext_oneapi_graph(ExecGraph);
    ProduceOperand({FirstReplay});
  }
  Queue.ext_oneapi_graph(ExecGraph).wait();

  std::vector<int> HostData(N);
  Queue.memcpy(HostData.data(), Data, N * sizeof(int)).wait();
  for (size_t I = 0; I < N; ++I)
    assert(check_value(I, 1, HostData[I], "Data"));

  free(Data, Ctx);
  free(Operand, Ctx);
  free(Ones, Ctx);
}

int main() {
  for (bool SignalBeforeRecording : {true, false})
    test(SignalBeforeRecording);
  return 0;
}
