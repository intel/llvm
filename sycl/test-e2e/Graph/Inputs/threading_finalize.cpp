// Tests finalizing one modifiable graph concurrently from multiple threads.
// In-order only, since the executable graphs all write the same data.

#include "../graph_threading_common.hpp"

#include <optional>

constexpr unsigned SubmitsPerThread = 4;

void runTest(const ThreadTestConfig &Config) {
  queue Queue{Config.QueueProps};

  using T = int;
  const unsigned NumThreads = Config.NumThreads;

  std::vector<T> InitA(Size), InitB(Size), InitC(Size);
  std::iota(InitA.begin(), InitA.end(), 1);
  std::iota(InitB.begin(), InitB.end(), 10);
  std::iota(InitC.begin(), InitC.end(), 1000);

  std::vector<T> ReferenceA(InitA), ReferenceB(InitB), ReferenceC(InitC);
  calculate_reference_data(NumThreads * SubmitsPerThread, Size, ReferenceA,
                           ReferenceB, ReferenceC);

  T *PtrA = malloc_device<T>(Size, Queue);
  T *PtrB = malloc_device<T>(Size, Queue);
  T *PtrC = malloc_device<T>(Size, Queue);

  auto Graph = makeTestGraph(Queue);
  Graph.begin_recording(Queue);
  run_kernels_usm(Queue, Size, PtrA, PtrB, PtrC);
  Graph.end_recording();

  repeatRaceAttempts(Config, [&](const RaceAttempt &Attempt) {
    Queue.copy(InitA.data(), PtrA, Size);
    Queue.copy(InitB.data(), PtrB, Size);
    Queue.copy(InitC.data(), PtrC, Size);
    Queue.wait_and_throw();

    std::vector<
        std::optional<exp_ext::command_graph<exp_ext::graph_state::executable>>>
        ExecGraphs(NumThreads);
    runConcurrently(NumThreads, [&](unsigned ThreadIndex) {
      auto &ExecGraph = ExecGraphs[ThreadIndex].emplace(Graph.finalize());
      for (unsigned I = 0; I < SubmitsPerThread; ++I)
        Queue.ext_oneapi_graph(ExecGraph);
    });

    std::vector<T> DataA(Size), DataB(Size), DataC(Size);
    Queue.copy(PtrA, DataA.data(), Size);
    Queue.copy(PtrB, DataB.data(), Size);
    Queue.copy(PtrC, DataC.data(), Size);
    Queue.wait_and_throw();

    const std::string NameA = Attempt.label("A");
    const std::string NameB = Attempt.label("B");
    const std::string NameC = Attempt.label("C");
    for (size_t I = 0; I < Size; ++I) {
      assert(check_value(I, ReferenceA[I], DataA[I], NameA));
      assert(check_value(I, ReferenceB[I], DataB[I], NameB));
      assert(check_value(I, ReferenceC[I], DataC[I], NameC));
    }
  });

  free(PtrA, Queue);
  free(PtrB, Queue);
  free(PtrC, Queue);
}

int main() {
  runTest(ThreadTestConfig{property_list{property::queue::in_order{}}});
  return 0;
}
