// Tests submitting the same executable graph concurrently from multiple
// threads, first to a shared queue and then to a queue per thread. The spec
// requires the runtime to add dependencies so that only one execution of a
// graph runs at a time. Every execution is identical, so the result is
// deterministic even though the order of submissions between threads is
// undefined. The user provides the string "in_order" or "out_of_order" as a
// command line argument to select the test queue type.

#include "../graph_threading_common.hpp"

constexpr unsigned SubmitsPerThread = 8;

void runTest(const ThreadTestConfig &Config) {
  queue Queue{Config.QueueProps};

  const unsigned NumThreads = Config.NumThreads;
  std::vector<queue> ThreadQueues;
  for (unsigned I = 0; I < NumThreads; ++I)
    ThreadQueues.emplace_back(Queue.get_context(), Queue.get_device(),
                              Config.QueueProps);

  using T = int;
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
  Graph.end_recording(Queue);
  auto ExecGraph = Graph.finalize();

  auto SubmitAndCheck = [&](const RaceAttempt &Attempt, const std::string &Name,
                            auto &&QueueForThread) {
    Queue.copy(InitA.data(), PtrA, Size);
    Queue.copy(InitB.data(), PtrB, Size);
    Queue.copy(InitC.data(), PtrC, Size);
    Queue.wait_and_throw();

    runConcurrently(NumThreads, [&](unsigned ThreadIndex) {
      queue &SubmitQueue = QueueForThread(ThreadIndex);
      // Alternate between the queue shortcut and handler submission, which
      // take different paths through the runtime.
      for (unsigned I = 0; I < SubmitsPerThread; ++I) {
        if (I % 2)
          SubmitQueue.submit(
              [&](handler &CGH) { CGH.ext_oneapi_graph(ExecGraph); });
        else
          SubmitQueue.ext_oneapi_graph(ExecGraph);
      }
    });
    for (queue &ThreadQueue : ThreadQueues)
      ThreadQueue.wait_and_throw();
    Queue.wait_and_throw();

    std::vector<T> DataA(Size), DataB(Size), DataC(Size);
    Queue.copy(PtrA, DataA.data(), Size);
    Queue.copy(PtrB, DataB.data(), Size);
    Queue.copy(PtrC, DataC.data(), Size);
    Queue.wait_and_throw();

    const std::string LabelA = Attempt.label(Name + " A");
    const std::string LabelB = Attempt.label(Name + " B");
    const std::string LabelC = Attempt.label(Name + " C");
    for (size_t I = 0; I < Size; ++I) {
      assert(check_value(I, ReferenceA[I], DataA[I], LabelA));
      assert(check_value(I, ReferenceB[I], DataB[I], LabelB));
      assert(check_value(I, ReferenceC[I], DataC[I], LabelC));
    }
  };

  repeatRaceAttempts(Config, [&](const RaceAttempt &Attempt) {
    SubmitAndCheck(Attempt, "Shared queue",
                   [&](unsigned) -> queue & { return Queue; });
    SubmitAndCheck(Attempt, "Queue per thread",
                   [&](unsigned ThreadIndex) -> queue & {
                     return ThreadQueues[ThreadIndex];
                   });
  });

  free(PtrA, Queue);
  free(PtrB, Queue);
  free(PtrC, Queue);
}

int main(int argc, char **argv) {
  runTest(ThreadTestConfig{queuePropsFromArgs(argc, argv)});
  return 0;
}
