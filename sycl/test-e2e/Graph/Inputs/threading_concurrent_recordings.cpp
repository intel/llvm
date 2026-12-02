// Tests graphs recorded, finalized and executed concurrently, one per thread.
// Each thread submits a different number of times to expose misdirected work.
// The user provides the string "in_order" or "out_of_order" as a command
// line argument to select the test queue type.

#include "../graph_threading_common.hpp"

unsigned submitsForThread(unsigned ThreadIndex) { return ThreadIndex + 1; }

void runTest(const ThreadTestConfig &Config) {
  queue Primary{Config.QueueProps};

  const unsigned NumThreads = Config.NumThreads;
  std::vector<queue> Queues;
  for (unsigned I = 0; I < NumThreads; ++I)
    Queues.emplace_back(Primary.get_context(), Primary.get_device(),
                        Config.QueueProps);

  int *Data = malloc_device<int>(Size * NumThreads, Primary);
  std::vector<int> HostInit(Size * NumThreads);
  std::iota(HostInit.begin(), HostInit.end(), 0);

  repeatRaceAttempts(Config, [&](const RaceAttempt &Attempt) {
    Primary.copy(HostInit.data(), Data, HostInit.size()).wait_and_throw();

    Barrier AllRecording{NumThreads};
    auto RecordAndRun = [&](unsigned ThreadIndex) {
      queue &ThreadQueue = Queues[ThreadIndex];
      const int Increment = static_cast<int>(ThreadIndex) + 1;
      int *Slice = Data + ThreadIndex * Size;

      auto Graph = makeTestGraph(ThreadQueue);
      Graph.begin_recording(ThreadQueue);
      AllRecording.wait();

      event Add = ThreadQueue.parallel_for(
          range<1>{Size}, [=](id<1> Id) { Slice[Id] += Increment; });
      ThreadQueue.parallel_for(range<1>{Size}, orderAfter(ThreadQueue, Add),
                               [=](id<1> Id) { Slice[Id] *= 2; });
      Graph.end_recording(ThreadQueue);

      auto ExecGraph = Graph.finalize();
      for (unsigned I = 0; I < submitsForThread(ThreadIndex); ++I)
        ThreadQueue.ext_oneapi_graph(ExecGraph);
      ThreadQueue.wait_and_throw();
    };
    runConcurrently(NumThreads, RecordAndRun);

    std::vector<int> HostData(HostInit.size());
    Primary.copy(Data, HostData.data(), HostData.size()).wait_and_throw();

    const std::string Name = Attempt.label("Data");
    for (size_t Index = 0; Index < HostData.size(); ++Index) {
      const unsigned ThreadIndex = Index / Size;
      const int Increment = static_cast<int>(ThreadIndex) + 1;
      int Reference = HostInit[Index];
      for (unsigned I = 0; I < submitsForThread(ThreadIndex); ++I)
        Reference = (Reference + Increment) * 2;
      assert(check_value(Index, Reference, HostData[Index], Name));
    }
  });

  free(Data, Primary);
}

int main(int argc, char **argv) {
  runTest(ThreadTestConfig{queuePropsFromArgs(argc, argv)});
  return 0;
}
