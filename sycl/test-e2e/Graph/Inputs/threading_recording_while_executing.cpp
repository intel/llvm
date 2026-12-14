// Tests that work submitted to another queue in the same context while a graph
// is recording executes eagerly and is not captured.
// The user provides the string "in_order" or "out_of_order" as a command
// line argument to select the test queue type.

#include "../graph_threading_common.hpp"

constexpr int RecordedIncrement = 7;
constexpr unsigned RecorderThread = 0;

void runTest(const ThreadTestConfig &Config) {
  queue RecordQueue{Config.QueueProps};
  queue WorkQueue{RecordQueue.get_context(), RecordQueue.get_device(),
                  Config.QueueProps};

  std::vector<int> HostInit(Size);
  std::iota(HostInit.begin(), HostInit.end(), 0);
  int *Recorded = malloc_device<int>(Size, RecordQueue);
  int *Work = malloc_device<int>(Size, WorkQueue);
  std::vector<int> HostRecorded(Size);
  std::vector<int> HostWork(Size);

  repeatRaceAttempts(Config, [&](const RaceAttempt &Attempt) {
    std::fill(HostWork.begin(), HostWork.end(), -1);
    RecordQueue.copy(HostInit.data(), Recorded, Size).wait_and_throw();

    auto Graph = makeTestGraph(RecordQueue);
    Barrier RecordingStarted{Config.NumThreads};
    Barrier WorkDone{Config.NumThreads};

    auto RecordOrWork = [&](unsigned ThreadIndex) {
      if (ThreadIndex == RecorderThread) {
        Graph.begin_recording(RecordQueue);
        assert(RecordQueue.ext_oneapi_get_state() == RECORDING);
        RecordingStarted.wait();
        RecordQueue.parallel_for(range<1>{Size}, [=](id<1> Id) {
          Recorded[Id] += RecordedIncrement;
        });
        WorkDone.wait();
        assert(RecordQueue.ext_oneapi_get_state() == RECORDING);
        Graph.end_recording(RecordQueue);
        // recording thread is done for this iteration
        return;
      }

      RecordingStarted.wait();
      assert(WorkQueue.ext_oneapi_get_state() == EXECUTING);

      event Init = WorkQueue.parallel_for(range<1>{Size}, [=](id<1> Id) {
        Work[Id] = static_cast<int>(Id[0]);
      });
      event Increment =
          WorkQueue.parallel_for(range<1>{Size}, orderAfter(WorkQueue, Init),
                                 [=](id<1> Id) { Work[Id] += 1; });
      event Scale = WorkQueue.parallel_for(range<1>{Size},
                                           orderAfter(WorkQueue, Increment),
                                           [=](id<1> Id) { Work[Id] *= 3; });
      WorkQueue.copy(Work, HostWork.data(), Size, orderAfter(WorkQueue, Scale))
          .wait_and_throw();
      assert(WorkQueue.ext_oneapi_get_state() == EXECUTING);

      const std::string Name = Attempt.label("Work");
      for (size_t I = 0; I < Size; ++I) {
        const int Reference = (static_cast<int>(I) + 1) * 3;
        assert(check_value(I, Reference, HostWork[I], Name));
      }
      WorkDone.wait();
    };
    runConcurrently(Config.NumThreads, RecordOrWork);

    auto ExecGraph = Graph.finalize();
    for (unsigned I = 0; I < Iterations; ++I)
      RecordQueue.ext_oneapi_graph(ExecGraph);
    RecordQueue.wait_and_throw();
    RecordQueue.copy(Recorded, HostRecorded.data(), Size).wait_and_throw();

    const std::string Name = Attempt.label("Recorded");
    for (size_t I = 0; I < Size; ++I) {
      const int Reference =
          HostInit[I] + RecordedIncrement * static_cast<int>(Iterations);
      assert(check_value(I, Reference, HostRecorded[I], Name));
    }
  });

  free(Recorded, RecordQueue);
  free(Work, WorkQueue);
}

int main(int argc, char **argv) {
  ThreadTestConfig Config{queuePropsFromArgs(argc, argv)};
  // One recorder and one worker; more workers would race on Work.
  Config.NumThreads = 2;
  runTest(Config);
  return 0;
}
