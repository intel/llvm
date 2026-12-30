// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %maybe-v2 ./immediate_waits_on_batched_event-test

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <uur/fixtures.h>

using namespace std::chrono_literals;

// An immediate queue whose wait list holds an event from a batched queue must
// cause that queue's batch to be flushed. Otherwise the batched event never
// completes unless the user flushes QueueB (e.g. urQueueFinish), and the
// dependent command on the immediate queue stalls.
struct urLevelZeroImmediateWaitsOnBatchedEventTest : uur::urContextTest {
  void SetUp() override {
    UUR_RETURN_ON_FATAL_FAILURE(urContextTest::SetUp());

    ur_queue_properties_t BatchedProps = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                          nullptr,
                                          UR_QUEUE_FLAG_SUBMISSION_BATCHED};
    ASSERT_SUCCESS(urQueueCreate(context, device, &BatchedProps, &QueueB));

    ur_queue_properties_t ImmediateProps = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                            nullptr,
                                            UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
    ASSERT_SUCCESS(urQueueCreate(context, device, &ImmediateProps, &QueueC));

    ASSERT_SUCCESS(urUSMDeviceAlloc(context, device, nullptr, nullptr,
                                    sizeof(uint32_t), &A));
    ASSERT_SUCCESS(urUSMDeviceAlloc(context, device, nullptr, nullptr,
                                    sizeof(uint32_t), &B));
  }

  void TearDown() override {
    if (B) {
      EXPECT_SUCCESS(urUSMFree(context, B));
    }
    if (A) {
      EXPECT_SUCCESS(urUSMFree(context, A));
    }
    if (QueueC) {
      EXPECT_SUCCESS(urQueueRelease(QueueC));
    }
    if (QueueB) {
      EXPECT_SUCCESS(urQueueRelease(QueueB));
    }
    UUR_RETURN_ON_FATAL_FAILURE(urContextTest::TearDown());
  }

  ur_queue_handle_t QueueB = nullptr;
  ur_queue_handle_t QueueC = nullptr;
  void *A = nullptr;
  void *B = nullptr;
};
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urLevelZeroImmediateWaitsOnBatchedEventTest);

TEST_P(urLevelZeroImmediateWaitsOnBatchedEventTest, PollThenFinishBatched) {
  constexpr uint32_t Pattern = 42;

  ur_event_handle_t EventE = nullptr;
  ASSERT_SUCCESS(urEnqueueUSMFill(QueueB, A, sizeof(Pattern), &Pattern,
                                  sizeof(Pattern), 0, nullptr, &EventE));

  ur_event_handle_t EventC = nullptr;
  ASSERT_SUCCESS(urEnqueueUSMFill(QueueC, B, sizeof(Pattern), &Pattern,
                                  sizeof(Pattern), 1, &EventE, &EventC));

  // Poll C without flushing QueueB. C never completes if the batch holding E
  // is not submitted by the enqueue on QueueC. The deadline is only a deadlock
  // watchdog, so it is long enough not to fail on a loaded machine.
  constexpr auto Timeout = 120s;
  const auto Deadline = std::chrono::steady_clock::now() + Timeout;
  ur_event_status_t Status = UR_EVENT_STATUS_QUEUED;
  while (Status != UR_EVENT_STATUS_COMPLETE) {
    ASSERT_SUCCESS(urEventGetInfo(EventC,
                                  UR_EVENT_INFO_COMMAND_EXECUTION_STATUS,
                                  sizeof(Status), &Status, nullptr));
    if (Status != UR_EVENT_STATUS_COMPLETE &&
        std::chrono::steady_clock::now() > Deadline) {
      // urQueueFinish(QueueB), and the queue/USM teardown that implicitly
      // finishes it, hang in this state, so report and exit the process.
      std::fprintf(stderr,
                   "FAILED: event C on the immediate queue did not complete "
                   "within 120s: the batched queue holding its dependency E "
                   "was not flushed\n");
      std::fflush(stderr);
      std::_Exit(
          EXIT_FAILURE); // Without this the test might hang during a failure.
    }
  }

  ASSERT_SUCCESS(urQueueFinish(QueueB));
  ASSERT_SUCCESS(urQueueFinish(QueueC));
  ASSERT_SUCCESS(urEventRelease(EventC));
  ASSERT_SUCCESS(urEventRelease(EventE));

  uint32_t HostA = 0;
  uint32_t HostB = 0;
  ASSERT_SUCCESS(urEnqueueUSMMemcpy(QueueC, true, &HostA, A, sizeof(HostA), 0,
                                    nullptr, nullptr));
  ASSERT_SUCCESS(urEnqueueUSMMemcpy(QueueC, true, &HostB, B, sizeof(HostB), 0,
                                    nullptr, nullptr));
  ASSERT_EQ(HostA, Pattern);
  ASSERT_EQ(HostB, Pattern);
}

// The event of a batched queue stays valid after the queue is released, so
// using it in a wait list must not touch the destroyed queue. A use-after-free
// here is only reported by a memory checker (ASAN or valgrind).
TEST_P(urLevelZeroImmediateWaitsOnBatchedEventTest,
       EventOutlivesReleasedBatchedQueue) {
  constexpr uint32_t Pattern = 42;

  ur_event_handle_t EventE = nullptr;
  ASSERT_SUCCESS(urEnqueueUSMFill(QueueB, A, sizeof(Pattern), &Pattern,
                                  sizeof(Pattern), 0, nullptr, &EventE));
  ASSERT_SUCCESS(urQueueFinish(QueueB));
  ASSERT_SUCCESS(urQueueRelease(QueueB));
  QueueB = nullptr;

  ur_event_handle_t EventC = nullptr;
  ASSERT_SUCCESS(urEnqueueUSMFill(QueueC, B, sizeof(Pattern), &Pattern,
                                  sizeof(Pattern), 1, &EventE, &EventC));
  ASSERT_SUCCESS(urQueueFinish(QueueC));
  ASSERT_SUCCESS(urEventRelease(EventC));
  ASSERT_SUCCESS(urEventRelease(EventE));
}

// Releasing a batched queue on one thread while another thread uses its event
// in a wait list must not race. This is only reliably reported by a race
// detector (valgrind --tool=helgrind) or a memory checker.
TEST_P(urLevelZeroImmediateWaitsOnBatchedEventTest,
       ConcurrentReleaseOfBatchedQueueAndEventUse) {
  constexpr uint32_t Pattern = 42;
  constexpr int Iterations = 20;

  ur_queue_properties_t BatchedProps = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                        nullptr,
                                        UR_QUEUE_FLAG_SUBMISSION_BATCHED};

  for (int I = 0; I < Iterations; ++I) {
    ur_queue_handle_t Queue = nullptr;
    ASSERT_SUCCESS(urQueueCreate(context, device, &BatchedProps, &Queue));

    ur_event_handle_t EventE = nullptr;
    ASSERT_SUCCESS(urEnqueueUSMFill(Queue, A, sizeof(Pattern), &Pattern,
                                    sizeof(Pattern), 0, nullptr, &EventE));
    ASSERT_SUCCESS(urQueueFinish(Queue));

    std::atomic<bool> Go{false};
    ur_event_handle_t EventC = nullptr;
    ur_result_t ReleaseResult = UR_RESULT_SUCCESS;
    ur_result_t UseResult = UR_RESULT_SUCCESS;

    std::thread Releaser([&] {
      while (!Go.load())
        std::this_thread::yield();
      ReleaseResult = urQueueRelease(Queue);
    });
    std::thread User([&] {
      while (!Go.load())
        std::this_thread::yield();
      UseResult = urEnqueueUSMFill(QueueC, B, sizeof(Pattern), &Pattern,
                                   sizeof(Pattern), 1, &EventE, &EventC);
    });
    Go.store(true);
    Releaser.join();
    User.join();

    ASSERT_SUCCESS(ReleaseResult);
    ASSERT_SUCCESS(UseResult);
    ASSERT_SUCCESS(urQueueFinish(QueueC));
    ASSERT_SUCCESS(urEventRelease(EventC));
    ASSERT_SUCCESS(urEventRelease(EventE));
  }
}
