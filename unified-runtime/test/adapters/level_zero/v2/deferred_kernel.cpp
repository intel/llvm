// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %with-v2 env UR_L0_V2_MAX_SUBMITTED_KERNELS=32 ./deferred_kernel-test
// RUN: %with-v2 env UR_L0_V2_MAX_SUBMITTED_KERNELS=32 UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS=1 ./deferred_kernel-test --gtest_filter=*KernelLimit*
// RUN: %with-v2 env UR_L0_V2_MAX_SUBMITTED_KERNELS=invalid UR_LOG_LEVEL_ZERO=level:warning UR_LOG_LOADER=level:info ./deferred_kernel-test --gtest_filter=*DeferredKernelRelease*:urKernelLimitLoggingTest.* 2>&1 | FileCheck %s --check-prefix=LOGGING
// RUN: %with-v2 env -u UR_L0_V2_MAX_SUBMITTED_KERNELS ./deferred_kernel-test --gtest_filter=urKernelLimitLoggingTest.*
// REQUIRES: v2
// UNSUPPORTED: system-windows

// LOGGING: Invalid UR_L0_V2_MAX_SUBMITTED_KERNELS value 'invalid'; using 10000
// LOGGING-NOT: [  FAILED  ]
// LOGGING: ---> urLoaderTearDown() -> UR_RESULT_SUCCESS

#include <atomic>
#include <chrono>
#include <future>
#include <vector>
#include <ze_api.h>

#include "../../../conformance/enqueue/helpers.h"
#include "../ze_helpers.hpp"
#include "command_list_manager.hpp"
#include "level_zero/common/platform.hpp"
#include "uur/fixtures.h"
#include "uur/raii.h"

TEST(urKernelLimitLoggingTest, CallbackRemainsActive) {
  std::string message;
  logger::Logger callbackLogger;
  callbackLogger.setCallbackSink(
      [](ur_logger_level_t, const char *text, void *data) {
        *static_cast<std::string *>(data) = text;
      },
      &message, UR_LOGGER_LEVEL_ERROR);
  UR_LOG_L(callbackLogger, ERR,
           "Kernel-limit initialization preserves callbacks");
  EXPECT_NE(message.find("Kernel-limit initialization preserves callbacks"),
            std::string::npos);
}

struct urEnqueueKernelLaunchTest : uur::urKernelExecutionTest {
  void SetUp() override {
    // Initialize Level Zero driver is required if this test is linked
    // statically with Level Zero loader, the driver will not be init otherwise.
    zeInit(ZE_INIT_FLAG_GPU_ONLY);
    program_name = "fill";
    UUR_RETURN_ON_FATAL_FAILURE(urKernelExecutionTest::SetUp());
  }

  uint32_t val = 42;
  size_t global_size = 32;
  size_t global_offset = 0;
  size_t n_dimensions = 1;
};
UUR_INSTANTIATE_DEVICE_TEST_SUITE_MULTI_QUEUE(urEnqueueKernelLaunchTest);

TEST_P(urEnqueueKernelLaunchTest, DeferredKernelRelease) {
  ur_mem_handle_t buffer = nullptr;
  AddBuffer1DArg(sizeof(val) * global_size, &buffer);
  AddPodArg(val);

  auto zeEvent = createZeEvent(context, device);

  ur_event_handle_t event;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent.get()), context, nullptr,
      &event));

  ASSERT_SUCCESS(urEnqueueEventsWait(queue, 1, &event, nullptr));
  ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
      queue, kernel, n_dimensions, &global_offset, &global_size, nullptr,
      GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urKernelRelease(kernel));

  // Kernel should still be alive since kernel launch is pending
  ur_context_handle_t contextFromKernel;
  ASSERT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_CONTEXT,
                                 sizeof(ur_context_handle_t),
                                 &contextFromKernel, nullptr));

  ASSERT_EQ(context, contextFromKernel);

  ze_event_handle_t ze_event = nullptr;
  ASSERT_SUCCESS(urEventGetNativeHandle(
      event, reinterpret_cast<ur_native_handle_t *>(&ze_event)));
  ASSERT_EQ(zeEventHostSignal(ze_event), ZE_RESULT_SUCCESS);

  ASSERT_SUCCESS(urQueueFinish(queue));

  kernel = nullptr;

  ASSERT_SUCCESS(urEventRelease(event));
}

struct urKernelReclamationTest : uur::urKernelExecutionTest {
  const size_t maxSubmittedKernels =
      ur::level_zero::v2::ur_command_list_manager::maxSubmittedKernels;

  // Makes zeCommandListIsGraphCaptureEnabledExp return a fixed result.
  struct CaptureQueryOverride {
    using Extension = ur::level_zero::ur_platform_handle_t_::ZeGraphExtension;
    static inline std::atomic<ze_result_t> result{ZE_RESULT_QUERY_FALSE};
    Extension &extension;
    decltype(Extension::zeCommandListIsGraphCaptureEnabledExp) saved;

    CaptureQueryOverride(ur_platform_handle_t platform, ze_result_t newResult)
        : extension(ur::level_zero::common_cast(platform)->ZeGraphExt),
          saved(extension.zeCommandListIsGraphCaptureEnabledExp) {
      result = newResult;
      extension.zeCommandListIsGraphCaptureEnabledExp =
          [](ze_command_list_handle_t) { return result.load(); };
    }
    ~CaptureQueryOverride() {
      extension.zeCommandListIsGraphCaptureEnabledExp = saved;
    }
  };

  // Makes ending a capture fail after the driver has ended it.
  struct EndCaptureFailure {
    using Extension = ur::level_zero::ur_platform_handle_t_::ZeGraphExtension;
    static inline decltype(Extension::zeCommandListEndGraphCaptureExp) saved;
    static inline decltype(Extension::zeCommandListEndGraphCaptureExpLegacy)
        savedLegacy;
    static inline decltype(Extension::zeGraphDestroyExp) destroyGraph;
    Extension &extension;

    EndCaptureFailure(ur_platform_handle_t platform)
        : extension(ur::level_zero::common_cast(platform)->ZeGraphExt) {
      saved = extension.zeCommandListEndGraphCaptureExp;
      savedLegacy = extension.zeCommandListEndGraphCaptureExpLegacy;
      destroyGraph = extension.zeGraphDestroyExp;
      if (saved)
        extension.zeCommandListEndGraphCaptureExp =
            [](ze_command_list_handle_t list, void *pNext,
               ze_graph_handle_t *phGraph) {
              ze_graph_handle_t graph = nullptr;
              saved(list, pNext, &graph);
              if (graph)
                destroyGraph(graph);
              *phGraph = nullptr;
              return ZE_RESULT_ERROR_UNKNOWN;
            };
      if (savedLegacy)
        extension.zeCommandListEndGraphCaptureExpLegacy =
            [](ze_command_list_handle_t list, ze_graph_handle_t *phGraph,
               void *pNext) {
              ze_graph_handle_t graph = nullptr;
              savedLegacy(list, &graph, pNext);
              if (graph)
                destroyGraph(graph);
              *phGraph = nullptr;
              return ZE_RESULT_ERROR_UNKNOWN;
            };
    }
    ~EndCaptureFailure() {
      extension.zeCommandListEndGraphCaptureExp = saved;
      extension.zeCommandListEndGraphCaptureExpLegacy = savedLegacy;
    }
  };

  void SetUp() override {
    ASSERT_EQ(zeInit(ZE_INIT_FLAG_GPU_ONLY), ZE_RESULT_SUCCESS);
    program_name = "foo";
    UUR_RETURN_ON_FATAL_FAILURE(urKernelExecutionTest::SetUp());
  }

  size_t numCommandLists() {
    return (getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE) ? 4
                                                                          : 1;
  }

  bool graphSupported() {
    ur_bool_t supported = false;
    EXPECT_SUCCESS(urDeviceGetInfo(
        device, UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP,
        sizeof(supported), &supported, nullptr));
    return supported;
  }

  void launch(ur_queue_handle_t hQueue, ur_kernel_handle_t hKernel,
              uint32_t numWaitEvents = 0,
              const ur_event_handle_t *phWaitEvents = nullptr,
              ur_event_handle_t *phEvent = nullptr) {
    size_t globalSize = 1;
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        hQueue, hKernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
        GetArgs(), nullptr, numWaitEvents, phWaitEvents, phEvent));
  }

  // Launch every kernel once on every command list of the queue.
  void launchOnEachList(std::vector<uur::raii::Kernel> &kernels) {
    for (auto &k : kernels) {
      if (!k) {
        ASSERT_SUCCESS(urKernelCreate(program, kernel_name.c_str(), k.ptr()));
      }
      for (size_t i = 0; i < numCommandLists(); ++i) {
        UUR_RETURN_ON_FATAL_FAILURE(launch(queue, k));
      }
    }
  }

  uint32_t references(ur_kernel_handle_t hKernel) {
    uint32_t count = 0;
    EXPECT_SUCCESS(urKernelGetInfo(hKernel, UR_KERNEL_INFO_REFERENCE_COUNT,
                                   sizeof(count), &count, nullptr));
    return count;
  }

  // Wait until every command list of the queue is idle, without
  // urQueueFinish, which would release the retained kernels itself.
  void waitForQueue() {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    ur_bool_t empty = false;
    do {
      ASSERT_SUCCESS(urQueueGetInfo(queue, UR_QUEUE_INFO_EMPTY, sizeof(empty),
                                    &empty, nullptr));
    } while (!empty && std::chrono::steady_clock::now() < deadline);
    ASSERT_TRUE(empty);
  }
};
INSTANTIATE_TEST_SUITE_P(
    , urKernelReclamationTest,
    testing::Combine(
        testing::ValuesIn(uur::DevicesEnvironment::instance->devices),
        testing::Values(UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE,
                        static_cast<ur_queue_flag_t>(
                            UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE |
                            UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))),
    uur::devicePrinter);

TEST_P(urKernelReclamationTest, ReleaseAtKernelLimitWhenIdle) {
  // Stay one kernel below the limit: relaunching a kernel does not count
  // towards the distinct-kernel limit.
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels - 1);
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(kernels));
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(kernels));
  EXPECT_EQ(references(kernels.front()), numCommandLists() + 1);
  // Reach the limit. Reclamation only happens on the launch after that.
  kernels.emplace_back();
  std::vector<uur::raii::Kernel> last(1);
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(last));
  kernels.back() = std::move(last.front());
  EXPECT_EQ(references(kernels.front()), numCommandLists() + 1);
  EXPECT_EQ(references(kernels.back()), numCommandLists() + 1);

  // Once a list at the limit is idle, the next launch on it releases the
  // kernels it retains.
  UUR_RETURN_ON_FATAL_FAILURE(waitForQueue());
  for (size_t i = 0; i < numCommandLists(); ++i) {
    UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  }
  EXPECT_EQ(references(kernels.front()), 1u);
  EXPECT_EQ(references(kernels.back()), 1u);
  EXPECT_EQ(references(kernel), numCommandLists() + 1);

  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, KernelLimitDoesNotWaitForBusyList) {
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(kernels));

  // Block every list on a host-signalled event. A launch at the limit must
  // neither wait for the gate nor release kernels that may still run.
  auto zeGate = createZeEvent(context, device);
  uur::raii::Event gate;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeGate.get()), context, nullptr,
      gate.ptr()));
  ASSERT_SUCCESS(urEnqueueEventsWaitWithBarrier(queue, 1, gate.ptr(), nullptr));
  auto launched = std::async(std::launch::async, [&] {
    size_t globalSize = 1;
    for (size_t i = 0; i < numCommandLists(); ++i) {
      auto result = urEnqueueKernelLaunchWithArgsExp(
          queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
          GetArgs(), nullptr, 0, nullptr, nullptr);
      if (result != UR_RESULT_SUCCESS)
        return result;
    }
    return UR_RESULT_SUCCESS;
  });
  auto status = launched.wait_for(std::chrono::seconds(5));
  // Signal even on failure so that the test cannot hang.
  EXPECT_EQ(zeEventHostSignal(zeGate.get()), ZE_RESULT_SUCCESS);
  ASSERT_EQ(status, std::future_status::ready);
  ASSERT_SUCCESS(launched.get());
  EXPECT_EQ(references(kernels.front()), numCommandLists() + 1);

  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernels.front()), 1u);
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, CapturedKernelsSurviveLimitAndReplay) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  std::vector<uur::raii::Kernel> submitted(maxSubmittedKernels);
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(submitted));
  UUR_RETURN_ON_FATAL_FAILURE(waitForQueue());

  // Capture more distinct kernels than the limit, twice each.
  std::vector<uur::raii::Kernel> captured(maxSubmittedKernels + 1);
  for (auto &k : captured) {
    ASSERT_SUCCESS(urKernelCreate(program, kernel_name.c_str(), k.ptr()));
  }
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    for (auto &k : captured) {
      UUR_RETURN_ON_FATAL_FAILURE(launch(queue, k));
    }
  }
  // The list is capturing, so its pre-capture kernels are not reclaimed.
  EXPECT_EQ(references(submitted.front()), numCommandLists() + 1);
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &graph));
  // One reference for the user, one for the graph.
  EXPECT_EQ(references(captured.front()), 2u);

  // Reclamation after the capture releases list references only.
  for (size_t i = 0; i < numCommandLists(); ++i) {
    UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  }
  EXPECT_EQ(references(submitted.front()), 1u);
  EXPECT_EQ(references(captured.front()), 2u);
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(captured.front()), 2u);

  // The graph keeps the kernels alive after the user's kernel handles are
  // gone. Executable graphs must be destroyed before their graph.
  auto retained = std::move(captured.back());
  captured.clear();
  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(graph, &executable));
  EXPECT_EQ(references(retained), 2u);
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_SUCCESS(urEnqueueGraphExp(queue, executable, 0, nullptr, nullptr));
    ASSERT_SUCCESS(urQueueFinish(queue));
  }
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  EXPECT_EQ(references(retained), 2u);
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  EXPECT_EQ(references(retained), 1u);
}

TEST_P(urKernelReclamationTest, ForkedKernelBelongsToGraph) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue primaryQueue;
  ASSERT_SUCCESS(
      urQueueCreate(context, device, &properties, primaryQueue.ptr()));
  uur::raii::Kernel forkKernel;
  ASSERT_SUCCESS(
      urKernelCreate(program, kernel_name.c_str(), forkKernel.ptr()));

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(primaryQueue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(primaryQueue, kernel));
  uur::raii::Event fork;
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 0, nullptr, fork.ptr()));
  // Depending on a capturing event makes this queue's list join the capture.
  uur::raii::Event joined;
  UUR_RETURN_ON_FATAL_FAILURE(
      launch(queue, forkKernel, 1, fork.ptr(), joined.ptr()));
  bool capturing = false;
  ASSERT_SUCCESS(urQueueIsGraphCaptureEnabledExp(queue, &capturing));
  ASSERT_TRUE(capturing);
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 1, joined.ptr(), nullptr));
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(primaryQueue, &graph));

  // Ending the primary capture gives the graph its own reference to the
  // fork's kernel; the fork's list keeps its reference until it finishes.
  EXPECT_EQ(references(forkKernel), 3u);
  ASSERT_SUCCESS(urQueueFinish(primaryQueue));
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(forkKernel), 2u);
  EXPECT_EQ(references(kernel), 2u);

  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(graph, &executable));
  ASSERT_SUCCESS(
      urEnqueueGraphExp(primaryQueue, executable, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(primaryQueue));
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  EXPECT_EQ(references(forkKernel), 2u);
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  EXPECT_EQ(references(forkKernel), 1u);
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, ConcurrentCapturesRetainKernelsIndependently) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(otherQueue));
  for (auto captureQueue : {queue, otherQueue.get()}) {
    UUR_RETURN_ON_FATAL_FAILURE(launch(captureQueue, kernel));
  }

  ur_exp_graph_handle_t firstGraph = nullptr;
  ur_exp_graph_handle_t secondGraph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &firstGraph));
  // The other capture is still active, so it keeps its kernel.
  EXPECT_EQ(references(kernel), 3u);
  ASSERT_SUCCESS(urGraphDestroyExp(firstGraph));
  EXPECT_EQ(references(kernel), 2u);
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(otherQueue, &secondGraph));
  ASSERT_SUCCESS(urQueueFinish(queue));
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  EXPECT_EQ(references(kernel), 2u);

  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(secondGraph, &executable));
  ASSERT_SUCCESS(
      urEnqueueGraphExp(otherQueue, executable, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  ASSERT_SUCCESS(urGraphDestroyExp(secondGraph));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, CaptureQueryFailureAfterLaunch) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  {
    // A failed query keeps the kernel alive conservatively, and neither the
    // launch nor the finish fails because of it.
    CaptureQueryOverride query(platform, ZE_RESULT_ERROR_UNKNOWN);
    UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
    ASSERT_SUCCESS(urQueueFinish(queue));
    EXPECT_EQ(references(kernel), 2u);
  }
  // Once the query works, finish releases the kernel.
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, CaptureQueryFailureAtEndCapture) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  ur_exp_graph_handle_t graph = nullptr;
  {
    // The ending list's kernels go to the graph without a query, so a
    // failing query cannot keep them from it.
    CaptureQueryOverride query(platform, ZE_RESULT_ERROR_UNKNOWN);
    ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &graph));
  }
  EXPECT_EQ(references(kernel), 2u);
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 2u);
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, CaptureQueryFailureKeepsOtherCapture) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(otherQueue));
  for (auto captureQueue : {queue, otherQueue.get()}) {
    UUR_RETURN_ON_FATAL_FAILURE(launch(captureQueue, kernel));
  }

  ur_exp_graph_handle_t firstGraph = nullptr;
  {
    // The state of the other capturing list is unknown, so the first graph
    // shares its kernel instead of taking it away from the other capture.
    CaptureQueryOverride query(platform, ZE_RESULT_ERROR_UNKNOWN);
    ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &firstGraph));
  }
  EXPECT_EQ(references(kernel), 3u);
  ASSERT_SUCCESS(urGraphDestroyExp(firstGraph));
  EXPECT_EQ(references(kernel), 2u);

  ur_exp_graph_handle_t secondGraph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(otherQueue, &secondGraph));
  ASSERT_SUCCESS(urQueueFinish(queue));
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  EXPECT_EQ(references(kernel), 2u);

  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(secondGraph, &executable));
  ASSERT_SUCCESS(
      urEnqueueGraphExp(otherQueue, executable, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  ASSERT_SUCCESS(urGraphDestroyExp(secondGraph));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, DestroyedForkKernelNotGivenToOtherCapture) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue primaryQueue;
  uur::raii::Queue forkQueue;
  ASSERT_SUCCESS(
      urQueueCreate(context, device, &properties, primaryQueue.ptr()));
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, forkQueue.ptr()));
  uur::raii::Kernel forkKernel;
  ASSERT_SUCCESS(
      urKernelCreate(program, kernel_name.c_str(), forkKernel.ptr()));

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(primaryQueue));
  uur::raii::Event fork;
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 0, nullptr, fork.ptr()));
  uur::raii::Event joined;
  UUR_RETURN_ON_FATAL_FAILURE(
      launch(forkQueue, forkKernel, 1, fork.ptr(), joined.ptr()));
  // Destroy the forked queue while its list is still part of the capture.
  forkQueue = nullptr;

  // An independent capture that ends first must not take the fork's kernel:
  // destroying its graph would free a kernel the primary graph still needs.
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  ur_exp_graph_handle_t otherGraph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &otherGraph));
  ASSERT_SUCCESS(urGraphDestroyExp(otherGraph));
  EXPECT_EQ(references(forkKernel), 2u);

  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 1, joined.ptr(), nullptr));
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(primaryQueue, &graph));
  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(graph, &executable));
  forkKernel = nullptr;
  ASSERT_SUCCESS(
      urEnqueueGraphExp(primaryQueue, executable, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(primaryQueue));
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
}

TEST_P(urKernelReclamationTest, EndCaptureFailureReleasesKernels) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  EXPECT_EQ(references(kernel), 2u);
  {
    // No graph takes the kernel, and the capture is over, so nothing needs
    // it any more; a later capture end must not take it either.
    EndCaptureFailure failure(platform);
    ur_exp_graph_handle_t graph = nullptr;
    ASSERT_NE(urQueueEndGraphCaptureExp(queue, &graph), UR_RESULT_SUCCESS);
  }
  EXPECT_EQ(references(kernel), 1u);
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, NativeCaptureKernelNotTakenByOtherCapture) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";
  if (numCommandLists() != 1)
    GTEST_SKIP() << "The native handle is one of several command lists.";

  auto &extension = ur::level_zero::common_cast(platform)->ZeGraphExt;
  ur_native_handle_t nativeQueue = 0;
  ASSERT_SUCCESS(urQueueGetNativeHandle(queue, nullptr, &nativeQueue));
  auto zeList = reinterpret_cast<ze_command_list_handle_t>(nativeQueue);

  // Capture on the native list, outside UR: UR never sees this graph.
  ASSERT_EQ(extension.zeCommandListBeginGraphCaptureExp(zeList, nullptr),
            ZE_RESULT_SUCCESS);
  UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  ze_graph_handle_t zeGraph = nullptr;
  ASSERT_EQ(extension.endGraphCapture(zeList, nullptr, &zeGraph),
            ZE_RESULT_SUCCESS);

  // A UR capture that ends later must not take the kernel away from the
  // native list: destroying its graph would free it.
  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));
  uur::raii::Kernel otherKernel;
  ASSERT_SUCCESS(
      urKernelCreate(program, kernel_name.c_str(), otherKernel.ptr()));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(otherQueue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(otherQueue, otherKernel));
  ur_exp_graph_handle_t otherGraph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(otherQueue, &otherGraph));
  ASSERT_SUCCESS(urGraphDestroyExp(otherGraph));
  EXPECT_EQ(references(kernel), 2u);

  // The list's reference lasts until the list is finished, as before graph
  // capture tracking.
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 1u);
  EXPECT_EQ(extension.zeGraphDestroyExp(zeGraph), ZE_RESULT_SUCCESS);
}

TEST_P(urKernelReclamationTest, ForkKernelSharedWithOneGraphOnly) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue primaryQueue;
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(
      urQueueCreate(context, device, &properties, primaryQueue.ptr()));
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));
  uur::raii::Kernel forkKernel;
  ASSERT_SUCCESS(
      urKernelCreate(program, kernel_name.c_str(), forkKernel.ptr()));

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(primaryQueue));
  uur::raii::Event fork;
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 0, nullptr, fork.ptr()));
  uur::raii::Event joined;
  UUR_RETURN_ON_FATAL_FAILURE(
      launch(queue, forkKernel, 1, fork.ptr(), joined.ptr()));
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 1, joined.ptr(), nullptr));
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(primaryQueue, &graph));
  EXPECT_EQ(references(forkKernel), 3u);

  // A later, unrelated capture does not take the fork's kernel again.
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(otherQueue));
  UUR_RETURN_ON_FATAL_FAILURE(launch(otherQueue, kernel));
  ur_exp_graph_handle_t otherGraph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(otherQueue, &otherGraph));
  EXPECT_EQ(references(forkKernel), 3u);
  ASSERT_SUCCESS(urGraphDestroyExp(otherGraph));

  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(forkKernel), 2u);
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  EXPECT_EQ(references(forkKernel), 1u);
}

TEST_P(urKernelReclamationTest, ForkKernelRelaunchedIntoNextCaptureIsShared) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue primaryQueue;
  ASSERT_SUCCESS(
      urQueueCreate(context, device, &properties, primaryQueue.ptr()));
  uur::raii::Kernel forkKernel;
  ASSERT_SUCCESS(
      urKernelCreate(program, kernel_name.c_str(), forkKernel.ptr()));

  // Fork the same kernel into two captures in a row, without finishing the
  // forked queue in between: each graph needs its own reference.
  ur_exp_graph_handle_t graphs[2] = {nullptr, nullptr};
  for (auto &graph : graphs) {
    ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(primaryQueue));
    uur::raii::Event fork;
    ASSERT_SUCCESS(
        urEnqueueEventsWaitWithBarrier(primaryQueue, 0, nullptr, fork.ptr()));
    uur::raii::Event joined;
    UUR_RETURN_ON_FATAL_FAILURE(
        launch(queue, forkKernel, 1, fork.ptr(), joined.ptr()));
    ASSERT_SUCCESS(
        urEnqueueEventsWaitWithBarrier(primaryQueue, 1, joined.ptr(), nullptr));
    ASSERT_SUCCESS(urQueueEndGraphCaptureExp(primaryQueue, &graph));
  }
  EXPECT_EQ(references(forkKernel), 4u);

  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(forkKernel), 3u);
  ASSERT_SUCCESS(urGraphDestroyExp(graphs[0]));
  EXPECT_EQ(references(forkKernel), 2u);
  ur_exp_executable_graph_handle_t executable = nullptr;
  ASSERT_SUCCESS(urGraphInstantiateGraphExp(graphs[1], &executable));
  ASSERT_SUCCESS(
      urEnqueueGraphExp(primaryQueue, executable, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(primaryQueue));
  ASSERT_SUCCESS(urGraphExecutableGraphDestroyExp(executable));
  ASSERT_SUCCESS(urGraphDestroyExp(graphs[1]));
  EXPECT_EQ(references(forkKernel), 1u);
}

TEST_P(urKernelReclamationTest, KernelLimitCountsCapturedKernels) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  {
    // With the capture state unknown, the context keeps the kernels for the
    // list. They still count towards the list's limit.
    CaptureQueryOverride query(platform, ZE_RESULT_ERROR_UNKNOWN);
    UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(kernels));
  }
  EXPECT_EQ(references(kernels.front()), numCommandLists() + 1);
  UUR_RETURN_ON_FATAL_FAILURE(waitForQueue());
  for (size_t i = 0; i < numCommandLists(); ++i) {
    UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
  }
  EXPECT_EQ(references(kernels.front()), 1u);
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, BatchedQueueFinishReleasesCaptureKernels) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_BATCHED};
  uur::raii::Queue batched;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, batched.ptr()));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(batched));
  {
    // A kernel the immediate list keeps on its own while the queue captures.
    CaptureQueryOverride query(platform, ZE_RESULT_QUERY_FALSE);
    UUR_RETURN_ON_FATAL_FAILURE(launch(batched, kernel));
  }
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(batched, &graph));
  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  EXPECT_EQ(references(kernel), 2u);
  ASSERT_SUCCESS(urQueueFinish(batched));
  EXPECT_EQ(references(kernel), 1u);
}

TEST_P(urKernelReclamationTest, KernelLimitKeepsKernelsOnQueryFailure) {
  if (!graphSupported())
    GTEST_SKIP() << "Graph capture is not supported.";

  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  UUR_RETURN_ON_FATAL_FAILURE(launchOnEachList(kernels));
  UUR_RETURN_ON_FATAL_FAILURE(waitForQueue());
  {
    // The list may be capturing, and synchronizing a capturing list does not
    // wait for the work submitted before the capture: keep the kernels.
    CaptureQueryOverride query(platform, ZE_RESULT_ERROR_UNKNOWN);
    for (size_t i = 0; i < numCommandLists(); ++i) {
      UUR_RETURN_ON_FATAL_FAILURE(launch(queue, kernel));
    }
    EXPECT_EQ(references(kernels.front()), numCommandLists() + 1);
  }
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_EQ(references(kernels.front()), 1u);
  EXPECT_EQ(references(kernel), 1u);
}

struct urMultiQueueLaunchKernelDeferFreeTest
    : uur::urMultiQueueMultiDeviceTest<2> {
  std::string KernelName;

  static constexpr char ProgramName[] = "foo";
  static constexpr size_t ArraySize = 100;
  static constexpr uint32_t InitialValue = 1;

  ur_program_handle_t program = nullptr;
  ur_kernel_handle_t kernel = nullptr;

  void SetUp() override {
    if (devices.size() < 2) {
      GTEST_SKIP() << "This test requires at least 2 devices";
    }

    UUR_RETURN_ON_FATAL_FAILURE(uur::urMultiQueueMultiDeviceTest<2>::SetUp());

    KernelName =
        uur::KernelsEnvironment::instance->GetEntryPointNames(ProgramName)[0];

    std::shared_ptr<std::vector<char>> il_binary;
    std::vector<ur_program_metadata_t> metadatas{};

    uur::KernelsEnvironment::instance->LoadSource(ProgramName, platform,
                                                  il_binary);

    const ur_program_properties_t properties = {
        UR_STRUCTURE_TYPE_PROGRAM_PROPERTIES, nullptr,
        static_cast<uint32_t>(metadatas.size()),
        metadatas.empty() ? nullptr : metadatas.data()};

    ASSERT_SUCCESS(urProgramCreateWithIL(
        context, il_binary->data(), il_binary->size(), &properties, &program));

    UUR_ASSERT_SUCCESS_OR_UNSUPPORTED(
        urProgramBuild(context, program, nullptr));
    ASSERT_SUCCESS(urKernelCreate(program, KernelName.data(), &kernel));
  }

  void TearDown() override {
    // kernel will be release in the actual test

    urProgramRelease(program);
    UUR_RETURN_ON_FATAL_FAILURE(
        uur::urMultiQueueMultiDeviceTest<2>::TearDown());
  }
};

UUR_INSTANTIATE_PLATFORM_TEST_SUITE(urMultiQueueLaunchKernelDeferFreeTest);

TEST_P(urMultiQueueLaunchKernelDeferFreeTest, Success) {
  auto zeEvent1 = createZeEvent(context, devices[0]);
  auto zeEvent2 = createZeEvent(context, devices[1]);

  ur_event_handle_t event1;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent1.get()), context, nullptr,
      &event1));
  ur_event_handle_t event2;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent2.get()), context, nullptr,
      &event2));

  size_t global_offset = 0;
  size_t global_size = 1;

  ASSERT_SUCCESS(urEnqueueEventsWait(queues[0], 1, &event1, nullptr));
  ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
      queues[0], kernel, 1, &global_offset, &global_size, nullptr, 0, nullptr,
      nullptr, 0, nullptr, nullptr));

  ASSERT_SUCCESS(urEnqueueEventsWait(queues[1], 1, &event2, nullptr));
  ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
      queues[1], kernel, 1, &global_offset, &global_size, nullptr, 0, nullptr,
      nullptr, 0, nullptr, nullptr));

  ASSERT_SUCCESS(urKernelRelease(kernel));

  // Kernel should still be alive since both kernels are pending
  ur_context_handle_t contextFromKernel;
  ASSERT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_CONTEXT,
                                 sizeof(ur_context_handle_t),
                                 &contextFromKernel, nullptr));
  ASSERT_EQ(context, contextFromKernel);

  ASSERT_EQ(zeEventHostSignal(zeEvent2.get()), ZE_RESULT_SUCCESS);
  ASSERT_SUCCESS(urQueueFinish(queues[1]));

  // Kernel should still be alive since kernel launch is pending
  ASSERT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_CONTEXT,
                                 sizeof(ur_context_handle_t),
                                 &contextFromKernel, nullptr));
  ASSERT_EQ(context, contextFromKernel);

  ASSERT_EQ(zeEventHostSignal(zeEvent1.get()), ZE_RESULT_SUCCESS);
  ASSERT_SUCCESS(urQueueFinish(queues[0]));

  ASSERT_SUCCESS(urEventRelease(event1));
  ASSERT_SUCCESS(urEventRelease(event2));
}
