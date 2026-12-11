// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %with-v2 env UR_L0_V2_MAX_SUBMITTED_KERNELS=32 ./deferred_kernel-test
// RUN: %with-v2 env UR_L0_V2_MAX_SUBMITTED_KERNELS=32 UR_L0_V2_DISABLE_ZE_LAUNCH_KERNEL_WITH_ARGS=1 ./deferred_kernel-test --gtest_filter=*SynchronizeAtKernelLimit*
// REQUIRES: v2
// UNSUPPORTED: system-windows

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <thread>
#include <vector>
#include <ze_api.h>

#include "../../../conformance/enqueue/helpers.h"
#include "../ze_helpers.hpp"
#include "command_list_manager.hpp"
#include "level_zero/common/platform.hpp"
#include "usm.hpp"
#include "uur/fixtures.h"
#include "uur/raii.h"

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

  struct CaptureQueryHook {
    using Extension = ur::level_zero::ur_platform_handle_t_::ZeGraphExtension;

    static inline std::mutex mutex;
    static inline CaptureQueryHook *active = nullptr;
    std::unique_lock<std::mutex> lock{mutex};
    Extension &extension;
    Extension savedExtension;
    std::promise<void> queried;
    std::promise<void> resume;
    std::shared_future<void> resumeQuery = resume.get_future().share();
    std::atomic<bool> pauseNextQuery{true};
    std::atomic<ze_result_t> queryResult{ZE_RESULT_QUERY_FALSE};
    bool resumed = false;
    std::future<ur_result_t> operation;
    std::future<ur_result_t> changeCapture;

    CaptureQueryHook(ur_platform_handle_t platform)
        : extension(ur::level_zero::common_cast(platform)->ZeGraphExt),
          savedExtension(extension) {
      active = this;
      extension.Supported = true;
      extension.UsesLegacyExperimentalApi = false;
      extension.zeCommandListBeginGraphCaptureExp = [](ze_command_list_handle_t,
                                                       void *) {
        return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
      };
      extension.zeCommandListEndGraphCaptureExp =
          [](ze_command_list_handle_t, void *, ze_graph_handle_t *) {
            return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
          };
      extension.zeCommandListIsGraphCaptureEnabledExp =
          [](ze_command_list_handle_t) {
            if (active->pauseNextQuery.exchange(false)) {
              active->queried.set_value();
              active->resumeQuery.wait();
            }
            return active->queryResult.load(std::memory_order_relaxed);
          };
    }

    void resumeQueries() {
      if (!resumed) {
        resume.set_value();
        resumed = true;
      }
    }

    ~CaptureQueryHook() {
      // Release and join workers before restoring the hook, including when a
      // test assertion or exception exits the scope early.
      resumeQueries();
      if (operation.valid())
        operation.wait();
      if (changeCapture.valid())
        changeCapture.wait();
      extension = savedExtension;
      active = nullptr;
    }
  };

  void SetUp() override {
    ASSERT_EQ(zeInit(ZE_INIT_FLAG_GPU_ONLY), ZE_RESULT_SUCCESS);
    program_name = "foo";
    UUR_RETURN_ON_FATAL_FAILURE(urKernelExecutionTest::SetUp());
  }

  void checkCaptureQueryLock(bool enqueue, bool endFork = false) {
    if (enqueue &&
        !(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
      GTEST_SKIP()
          << "Command-list selection only applies to out-of-order queues.";

    uur::raii::Queue primary;
    CaptureQueryHook hook(platform);
    if (endFork) {
      ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                          nullptr,
                                          UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
      ASSERT_SUCCESS(
          urQueueCreate(context, device, &properties, primary.ptr()));
    }

    hook.operation = std::async(std::launch::async, [&] {
      if (enqueue)
        return urEnqueueEventsWait(queue, 0, nullptr, nullptr);
      bool capturing = false;
      return urQueueIsGraphCaptureEnabledExp(queue, &capturing);
    });
    EXPECT_EQ(hook.queried.get_future().wait_for(std::chrono::seconds(1)),
              std::future_status::ready);
    hook.changeCapture = std::async(std::launch::async, [&] {
      ur_exp_graph_handle_t graph = nullptr;
      return endFork ? urQueueEndGraphCaptureExp(primary, &graph)
                     : urQueueBeginGraphCaptureExp(queue);
    });
    EXPECT_EQ(hook.changeCapture.wait_for(std::chrono::milliseconds(50)),
              std::future_status::timeout);
    // Release the query even on failure so neither future can hang.
    hook.resumeQueries();
    EXPECT_SUCCESS(hook.operation.get());
    auto changeResult = hook.changeCapture.get();
    ASSERT_EQ_RESULT(UR_RESULT_ERROR_UNSUPPORTED_FEATURE, changeResult);
    ASSERT_SUCCESS(urQueueFinish(queue));
  }

  void checkDependencyRouting(ur_event_handle_t dependency,
                              bool mayCapture = false,
                              ze_event_handle_t gate = nullptr) {
    if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
      GTEST_SKIP()
          << "Command-list selection only applies to out-of-order queues.";

    CaptureQueryHook hook(platform);
    hook.pauseNextQuery = false;
    for (auto result :
         {ZE_RESULT_QUERY_FALSE, ZE_RESULT_ERROR_UNSUPPORTED_FEATURE}) {
      SCOPED_TRACE(result);
      hook.queryResult = result;
      size_t globalSize = 1;
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
            queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
            GetArgs(), nullptr, 1, &dependency, nullptr));
      }
      uint32_t references = 0;
      EXPECT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_REFERENCE_COUNT,
                                     sizeof(references), &references, nullptr));
      EXPECT_EQ(references,
                result == ZE_RESULT_QUERY_FALSE && mayCapture ? 2u : 5u);
      if (gate) {
        EXPECT_EQ(zeEventHostSignal(gate), ZE_RESULT_SUCCESS);
        gate = nullptr;
      }
      ASSERT_SUCCESS(urQueueFinish(queue));
    }
  }

  void
  fillOutOfOrderQueueToKernelLimit(std::vector<uur::raii::Kernel> &kernels) {
    size_t globalSize = 1;
    for (auto &submitted : kernels) {
      ASSERT_SUCCESS(
          urKernelCreate(program, kernel_name.c_str(), submitted.ptr()));
      for (size_t i = 0; i < 4; ++i)
        ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
            queue, submitted, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
            GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }
  void checkFinishPreservesPendingFree(bool explicitPool) {
    if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
      GTEST_SKIP() << "Independent lists require an out-of-order queue.";

    uur::raii::USMPool pool;
    if (explicitPool) {
      ur_usm_pool_desc_t desc{UR_STRUCTURE_TYPE_USM_POOL_DESC, nullptr, 0};
      ASSERT_SUCCESS(urUSMPoolCreate(context, &desc, pool.ptr()));
    }
    auto poolImpl = explicitPool
                        ? ur::level_zero::v2::v2_cast(pool.get())
                        : ur::level_zero::v2::v2_cast(context)->getAsyncPool();
    CaptureQueryHook hook(platform);
    hook.pauseNextQuery = false;
    hook.queryResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
    void *allocation = nullptr;
    uur::raii::Event allocated;
    ASSERT_SUCCESS(urEnqueueUSMDeviceAllocExp(
        queue, pool, 4096, nullptr, 0, nullptr, &allocation, allocated.ptr()));
    ASSERT_SUCCESS(urEventWait(1, allocated.ptr()));
    const auto used = poolImpl->getTotalUsedSize();
    ASSERT_GT(used, 0u);

    // The allocation used list 0. Wrap around, then use a retained kernel to
    // observe when queueFinish has synchronized and released that list.
    for (size_t i = 0; i < 3; ++i)
      ASSERT_SUCCESS(urEnqueueEventsWait(queue, 0, nullptr, nullptr));
    size_t globalSize = 1;
    uur::raii::Event launched;
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
        GetArgs(), nullptr, 0, nullptr, launched.ptr()));
    ASSERT_SUCCESS(urEventWait(1, launched.ptr()));

    auto zeFinishGate = createZeEvent(context, device);
    auto zeFreeGate = createZeEvent(context, device);
    uur::raii::Event finishGate;
    uur::raii::Event freeGate;
    ASSERT_SUCCESS(urEventCreateWithNativeHandle(
        reinterpret_cast<ur_native_handle_t>(zeFinishGate.get()), context,
        nullptr, finishGate.ptr()));
    ASSERT_SUCCESS(urEventCreateWithNativeHandle(
        reinterpret_cast<ur_native_handle_t>(zeFreeGate.get()), context,
        nullptr, freeGate.ptr()));
    uur::raii::Event finishGateCompleted;
    ASSERT_SUCCESS(urEnqueueEventsWait(queue, 1, finishGate.ptr(),
                                       finishGateCompleted.ptr()));

    auto finish =
        std::async(std::launch::async, [&] { return urQueueFinish(queue); });
    uint32_t references = 0;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    do {
      EXPECT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_REFERENCE_COUNT,
                                     sizeof(references), &references, nullptr));
      if (references == 1)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    if (references != 1) {
      EXPECT_EQ(zeEventHostSignal(zeFinishGate.get()), ZE_RESULT_SUCCESS);
      EXPECT_SUCCESS(finish.get());
      EXPECT_SUCCESS(urUSMFree(context, allocation));
      FAIL() << "queueFinish did not release list 0's retained kernel before "
                "the timeout (reference count: "
             << references << ")";
    }
    EXPECT_EQ(finish.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    // Queue a new free on list 0 after finish has moved on to blocked list 1.
    for (size_t i = 0; i < 2; ++i)
      EXPECT_SUCCESS(urEnqueueEventsWait(queue, 0, nullptr, nullptr));
    uur::raii::Event freed;
    hook.pauseNextQuery = true;
    hook.operation = std::async(std::launch::async, [&] {
      return urEnqueueUSMFreeExp(queue, pool, allocation, 1, freeGate.ptr(),
                                 freed.ptr());
    });
    EXPECT_EQ(hook.queried.get_future().wait_for(std::chrono::seconds(1)),
              std::future_status::ready);
    EXPECT_EQ(zeEventHostSignal(zeFinishGate.get()), ZE_RESULT_SUCCESS);
    // Let earlier GPU work complete before installing the second gate, while
    // the free's paused submission still excludes finish's pool cleanup.
    EXPECT_SUCCESS(urEventWait(1, finishGateCompleted.ptr()));
    hook.resumeQueries();
    EXPECT_SUCCESS(hook.operation.get());
    auto status = finish.wait_for(std::chrono::seconds(1));
    EXPECT_EQ(status, std::future_status::ready);
    if (status != std::future_status::ready) {
      EXPECT_EQ(zeEventHostSignal(zeFreeGate.get()), ZE_RESULT_SUCCESS);
    }
    EXPECT_SUCCESS(finish.get());
    EXPECT_EQ(poolImpl->getTotalUsedSize(), used);

    EXPECT_EQ(zeEventHostSignal(zeFreeGate.get()), ZE_RESULT_SUCCESS);
    ASSERT_SUCCESS(urQueueFinish(queue));
    EXPECT_EQ(poolImpl->getTotalUsedSize(), 0u);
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

TEST_P(urKernelReclamationTest, CaptureQueryHoldsSubmissionLock) {
  checkCaptureQueryLock(false);
}

TEST_P(urKernelReclamationTest, CaptureSelectionHoldsSubmissionLock) {
  checkCaptureQueryLock(true);
}

TEST_P(urKernelReclamationTest, CaptureQueryExcludesEndOnPrimaryQueue) {
  checkCaptureQueryLock(false, true);
}

TEST_P(urKernelReclamationTest, FinishPreservesPendingDefaultPoolFree) {
  checkFinishPreservesPendingFree(false);
}

TEST_P(urKernelReclamationTest, FinishPreservesPendingExplicitPoolFree) {
  checkFinishPreservesPendingFree(true);
}

TEST_P(urKernelReclamationTest, CompletedNativeDependencyUsesRoundRobin) {
  auto zeEvent = createZeEvent(context, device);
  ASSERT_EQ(zeEventHostSignal(zeEvent.get()), ZE_RESULT_SUCCESS);
  uur::raii::Event dependency;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent.get()), context, nullptr,
      dependency.ptr()));
  checkDependencyRouting(dependency);
}

TEST_P(urKernelReclamationTest, RefreshWaitListRecomputesCaptureProvenance) {
  auto zeEvent = createZeEvent(context, device);
  uur::raii::Event dependency;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent.get()), context, nullptr,
      dependency.ptr()));
  CaptureQueryHook hook(platform);
  hook.pauseNextQuery = false;
  auto event = ur::level_zero::v2::v2_cast(dependency.get());
  ur::level_zero::v2::wait_list_view waitList(&event, 1);
  EXPECT_TRUE(waitList.mayCapture);

  ASSERT_EQ(zeEventHostSignal(zeEvent.get()), ZE_RESULT_SUCCESS);
  waitList.setHandles(&event);
  EXPECT_FALSE(waitList.mayCapture);
}

TEST_P(urKernelReclamationTest, CompletedCrossQueueDependencyUsesRoundRobin) {
  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
  uur::raii::Queue producer;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, producer.ptr()));
  uur::raii::Event dependency;
  {
    CaptureQueryHook hook(platform);
    hook.pauseNextQuery = false;
    ASSERT_SUCCESS(urEnqueueEventsWait(producer, 0, nullptr, dependency.ptr()));
  }
  ASSERT_SUCCESS(urEventWait(1, dependency.ptr()));
  checkDependencyRouting(dependency);
}

TEST_P(urKernelReclamationTest, PendingNativeDependencyUsesCaptureList) {
  auto zeEvent = createZeEvent(context, device);
  uur::raii::Event dependency;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeEvent.get()), context, nullptr,
      dependency.ptr()));
  checkDependencyRouting(dependency, true, zeEvent.get());
}

TEST_P(urKernelReclamationTest, PendingCrossQueueDependencyUsesRoundRobin) {
  if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    GTEST_SKIP()
        << "Command-list selection only applies to out-of-order queues.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
  uur::raii::Queue producer;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, producer.ptr()));
  auto zeGate = createZeEvent(context, device);
  ur_native_handle_t nativeQueue = 0;
  ASSERT_SUCCESS(urQueueGetNativeHandle(producer, nullptr, &nativeQueue));
  ze_event_handle_t gate = zeGate.get();
  ASSERT_EQ(
      zeCommandListAppendWaitOnEvents(
          reinterpret_cast<ze_command_list_handle_t>(nativeQueue), 1, &gate),
      ZE_RESULT_SUCCESS);
  uur::raii::Event dependency;
  auto result = urEnqueueEventsWait(producer, 0, nullptr, dependency.ptr());
  if (result != UR_RESULT_SUCCESS) {
    EXPECT_EQ(zeEventHostSignal(gate), ZE_RESULT_SUCCESS);
    ASSERT_SUCCESS(result);
  }
  checkDependencyRouting(dependency, false, gate);
}

TEST_P(urKernelReclamationTest, NativeHandleUsesCaptureList) {
  if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    GTEST_SKIP()
        << "Command-list selection only applies to out-of-order queues.";

  ur_native_handle_t nativeQueue = 0;
  ASSERT_SUCCESS(urQueueGetNativeHandle(queue, nullptr, &nativeQueue));
  CaptureQueryHook hook(platform);
  hook.pauseNextQuery = false;
  for (auto result : {ZE_RESULT_QUERY_FALSE, ZE_RESULT_QUERY_TRUE}) {
    hook.queryResult = result;
    ur_native_handle_t current = 0;
    ASSERT_SUCCESS(urQueueGetNativeHandle(queue, nullptr, &current));
    EXPECT_EQ(current, nativeQueue);
  }
}

TEST_P(urKernelReclamationTest, CaptureProvenancePropagatesAcrossQueues) {
  if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    GTEST_SKIP()
        << "Command-list selection only applies to out-of-order queues.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
  uur::raii::Queue producer;
  uur::raii::Queue fork;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, producer.ptr()));
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, fork.ptr()));
  uur::raii::Event captured;
  uur::raii::Event propagated;
  {
    CaptureQueryHook hook(platform);
    hook.pauseNextQuery = false;
    hook.queryResult = ZE_RESULT_QUERY_TRUE;
    ASSERT_SUCCESS(urEnqueueEventsWait(producer, 0, nullptr, captured.ptr()));
    hook.queryResult = ZE_RESULT_QUERY_FALSE;
    ASSERT_SUCCESS(
        urEnqueueEventsWait(fork, 1, captured.ptr(), propagated.ptr()));
  }
  checkDependencyRouting(captured, true);
  checkDependencyRouting(propagated, true);
}

TEST_P(urKernelReclamationTest, ReusableEventConcurrentSignalAndWait) {
  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
  uur::raii::Queue producer;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, producer.ptr()));
  ur_exp_event_desc_t desc{UR_STRUCTURE_TYPE_EXP_EVENT_DESC, nullptr, 0};
  uur::raii::Event event;
  UUR_ASSERT_SUCCESS_OR_UNSUPPORTED(
      urEventCreateExp(context, device, &desc, event.ptr()));
  if (!event)
    return;

  CaptureQueryHook hook(platform);
  hook.pauseNextQuery = false;
  ASSERT_SUCCESS(urEnqueueEventsWaitWithBarrierExt(producer, nullptr, 0,
                                                   nullptr, event.ptr()));
  std::promise<void> start;
  auto started = start.get_future().share();
  auto signal = std::async(std::launch::async, [&] {
    started.wait();
    for (size_t i = 0; i < 1000; ++i) {
      auto result = urEnqueueEventsWaitWithBarrierExt(producer, nullptr, 0,
                                                      nullptr, event.ptr());
      if (result != UR_RESULT_SUCCESS)
        return result;
    }
    return UR_RESULT_SUCCESS;
  });
  auto wait = std::async(std::launch::async, [&] {
    started.wait();
    for (size_t i = 0; i < 1000; ++i) {
      auto result = urEnqueueEventsWait(queue, 1, event.ptr(), nullptr);
      if (result != UR_RESULT_SUCCESS)
        return result;
    }
    return UR_RESULT_SUCCESS;
  });
  start.set_value();
  EXPECT_SUCCESS(signal.get());
  EXPECT_SUCCESS(wait.get());
  ASSERT_SUCCESS(urQueueFinish(producer));
  ASSERT_SUCCESS(urQueueFinish(queue));
}

TEST_P(urKernelReclamationTest,
       SynchronizeAtKernelLimitAllowsSameQueueSubmission) {
  if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    GTEST_SKIP() << "Independent lists require an out-of-order queue.";

  size_t globalSize = 1;
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  UUR_RETURN_ON_FATAL_FAILURE(fillOutOfOrderQueueToKernelLimit(kernels));

  auto zeGate = createZeEvent(context, device);
  ur_native_handle_t nativeQueue = 0;
  ASSERT_SUCCESS(urQueueGetNativeHandle(queue, nullptr, &nativeQueue));
  auto commandList = reinterpret_cast<ze_command_list_handle_t>(nativeQueue);
  ASSERT_EQ(zeCommandListHostSynchronize(commandList, UINT64_MAX),
            ZE_RESULT_SUCCESS);
  auto gate = zeGate.get();
  ASSERT_EQ(zeCommandListAppendWaitOnEvents(commandList, 1, &gate),
            ZE_RESULT_SUCCESS);

  auto launch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
        GetArgs(), nullptr, 0, nullptr, nullptr);
  });
  EXPECT_EQ(launch.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  auto unblock = std::async(std::launch::async, [&] {
    auto result = urEnqueueEventsWait(queue, 0, nullptr, nullptr);
    return std::pair{result, zeEventHostSignal(gate)};
  });
  auto status = unblock.wait_for(std::chrono::seconds(1));
  EXPECT_EQ(status, std::future_status::ready);
  // Release the gate even if a locking regression blocks the independent enqueue.
  if (status != std::future_status::ready) {
    EXPECT_EQ(zeEventHostSignal(gate), ZE_RESULT_SUCCESS);
  }
  auto [enqueueResult, signalResult] = unblock.get();
  EXPECT_SUCCESS(enqueueResult);
  EXPECT_EQ(signalResult, ZE_RESULT_SUCCESS);
  EXPECT_SUCCESS(launch.get());
  ASSERT_SUCCESS(urQueueFinish(queue));
}

TEST_P(urKernelReclamationTest,
       SynchronizeAtKernelLimitRechecksCaptureRouting) {
  if (!(getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    GTEST_SKIP() << "Independent lists require an out-of-order queue.";

  CaptureQueryHook hook(platform);
  hook.pauseNextQuery = false;
  size_t globalSize = 1;
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  UUR_RETURN_ON_FATAL_FAILURE(fillOutOfOrderQueueToKernelLimit(kernels));
  auto zeGate = createZeEvent(context, device);
  uur::raii::Event gate;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeGate.get()), context, nullptr,
      gate.ptr()));

  // Route a pending native dependency to list 1, then wrap selection back to it.
  hook.queryResult = ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
  ASSERT_SUCCESS(urEnqueueEventsWait(queue, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urEnqueueEventsWait(queue, 1, gate.ptr(), nullptr));
  for (size_t i = 0; i < 3; ++i)
    ASSERT_SUCCESS(urEnqueueEventsWait(queue, 0, nullptr, nullptr));
  hook.queryResult = ZE_RESULT_QUERY_FALSE;
  hook.extension.zeCommandListBeginGraphCaptureExp =
      [](ze_command_list_handle_t, void *) {
        CaptureQueryHook::active->queryResult = ZE_RESULT_QUERY_TRUE;
        return ZE_RESULT_SUCCESS;
      };

  auto launch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(),
        GetArgs(), nullptr, 0, nullptr, nullptr);
  });
  EXPECT_EQ(launch.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  auto beginCapture = std::async(
      std::launch::async, [&] { return urQueueBeginGraphCaptureExp(queue); });
  EXPECT_EQ(beginCapture.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_EQ(zeEventHostSignal(zeGate.get()), ZE_RESULT_SUCCESS);
  EXPECT_SUCCESS(beginCapture.get());
  EXPECT_SUCCESS(launch.get());

  ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
      queue, kernel, 1, nullptr, &globalSize, nullptr, GetNumArgs(), GetArgs(),
      nullptr, 0, nullptr, nullptr));
  uint32_t references = 0;
  ASSERT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  // Both launches must use list 0, including the one that reclaimed list 1.
  EXPECT_EQ(references, 2u);
  ASSERT_SUCCESS(urQueueFinish(queue));
}

TEST_P(urKernelReclamationTest, SynchronizeAtKernelLimit) {
  size_t global_size = 1;
  size_t global_offset = 0;
  const size_t numCommandLists =
      std::get<1>(GetParam()) & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE ? 4
                                                                            : 1;
  auto zeGate = createZeEvent(context, device);
  uur::raii::Event gate;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeGate.get()), context, nullptr,
      gate.ptr()));
  ur_queue_properties_t properties = {
      UR_STRUCTURE_TYPE_QUEUE_PROPERTIES, nullptr,
      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE |
          UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE};
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));

  // Fill each immediate list to the limit without blocking GPU progress on a
  // host signal.
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  for (auto &submittedKernel : kernels) {
    if (&submittedKernel == &kernels.back()) {
      // Reusing a kernel must not count towards the distinct-kernel limit.
      for (size_t i = 0; i < numCommandLists; ++i) {
        ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
            queue, kernels.front(), 1, &global_offset, &global_size, nullptr,
            GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
      }
      uint32_t references = 0;
      ASSERT_SUCCESS(urKernelGetInfo(kernels[1], UR_KERNEL_INFO_REFERENCE_COUNT,
                                     sizeof(references), &references, nullptr));
      EXPECT_EQ(references, numCommandLists + 1);
    }
    ASSERT_SUCCESS(
        urKernelCreate(program, kernel_name.c_str(), submittedKernel.ptr()));
    for (size_t i = 0; i < numCommandLists; ++i) {
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          queue, submittedKernel, 1, &global_offset, &global_size, nullptr,
          GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }

  uint32_t references = 0;
  ASSERT_SUCCESS(urKernelGetInfo(kernels.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, numCommandLists + 1);

  uur::raii::Event completed;
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(queue, 0, nullptr, completed.ptr()));
  ASSERT_SUCCESS(urEventWait(1, completed.ptr()));

  // The next launch on each list synchronizes and clears its retained kernels,
  // including the previous reference to the kernel being reused.
  ASSERT_SUCCESS(urEnqueueEventsWaitWithBarrier(queue, 1, gate.ptr(), nullptr));
  auto launch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        queue, kernels.front(), 1, &global_offset, &global_size, nullptr,
        GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr);
  });
  EXPECT_EQ(launch.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  // Routing a completed dependency must not take the producer's submission
  // lock while it synchronizes. Signal even on timeout.
  auto otherLaunch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        otherQueue, kernels.front(), 1, &global_offset, &global_size, nullptr,
        GetNumArgs(), GetArgs(), nullptr, 1, completed.ptr(), nullptr);
  });
  EXPECT_EQ(otherLaunch.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  ur_native_handle_t nativeQueue = 0;
  auto nativeLookup = std::async(std::launch::async, [&] {
    return urQueueGetNativeHandle(queue, nullptr, &nativeQueue);
  });
  EXPECT_EQ(nativeLookup.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_EQ(zeEventHostSignal(zeGate.get()), ZE_RESULT_SUCCESS);
  EXPECT_SUCCESS(nativeLookup.get());
  EXPECT_NE(nativeQueue, 0u);
  EXPECT_SUCCESS(otherLaunch.get());
  ASSERT_SUCCESS(launch.get());
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  for (size_t i = 1; i < numCommandLists; ++i) {
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        queue, kernels.front(), 1, &global_offset, &global_size, nullptr,
        GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
  }
  EXPECT_SUCCESS(urKernelGetInfo(kernels.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, numCommandLists + 1);
  EXPECT_SUCCESS(urKernelGetInfo(kernels[1], UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, 1u);
  EXPECT_SUCCESS(urKernelGetInfo(kernels.back(), UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, 1u);

  for (size_t i = 0; i < numCommandLists; ++i) {
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        queue, kernels.front(), 1, &global_offset, &global_size, nullptr,
        GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
  }
  EXPECT_SUCCESS(urKernelGetInfo(kernels.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, numCommandLists + 1);
  ASSERT_SUCCESS(urQueueFinish(queue));
  EXPECT_SUCCESS(urKernelGetInfo(kernels.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, 1u);
}

TEST_P(urKernelReclamationTest, SynchronizeAtKernelLimitPreservesArguments) {
  const size_t numCommandLists =
      std::get<1>(GetParam()) & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE ? 4
                                                                            : 1;
  size_t global_size = 1;
  size_t global_offset = 0;

  std::shared_ptr<std::vector<char>> fillBinary;
  UUR_RETURN_ON_FATAL_FAILURE(uur::KernelsEnvironment::instance->LoadSource(
      "fill", platform, fillBinary));
  uur::raii::Program fillProgram;
  UUR_RETURN_ON_FATAL_FAILURE(uur::KernelsEnvironment::instance->CreateProgram(
      platform, context, device, *fillBinary, nullptr, fillProgram.ptr()));
  ASSERT_SUCCESS(urProgramBuild(context, fillProgram, nullptr));
  const auto fillNames =
      uur::KernelsEnvironment::instance->GetEntryPointNames("fill");
  ASSERT_FALSE(fillNames.empty());
  uur::raii::Kernel sharedKernel;
  ASSERT_SUCCESS(urKernelCreate(fillProgram, fillNames.front().c_str(),
                                sharedKernel.ptr()));

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr,
                                      UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE};
  uur::raii::Queue otherQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &properties, otherQueue.ptr()));
  ur_queue_handle_t otherQueueHandle = otherQueue;
  ur_kernel_handle_t sharedKernelHandle = sharedKernel;
  uur::KernelLaunchHelper firstArgs(platform, context, sharedKernelHandle,
                                    queue);
  uur::KernelLaunchHelper secondArgs(platform, context, sharedKernelHandle,
                                     otherQueueHandle);
  uur::raii::Mem firstBuffer;
  uur::raii::Mem secondBuffer;
  constexpr uint32_t firstValue = 42;
  constexpr uint32_t secondValue = 43;
  UUR_RETURN_ON_FATAL_FAILURE(
      firstArgs.AddBuffer1DArg(sizeof(firstValue), firstBuffer.ptr(), nullptr));
  firstArgs.AddPodArg(firstValue);
  UUR_RETURN_ON_FATAL_FAILURE(secondArgs.AddBuffer1DArg(
      sizeof(secondValue), secondBuffer.ptr(), nullptr));
  secondArgs.AddPodArg(secondValue);

  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  for (auto &submittedKernel : kernels) {
    ASSERT_SUCCESS(
        urKernelCreate(program, kernel_name.c_str(), submittedKernel.ptr()));
    for (size_t i = 0; i < numCommandLists; ++i) {
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          queue, submittedKernel, 1, &global_offset, &global_size, nullptr,
          GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }

  auto zeGate = createZeEvent(context, device);
  uur::raii::Event gate;
  ASSERT_SUCCESS(urEventCreateWithNativeHandle(
      reinterpret_cast<ur_native_handle_t>(zeGate.get()), context, nullptr,
      gate.ptr()));
  ASSERT_SUCCESS(urEnqueueEventsWaitWithBarrier(queue, 1, gate.ptr(), nullptr));
  auto firstLaunch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        queue, sharedKernel, 1, &global_offset, &global_size, nullptr,
        firstArgs.GetNumArgs(), firstArgs.GetArgs(), nullptr, 0, nullptr,
        nullptr);
  });
  EXPECT_EQ(firstLaunch.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  auto secondLaunch = std::async(std::launch::async, [&] {
    return urEnqueueKernelLaunchWithArgsExp(
        otherQueue, sharedKernel, 1, &global_offset, &global_size, nullptr,
        secondArgs.GetNumArgs(), secondArgs.GetArgs(), nullptr, 0, nullptr,
        nullptr);
  });
  // Always release the gate so a locking regression fails without hanging.
  EXPECT_EQ(secondLaunch.wait_for(std::chrono::seconds(1)),
            std::future_status::ready);
  EXPECT_EQ(zeEventHostSignal(zeGate.get()), ZE_RESULT_SUCCESS);
  EXPECT_SUCCESS(secondLaunch.get());
  EXPECT_SUCCESS(firstLaunch.get());
  ASSERT_SUCCESS(urQueueFinish(queue));
  ASSERT_SUCCESS(urQueueFinish(otherQueue));
  uint32_t firstResult = 0;
  uint32_t secondResult = 0;
  ASSERT_SUCCESS(urEnqueueMemBufferRead(queue, firstBuffer, true, 0,
                                        sizeof(firstResult), &firstResult, 0,
                                        nullptr, nullptr));
  ASSERT_SUCCESS(urEnqueueMemBufferRead(otherQueue, secondBuffer, true, 0,
                                        sizeof(secondResult), &secondResult, 0,
                                        nullptr, nullptr));
  EXPECT_EQ(firstResult, firstValue);
  EXPECT_EQ(secondResult, secondValue);
}

TEST_P(urKernelReclamationTest, CapturedKernelsAreSynchronizedAtLimit) {
  ur_bool_t supported = false;
  ASSERT_SUCCESS(urDeviceGetInfo(
      device, UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP,
      sizeof(supported), &supported, nullptr));
  if (!supported)
    GTEST_SKIP() << "Graph capture is not supported.";

  const size_t numCommandLists =
      (getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE) ? 4 : 1;
  size_t global_size = 1;
  std::vector<uur::raii::Kernel> submitted(maxSubmittedKernels);
  for (auto &submittedKernel : submitted) {
    ASSERT_SUCCESS(
        urKernelCreate(program, kernel_name.c_str(), submittedKernel.ptr()));
    for (size_t i = 0; i < numCommandLists; ++i) {
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          queue, submittedKernel, 1, nullptr, &global_size, nullptr,
          GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }

  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels + 1);
  for (auto &capturedKernel : kernels) {
    ASSERT_SUCCESS(
        urKernelCreate(program, kernel_name.c_str(), capturedKernel.ptr()));
  }

  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(queue));
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    for (auto &capturedKernel : kernels) {
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          queue, capturedKernel, 1, nullptr, &global_size, nullptr,
          GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }
  uint32_t references = 0;
  ASSERT_SUCCESS(urKernelGetInfo(submitted.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, numCommandLists + 1);
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(queue, &graph));

  // All retained kernels share one set, so the limit reclaims captured ones too.
  for (size_t i = 0; i < numCommandLists; ++i) {
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        queue, kernel, 1, nullptr, &global_size, nullptr, GetNumArgs(),
        GetArgs(), nullptr, 0, nullptr, nullptr));
  }
  ASSERT_SUCCESS(urKernelGetInfo(submitted.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, 1u);
  ASSERT_SUCCESS(urKernelGetInfo(kernels.front(),
                                 UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  EXPECT_EQ(references, 1u);

  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  ASSERT_SUCCESS(urQueueFinish(queue));
}

TEST_P(urKernelReclamationTest,
       ImplicitlyCapturedKernelReleasedAtLimitCleanup) {
  ur_bool_t supported = false;
  ASSERT_SUCCESS(urDeviceGetInfo(
      device, UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP,
      sizeof(supported), &supported, nullptr));
  if (!supported)
    GTEST_SKIP() << "Graph capture is not supported.";

  ur_queue_properties_t properties = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                      nullptr, getQueueMode()};
  uur::raii::Queue primaryQueue;
  ASSERT_SUCCESS(
      urQueueCreate(context, device, &properties, primaryQueue.ptr()));
  ASSERT_SUCCESS(urQueueBeginGraphCaptureExp(primaryQueue));
  uur::raii::Event fork;
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 0, nullptr, fork.ptr()));

  size_t global_size = 1;
  uur::raii::Event joined;
  ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
      queue, kernel, 1, nullptr, &global_size, nullptr, GetNumArgs(), GetArgs(),
      nullptr, 1, fork.ptr(), joined.ptr()));
  bool capturing = false;
  ASSERT_SUCCESS(urQueueIsGraphCaptureEnabledExp(queue, &capturing));
  ASSERT_TRUE(capturing);
  ASSERT_SUCCESS(
      urEnqueueEventsWaitWithBarrier(primaryQueue, 1, joined.ptr(), nullptr));
  ur_exp_graph_handle_t graph = nullptr;
  ASSERT_SUCCESS(urQueueEndGraphCaptureExp(primaryQueue, &graph));

  const size_t numCommandLists =
      (getQueueMode() & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE) ? 4 : 1;
  std::vector<uur::raii::Kernel> kernels(maxSubmittedKernels);
  for (auto &submittedKernel : kernels) {
    ASSERT_SUCCESS(
        urKernelCreate(program, kernel_name.c_str(), submittedKernel.ptr()));
    for (size_t i = 0; i < numCommandLists; ++i) {
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          queue, submittedKernel, 1, nullptr, &global_size, nullptr,
          GetNumArgs(), GetArgs(), nullptr, 0, nullptr, nullptr));
    }
  }
  for (size_t i = 0; i < numCommandLists; ++i) {
    ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
        queue, kernels.front(), 1, nullptr, &global_size, nullptr, GetNumArgs(),
        GetArgs(), nullptr, 0, nullptr, nullptr));
  }

  uint32_t references = 0;
  ASSERT_SUCCESS(urKernelGetInfo(kernel, UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  // The implicitly captured kernel shares the same set and is reclaimed at the
  // limit along with the ordinary submissions.
  EXPECT_EQ(references, 1u);
  ASSERT_SUCCESS(urKernelGetInfo(kernels.back(), UR_KERNEL_INFO_REFERENCE_COUNT,
                                 sizeof(references), &references, nullptr));
  // kernels.back() is the launch recorded immediately after that reclaim, so it
  // is still retained until the next limit or queue finish.
  EXPECT_EQ(references, 2u);

  ASSERT_SUCCESS(urGraphDestroyExp(graph));
  ASSERT_SUCCESS(urQueueFinish(queue));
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
