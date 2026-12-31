// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %with-v1 ZE_ENABLE_TRACING_LAYER=1 UR_L0_USE_IMMEDIATE_COMMANDLISTS=2 UR_L0_USE_COPY_ENGINE=1 ./command_list_reuse-test
// UNSUPPORTED: static-link
// UNSUPPORTED: windows
// REQUIRES: v1

// Main and link copy engines belong to different queue groups but share one
// cache of command-lists. Checks that a cached command-list stays in its queue
// group and that a queue-wide barrier reaches the native queue with pending
// work.
//
// UR_L0_USE_IMMEDIATE_COMMANDLISTS=2 gives each thread its own native queues.
// UR_QUEUE_FLAG_SUBMISSION_BATCHED selects regular command-lists.
// UR_L0_USE_COPY_ENGINE=1 enables the link copy engines, which are not used by
// default with immediate command-lists.

#include "ze_helpers.hpp"
#include "ze_tracer_common.hpp"
#include <uur/raii.h>

#include <algorithm>
#include <memory>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::unordered_map<ze_command_list_handle_t, uint32_t> ListOrdinals;
std::unordered_map<ze_command_queue_handle_t, uint32_t> QueueOrdinals;
std::vector<std::pair<ze_command_queue_handle_t, ze_command_list_handle_t>>
    Submissions;

void ZE_APICALL onListCreated(ze_command_list_create_params_t *Params,
                              ze_result_t Result, void *, void **) {
  if (Result == ZE_RESULT_SUCCESS)
    ListOrdinals[**Params->pphCommandList] =
        (*Params->pdesc)->commandQueueGroupOrdinal;
}

void ZE_APICALL onQueueCreated(ze_command_queue_create_params_t *Params,
                               ze_result_t Result, void *, void **) {
  if (Result == ZE_RESULT_SUCCESS)
    QueueOrdinals[**Params->pphCommandQueue] = (*Params->pdesc)->ordinal;
}

void ZE_APICALL
onExecuteLists(ze_command_queue_execute_command_lists_params_t *Params,
               ze_result_t, void *, void **) {
  for (uint32_t I = 0; I < *Params->pnumCommandLists; ++I)
    Submissions.emplace_back(*Params->phCommandQueue,
                             (*Params->pphCommandLists)[I]);
}

struct urCommandListReuseTest : uur::urContextTest {
  void SetUp() override {
    UUR_RETURN_ON_FATAL_FAILURE(urContextTest::SetUp());

    ur_native_handle_t NativeDevice;
    ASSERT_SUCCESS(urDeviceGetNativeHandle(device, &NativeDevice));
    auto ZeDevice = reinterpret_cast<ze_device_handle_t>(NativeDevice);
    uint32_t NumGroups = 0;
    ASSERT_EQ(
        zeDeviceGetCommandQueueGroupProperties(ZeDevice, &NumGroups, nullptr),
        ZE_RESULT_SUCCESS);
    ze_command_queue_group_properties_t GroupProperties{};
    GroupProperties.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    std::vector<ze_command_queue_group_properties_t> Groups(NumGroups,
                                                            GroupProperties);
    ASSERT_EQ(zeDeviceGetCommandQueueGroupProperties(ZeDevice, &NumGroups,
                                                     Groups.data()),
              ZE_RESULT_SUCCESS);
    NumCopyGroups =
        std::count_if(Groups.begin(), Groups.end(), [](const auto &Group) {
          return (Group.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                 !(Group.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);
        });
    if (NumCopyGroups == 0) {
      GTEST_SKIP() << "A copy engine is required.";
    }

    ASSERT_SUCCESS(
        urUSMHostAlloc(context, nullptr, nullptr, AllocationSize, &Src));
    ASSERT_SUCCESS(urUSMDeviceAlloc(context, device, nullptr, nullptr,
                                    MaxCopies * AllocationSize, &Dst));

    ListOrdinals.clear();
    QueueOrdinals.clear();
    Submissions.clear();
    zel_core_callbacks_t Prologues{};
    Prologues.CommandQueue.pfnExecuteCommandListsCb = onExecuteLists;
    zel_core_callbacks_t Epilogues{};
    Epilogues.CommandList.pfnCreateCb = onListCreated;
    Epilogues.CommandQueue.pfnCreateCb = onQueueCreated;
    Tracer = enableTracing(std::move(Prologues), std::move(Epilogues));
    ASSERT_NE(Tracer, nullptr);
  }

  void TearDown() override {
    if (Tracer) {
      EXPECT_EQ(zelTracerSetEnabled(Tracer.get(), false), ZE_RESULT_SUCCESS);
      Tracer.reset();
    }
    if (Dst) {
      EXPECT_SUCCESS(urUSMFree(context, Dst));
    }
    if (Src) {
      EXPECT_SUCCESS(urUSMFree(context, Src));
    }
    UUR_RETURN_ON_FATAL_FAILURE(urContextTest::TearDown());
  }

  void createQueue(uur::raii::Queue &Queue) {
    ur_queue_properties_t Properties{
        UR_STRUCTURE_TYPE_QUEUE_PROPERTIES, nullptr,
        UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE |
            UR_QUEUE_FLAG_SUBMISSION_BATCHED};
    ASSERT_SUCCESS(urQueueCreate(context, device, &Properties, Queue.ptr()));
  }

  // The copies are not ordered, so each one writes to its own part of Dst.
  void enqueueCopy(ur_queue_handle_t Queue, uint32_t NumEvents = 0,
                   const ur_event_handle_t *WaitList = nullptr) {
    void *CopyDst = static_cast<char *>(Dst) + NumCopies++ * AllocationSize;
    ASSERT_SUCCESS(urEnqueueUSMMemcpy(Queue, false, CopyDst, Src,
                                      AllocationSize, NumEvents, WaitList,
                                      nullptr));
  }

  void expectMatchingOrdinals() {
    ASSERT_FALSE(Submissions.empty());
    for (const auto &[Queue, List] : Submissions)
      EXPECT_EQ(ListOrdinals.at(List), QueueOrdinals.at(Queue));
  }

  void testBarrierReachesPendingCopy(bool FromOtherThread) {
    uur::raii::Queue Queue;
    UUR_RETURN_ON_FATAL_FAILURE(createQueue(Queue));

    // Keep the copy pending until the barrier is enqueued.
    auto ZeEvent = createZeEvent(context, device);
    ur_event_native_properties_t Properties{
        UR_STRUCTURE_TYPE_EVENT_NATIVE_PROPERTIES, nullptr, false};
    uur::raii::Event Pending;
    ASSERT_SUCCESS(urEventCreateWithNativeHandle(
        reinterpret_cast<ur_native_handle_t>(ZeEvent.get()), context,
        &Properties, Pending.ptr()));
    UUR_RETURN_ON_FATAL_FAILURE(enqueueCopy(Queue, 1, Pending.ptr()));

    ur_result_t Result = UR_RESULT_ERROR_UNKNOWN;
    auto EnqueueBarrier = [&] {
      Result = urEnqueueEventsWaitWithBarrier(Queue, 0, nullptr, nullptr);
    };
    if (FromOtherThread) {
      std::thread(EnqueueBarrier).join();
    } else {
      EnqueueBarrier();
    }
    EXPECT_SUCCESS(Result);
    ASSERT_EQ(zeEventHostSignal(ZeEvent.get()), ZE_RESULT_SUCCESS);
    ASSERT_SUCCESS(urQueueFinish(Queue));

    // The copy is submitted first, so the rest comes from the barrier.
    ASSERT_GE(Submissions.size(), 2u);
    const auto CopyQueue = Submissions.front().first;
    EXPECT_TRUE(std::any_of(
        Submissions.begin() + 1, Submissions.end(),
        [&](const auto &Submission) { return Submission.first == CopyQueue; }));
    expectMatchingOrdinals();
  }

  static constexpr size_t AllocationSize = 1024;
  static constexpr size_t MaxCopies = 3;
  size_t NumCopies = 0;
  size_t NumCopyGroups = 0;
  std::shared_ptr<_zel_tracer_handle_t> Tracer;
  void *Src = nullptr;
  void *Dst = nullptr;
};

} // namespace

UUR_INSTANTIATE_DEVICE_TEST_SUITE(urCommandListReuseTest);

TEST_P(urCommandListReuseTest, CachedListStaysInItsQueueGroup) {
  if (NumCopyGroups < 2) {
    GTEST_SKIP() << "Main and link copy engines are required.";
  }

  uur::raii::Queue A, B;
  UUR_RETURN_ON_FATAL_FAILURE(createQueue(A));
  UUR_RETURN_ON_FATAL_FAILURE(createQueue(B));

  // Each queue starts on the main copy engine. Finishing B caches its list
  // while A's next copy is due on a link copy engine.
  UUR_RETURN_ON_FATAL_FAILURE(enqueueCopy(A));
  UUR_RETURN_ON_FATAL_FAILURE(enqueueCopy(B));
  ASSERT_SUCCESS(urQueueFinish(B));
  UUR_RETURN_ON_FATAL_FAILURE(enqueueCopy(A));
  ASSERT_SUCCESS(urQueueFinish(A));

  expectMatchingOrdinals();
}

TEST_P(urCommandListReuseTest, QueueWideBarrierReachesPendingCopy) {
  testBarrierReachesPendingCopy(false /*FromOtherThread*/);
}

TEST_P(urCommandListReuseTest, QueueWideBarrierReachesCopyOfOtherThread) {
  testBarrierReachesPendingCopy(true /*FromOtherThread*/);
}
