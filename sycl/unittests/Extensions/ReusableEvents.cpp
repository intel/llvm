//===-- ReusableEvents.cpp --- Unit tests for reusable events extension --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <gtest/gtest.h>
#include <helpers/MockDeviceImage.hpp>
#include <helpers/MockKernelInfo.hpp>
#include <helpers/UrMock.hpp>
#include <sycl/sycl.hpp>

#include <sycl/ext/oneapi/experimental/reusable_events.hpp>

#include <condition_variable>
#include <future>
#include <mutex>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;

class TestKernel;
MOCK_INTEGRATION_HEADER(TestKernel)

namespace {

const auto DummyEventHandle = reinterpret_cast<ur_event_handle_t>(1u);
const auto DummyContextHandle = reinterpret_cast<ur_context_handle_t>(2u);
const auto DummyDeviceHandle = reinterpret_cast<ur_device_handle_t>(3u);

int UrEventCreateExp_counter = 0;
int UrEventRelease_counter = 0;
int RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter = 0;
int RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter = 0;
bool LastCreateHadLowPowerSyncDesc = false;
bool LastCreateHadProfilingFlag = false;

ur_result_t redefinedUrEventCreateExp(void *pParams) {
  auto params = *static_cast<ur_event_create_exp_params_t *>(pParams);
  **params.pphEvent = DummyEventHandle;
  EXPECT_EQ(*params.phContext, DummyContextHandle);

  const ur_exp_event_desc_t *desc = *params.ppEventDesc;
  LastCreateHadProfilingFlag = desc->flags & UR_EXP_EVENT_FLAG_ENABLE_PROFILING;
  for (const auto *base = static_cast<const ur_base_desc_t *>(desc->pNext);
       base; base = static_cast<const ur_base_desc_t *>(base->pNext)) {
    if (base->stype == UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC) {
      const auto *sync =
          reinterpret_cast<const ur_exp_event_sync_mode_desc_t *>(base);
      if (sync->flags & UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT)
        LastCreateHadLowPowerSyncDesc = true;
      break;
    }
  }

  UrEventCreateExp_counter++;

  return UR_RESULT_SUCCESS;
}

bool CheckUrEventReleaseHandle = true;

ur_result_t redefinedUrEventRelease(void *pParams) {
  auto params = *static_cast<ur_event_release_params_t *>(pParams);
  if (CheckUrEventReleaseHandle) {
    EXPECT_EQ(*params.phEvent, DummyEventHandle);
  }

  UrEventRelease_counter++;

  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrEventGetInfo(void *pParams) {
  auto params = *static_cast<ur_event_get_info_params_t *>(pParams);
  if (*params.ppropName == UR_EVENT_INFO_COMMAND_EXECUTION_STATUS) {
    auto *result = reinterpret_cast<ur_event_status_t *>(*params.ppPropValue);
    *result = UR_EVENT_STATUS_COMPLETE;
  } else if (*params.ppropName == UR_EVENT_INFO_CONTEXT) {
    auto *result = reinterpret_cast<ur_context_handle_t *>(*params.ppPropValue);
    *result = DummyContextHandle;
  }
  return UR_RESULT_SUCCESS;
}

uint32_t ExpectedNumEventsInWaitList = 0;

ur_result_t redefinedUrEnqueueEventsWaitWithBarrierExt_wait(void *pParams) {
  auto params =
      *static_cast<ur_enqueue_events_wait_with_barrier_ext_params_t *>(pParams);
  EXPECT_EQ(*params.pnumEventsInWaitList, ExpectedNumEventsInWaitList);
  for (uint32_t i = 0; i != *params.pnumEventsInWaitList; ++i) {
    EXPECT_EQ((*params.pphEventWaitList)[i], DummyEventHandle);
  }

  RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter++;

  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrEnqueueEventsWaitWithBarrierExt_signal(void *pParams) {
  auto params =
      *static_cast<ur_enqueue_events_wait_with_barrier_ext_params_t *>(pParams);
  EXPECT_EQ(DummyEventHandle, **params.pphEvent);
  EXPECT_EQ(*params.pnumEventsInWaitList, 0u);

  RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter++;

  return UR_RESULT_SUCCESS;
}

ur_result_t
redefinedUrEnqueueEventsWaitWithBarrierExt_signal_create_event(void *pParams) {
  auto params =
      *static_cast<ur_enqueue_events_wait_with_barrier_ext_params_t *>(pParams);
  **params.pphEvent = DummyEventHandle;
  EXPECT_EQ(*params.pnumEventsInWaitList, 0u);

  RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter++;

  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrEventGetProfilingInfo(void *pParams) {
  auto params = *static_cast<ur_event_get_profiling_info_params_t *>(pParams);
  if (*params.ppPropValue) {
    auto *result = reinterpret_cast<uint64_t *>(*params.ppPropValue);
    *result = 1000000; // 1ms in nanoseconds
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrEventGetProfilingInfoDistinctStartEnd(void *pParams) {
  auto params = *static_cast<ur_event_get_profiling_info_params_t *>(pParams);
  if (*params.ppPropValue)
    *static_cast<uint64_t *>(*params.ppPropValue) =
        *params.ppropName == UR_PROFILING_INFO_COMMAND_START ? 1 : 2;
  return UR_RESULT_SUCCESS;
}

bool ReusableEventsSupported = true;
bool EventProfilingSupported = true;

ur_result_t after_urDeviceGetInfo(void *pParams) {
  auto params = *static_cast<ur_device_get_info_params_t *>(pParams);
  switch (*params.ppropName) {
  case UR_DEVICE_INFO_REUSABLE_EVENTS_SUPPORT_EXP:
    if (*params.ppPropSizeRet)
      **params.ppPropSizeRet = sizeof(ur_bool_t);
    if (*params.ppPropValue)
      *static_cast<ur_bool_t *>(*params.ppPropValue) =
          ur_bool_t{ReusableEventsSupported};
    return UR_RESULT_SUCCESS;
  case UR_DEVICE_INFO_PER_EVENT_PROFILING_SUPPORT_EXP:
    if (*params.ppPropSizeRet)
      **params.ppPropSizeRet = sizeof(ur_bool_t);
    if (*params.ppPropValue)
      *static_cast<ur_bool_t *>(*params.ppPropValue) =
          ur_bool_t{EventProfilingSupported};
    return UR_RESULT_SUCCESS;
  case UR_DEVICE_INFO_TIMESTAMP_RECORDING_SUPPORT_EXP:
    if (*params.ppPropSizeRet)
      **params.ppPropSizeRet = sizeof(ur_bool_t);
    if (*params.ppPropValue)
      *static_cast<ur_bool_t *>(*params.ppPropValue) = ur_bool_t{true};
    return UR_RESULT_SUCCESS;
  default:
    return UR_RESULT_SUCCESS;
  }
}

ur_result_t redefinedUrContextCreate(void *pParams) {
  auto params = *static_cast<ur_context_create_params_t *>(pParams);
  **params.pphContext = DummyContextHandle;
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrContextRelease(void *pParams) {
  auto params = *static_cast<ur_context_release_params_t *>(pParams);
  EXPECT_EQ(*params.phContext, DummyContextHandle);
  return UR_RESULT_SUCCESS;
}

uint32_t ExpectedNumEventsInWaitListKernelLaunch = 0;

ur_result_t redefinedUrEnqueueKernelLaunchWithArgsExp(void *pParams) {
  auto params =
      *static_cast<ur_enqueue_kernel_launch_with_args_exp_params_t *>(pParams);
  EXPECT_EQ(*params.pnumEventsInWaitList,
            ExpectedNumEventsInWaitListKernelLaunch);
  for (uint32_t i = 0; i != *params.pnumEventsInWaitList; ++i) {
    EXPECT_EQ((*params.pphEventWaitList)[i], DummyEventHandle);
  }
  **params.pphEvent = DummyEventHandle;
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrDeviceGet(void *pParams) {
  auto params = *static_cast<ur_device_get_params_t *>(pParams);
  if (*params.ppNumDevices)
    **params.ppNumDevices = 2;
  if (*params.pphDevices && *params.pNumEntries > 0) {
    (*params.pphDevices)[0] = DummyDeviceHandle;
    (*params.pphDevices)[1] = DummyDeviceHandle;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedUrDeviceRelease(void *pParams) {
  auto params = *static_cast<ur_device_release_params_t *>(pParams);
  EXPECT_EQ(*params.phDevice, DummyDeviceHandle);
  return UR_RESULT_SUCCESS;
}

} // namespace

class ReusableEventsTest : public ::testing::Test {
protected:
  void SetUp() override {

    UrEventCreateExp_counter = 0;
    UrEventRelease_counter = 0;
    RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter = 0;
    RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter = 0;
    ExpectedNumEventsInWaitList = 0;
    ExpectedNumEventsInWaitListKernelLaunch = 0;
    CheckUrEventReleaseHandle = true;
    ReusableEventsSupported = true;
    LastCreateHadLowPowerSyncDesc = false;
    LastCreateHadProfilingFlag = false;

    mock::getCallbacks().set_replace_callback("urEventCreateExp",
                                              &redefinedUrEventCreateExp);
    mock::getCallbacks().set_replace_callback("urEventRelease",
                                              &redefinedUrEventRelease);
    mock::getCallbacks().set_replace_callback("urEventGetInfo",
                                              &redefinedUrEventGetInfo);
    mock::getCallbacks().set_replace_callback(
        "urEventGetProfilingInfo", &redefinedUrEventGetProfilingInfo);
    mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                            &after_urDeviceGetInfo);
    mock::getCallbacks().set_replace_callback("urContextCreate",
                                              &redefinedUrContextCreate);
    mock::getCallbacks().set_replace_callback("urContextRelease",
                                              &redefinedUrContextRelease);
    mock::getCallbacks().set_replace_callback(
        "urEnqueueEventsWaitWithBarrierExt",
        &redefinedUrEnqueueEventsWaitWithBarrierExt_wait);
    mock::getCallbacks().set_replace_callback(
        "urEnqueueKernelLaunchWithArgsExp",
        &redefinedUrEnqueueKernelLaunchWithArgsExp);
  }

  sycl::unittest::UrMock<> Mock;
};

// make_event with no parameters
TEST_F(ReusableEventsTest, MakeEventDefault) {
  {
    auto event = syclex::make_event();

    auto status = event.get_info<sycl::info::event::command_execution_status>();
    EXPECT_EQ(status, sycl::info::event_command_status::complete);
  }

  // make_event should not call UR.
  EXPECT_EQ(UrEventCreateExp_counter, 0);
  EXPECT_EQ(UrEventRelease_counter, 0);
}

// enqueue_wait_event
TEST_F(ReusableEventsTest, EnqueueWaitEvent) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  {
    auto event = syclex::make_event(Ctx);

    EXPECT_NO_THROW({ syclex::enqueue_wait_event(Queue, event); });
  }

  // Waiting for an event which was not enqueued for signaling should complete
  // immediately.
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter, 0);
  EXPECT_EQ(UrEventCreateExp_counter, 0);
  EXPECT_EQ(UrEventRelease_counter, 0);

  Queue.wait();
}

// enqueue_wait_events with vector
TEST_F(ReusableEventsTest, EnqueueWaitEvents) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  {
    auto event1 = syclex::make_event(Ctx);
    auto event2 = syclex::make_event(Ctx);
    std::vector<sycl::event> events{event1, event2};

    EXPECT_NO_THROW({ syclex::enqueue_wait_events(Queue, events); });
  }

  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter, 0);
  EXPECT_EQ(UrEventCreateExp_counter, 0);
  EXPECT_EQ(UrEventRelease_counter, 0);

  Queue.wait();
}

// enqueue_signal_event
TEST_F(ReusableEventsTest, EnqueueSignalEvent) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::in_order{}};

  {
    auto event = syclex::make_event(Ctx);

    EXPECT_NO_THROW({ syclex::enqueue_signal_event(Queue, event); });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);
    EXPECT_EQ(UrEventCreateExp_counter, 1);
    EXPECT_EQ(UrEventRelease_counter, 0);

    EXPECT_NO_THROW({ syclex::enqueue_signal_event(Queue, event); });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 2);
    EXPECT_EQ(UrEventCreateExp_counter, 1);
    EXPECT_EQ(UrEventRelease_counter, 0);
  }

  EXPECT_EQ(UrEventCreateExp_counter, 1);
  EXPECT_EQ(UrEventRelease_counter, 1);

  Queue.wait();
}

// enqueue_signal_event
TEST_F(ReusableEventsTest, EnqueueSignalEventReusableEventsNotSupported) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal_create_event);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::in_order{}};

  ReusableEventsSupported = false;

  {
    auto event = syclex::make_event(Ctx);

    EXPECT_NO_THROW({ syclex::enqueue_signal_event(Queue, event); });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);
    EXPECT_EQ(UrEventRelease_counter, 0);

    EXPECT_NO_THROW({ syclex::enqueue_signal_event(Queue, event); });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 2);
    EXPECT_EQ(UrEventRelease_counter, 1);
  }

  EXPECT_EQ(UrEventCreateExp_counter, 0);
  EXPECT_EQ(UrEventRelease_counter, 2);

  Queue.wait();
}

// enqueue_signal_event, enqueue_wait_event and enqueue_wait_events with an
// empty property list
TEST_F(ReusableEventsTest, EnqueueWithEmptyPropertyList) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue SignalQueue{Ctx, Dev, sycl::property::queue::in_order{}};
  sycl::queue WaitQueue{Ctx, Dev, sycl::property::queue::in_order{}};

  {
    auto Event = syclex::make_event(Ctx);

    EXPECT_NO_THROW({
      syclex::enqueue_signal_event(SignalQueue, Event, syclex::properties{});
    });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);
    EXPECT_EQ(UrEventCreateExp_counter, 1);
    EXPECT_EQ(UrEventRelease_counter, 0);

    mock::getCallbacks().set_replace_callback(
        "urEnqueueEventsWaitWithBarrierExt",
        &redefinedUrEnqueueEventsWaitWithBarrierExt_wait);
    ExpectedNumEventsInWaitList = 1;
    std::vector<sycl::event> Events{Event};

    EXPECT_NO_THROW({
      syclex::enqueue_wait_event(WaitQueue, Event, syclex::properties{});
    });
    EXPECT_NO_THROW({
      syclex::enqueue_wait_events(WaitQueue, Events, syclex::properties{});
    });

    EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter, 2);
    EXPECT_EQ(UrEventCreateExp_counter, 1);
  }

  EXPECT_EQ(UrEventRelease_counter, 1);

  SignalQueue.wait();
  WaitQueue.wait();
}

// Default event constructor
TEST_F(ReusableEventsTest, DefaultConstructor) {
  {
    // Default constructor is equivalent to make_event() per spec
    sycl::event event;

    auto status = event.get_info<sycl::info::event::command_execution_status>();
    EXPECT_EQ(status, sycl::info::event_command_status::complete);
  }

  EXPECT_EQ(UrEventCreateExp_counter, 0);
  EXPECT_EQ(UrEventRelease_counter, 0);
}

// Queue-returned event can be used with extension functions
TEST_F(ReusableEventsTest, QueueReturnedEvent) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  static sycl::unittest::MockDeviceImage DevImage =
      sycl::unittest::generateDefaultImage({"TestKernel"});
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage};

  auto event = Queue.submit(
      [&](sycl::handler &cgh) { cgh.single_task<TestKernel>([]() {}); });

  ExpectedNumEventsInWaitList = 1;

  // Queue-returned events are associated with the queue's context per spec;
  // verify the event is usable with extension wait functions
  EXPECT_NO_THROW({ syclex::enqueue_wait_event(Queue, event); });

  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter, 1);

  Queue.wait();
}

// Event with profiling can query profiling info
TEST_F(ReusableEventsTest, ProfilingInfoQuery) {
  sycl::device Dev;
  sycl::platform Plt = Dev.get_platform();

  sycl::context Ctx{Dev};
  syclex::properties PropList{syclex::enable_profiling{true}};
  auto event = syclex::make_event(Ctx, PropList);
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::in_order{}};

  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  // Should be able to query profiling info
  EXPECT_NO_THROW({
    auto submit_time =
        event.get_profiling_info<sycl::info::event_profiling::command_submit>();
    auto start_time =
        event.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end_time =
        event.get_profiling_info<sycl::info::event_profiling::command_end>();
    (void)submit_time;
    (void)start_time;
    (void)end_time;
  });
}

// Event can be used in depends_on
TEST_F(ReusableEventsTest, EventInDependsOn) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  static sycl::unittest::MockDeviceImage DevImage =
      sycl::unittest::generateDefaultImage({"TestKernel"});
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, event);

  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);

  ExpectedNumEventsInWaitListKernelLaunch = 1;

  EXPECT_NO_THROW({
    Queue.submit([&](sycl::handler &cgh) {
      cgh.depends_on(event);
      cgh.single_task<TestKernel>([]() {});
    });
  });

  Queue.wait();
}

// event::get_wait_list on a command that depends on an event which has been
// reassociated since: the list still contains the event, and the event
// represents its new command
TEST_F(ReusableEventsTest, GetWaitListIncludesReassociatedDependency) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue SignalQueue{Ctx, Dev, sycl::property::queue::in_order{}};
  // Out-of-order, so that the command keeps its dependencies for
  // get_wait_list.
  sycl::queue Queue{Ctx, Dev};

  static sycl::unittest::MockDeviceImage DevImage =
      sycl::unittest::generateDefaultImage({"TestKernel"});
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage};

  sycl::event Event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(SignalQueue, Event);
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);

  // The command C depends on the first signal of Event.
  ExpectedNumEventsInWaitListKernelLaunch = 1;
  sycl::event C = Queue.submit([&](sycl::handler &cgh) {
    cgh.depends_on(Event);
    cgh.single_task<TestKernel>([]() {});
  });

  // Reassociate Event with a new command after C has been submitted.
  syclex::enqueue_signal_event(SignalQueue, Event);
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 2);

  // C's wait list still contains Event. It is the same event object, so it
  // represents the command it is associated with now, the second signal.
  std::vector<sycl::event> WaitList = C.get_wait_list();
  ASSERT_EQ(WaitList.size(), 1u);
  EXPECT_EQ(WaitList[0], Event);
  EXPECT_EQ(WaitList[0].get_info<sycl::info::event::command_execution_status>(),
            Event.get_info<sycl::info::event::command_execution_status>());

  Queue.wait();
  SignalQueue.wait();
}

// enqueue_signal_event replaces the wait list of the event: after the event
// is reassociated with a new command, event::get_wait_list does not return
// the dependencies of the command it was associated with before.
TEST_F(ReusableEventsTest, SignalEventReplacesWaitList) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  // Out-of-order, so that the kernel event keeps its dependencies for
  // get_wait_list.
  sycl::queue Queue{Ctx, Dev};
  sycl::queue SignalQueue{Ctx, Dev, sycl::property::queue::in_order{}};

  static sycl::unittest::MockDeviceImage DevImage =
      sycl::unittest::generateDefaultImage({"TestKernel"});
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage};

  sycl::event A = Queue.submit(
      [&](sycl::handler &cgh) { cgh.single_task<TestKernel>([]() {}); });
  ExpectedNumEventsInWaitListKernelLaunch = 1;
  sycl::event B = Queue.submit([&](sycl::handler &cgh) {
    cgh.depends_on(A);
    cgh.single_task<TestKernel>([]() {});
  });
  ASSERT_EQ(B.get_wait_list().size(), 1u);
  EXPECT_EQ(B.get_wait_list()[0], A);

  // Reassociate B with a signal on an in-order queue. Its wait list is now
  // the signal's, which has no dependencies.
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  syclex::enqueue_signal_event(SignalQueue, B);
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);
  EXPECT_TRUE(B.get_wait_list().empty());

  Queue.wait();
  SignalQueue.wait();
}

// A signal acts as a barrier on an out-of-order queue. The backend does not
// order host tasks, so a host task submitted later must depend on the signal.
TEST_F(ReusableEventsTest, HostTaskAfterSignalOnOutOfOrderQueue) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  sycl::event Event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, Event);
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);

  // Block the host task, so that it still has its dependencies when its wait
  // list is read.
  std::promise<void> Release;
  sycl::event HostTask = Queue.submit([&](sycl::handler &cgh) {
    cgh.host_task([&] { Release.get_future().wait(); });
  });
  std::vector<sycl::event> WaitList = HostTask.get_wait_list();
  Release.set_value();
  Queue.wait();

  ASSERT_EQ(WaitList.size(), 1u);
  EXPECT_EQ(WaitList[0], Event);
}

// enqueue_signal_event on the event of a kernel held by the runtime behind a
// host task throws, and leaves the event and its wait list unchanged. Once the
// kernel has been submitted to the backend, the event can be signaled, and
// its wait list is replaced.
TEST_F(ReusableEventsTest, SignalEventOfHeldCommandThrows) {
  // The host task waits for a helper barrier, whose backend event comes from
  // the default mock rather than DummyEventHandle.
  CheckUrEventReleaseHandle = false;
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::in_order{}};
  sycl::queue SignalQueue{Ctx, Dev, sycl::property::queue::in_order{}};

  static sycl::unittest::MockDeviceImage DevImage =
      sycl::unittest::generateDefaultImage({"TestKernel"});
  static sycl::unittest::MockDeviceImageArray<1> DevImageArray = {&DevImage};

  std::mutex CvMutex;
  std::condition_variable Cv;
  bool ready = false;
  Queue.submit([&](sycl::handler &cgh) {
    cgh.host_task([&] {
      std::unique_lock<std::mutex> lk(CvMutex);
      Cv.wait(lk, [&ready] { return ready; });
    });
  });
  // Held by the runtime until the host task completes; depends on it.
  sycl::event Kernel = Queue.submit(
      [&](sycl::handler &cgh) { cgh.single_task<TestKernel>([]() {}); });
  ASSERT_EQ(Kernel.get_wait_list().size(), 1u);

  try {
    syclex::enqueue_signal_event(SignalQueue, Kernel);
    ADD_FAILURE() << "expected an exception";
  } catch (const sycl::exception &Ex) {
    EXPECT_EQ(Ex.code(), sycl::errc::invalid);
  }
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 0);
  EXPECT_EQ(Kernel.get_wait_list().size(), 1u);

  {
    std::unique_lock<std::mutex> lk(CvMutex);
    ready = true;
  }
  Cv.notify_one();
  Queue.wait();

  // Submitted to the backend now: the signal succeeds and replaces the wait
  // list.
  EXPECT_NO_THROW(syclex::enqueue_signal_event(SignalQueue, Kernel));
  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_signal_counter, 1);
  EXPECT_TRUE(Kernel.get_wait_list().empty());

  SignalQueue.wait();
}

// Cross-context event with wait.
// Current limitation is that the cross-context wait
// is not supported.
TEST_F(ReusableEventsTest, CrossContextEventWait) {
  mock::getCallbacks().set_replace_callback("urDeviceGet",
                                            &redefinedUrDeviceGet);
  mock::getCallbacks().set_replace_callback("urDeviceRelease",
                                            &redefinedUrDeviceRelease);

  sycl::platform Plt = sycl::platform();
  auto Devices = Plt.get_devices();

  if (Devices.size() < 2) {
    GTEST_SKIP() << "Need at least 2 devices for this test";
  }

  const sycl::device Dev1 = Devices[0];
  const sycl::device Dev2 = Devices[1];
  sycl::context Ctx1{Dev1};
  sycl::context Ctx2{Dev2};

  sycl::queue Queue1{Ctx1, Dev1};
  sycl::queue Queue2{Ctx2, Dev2};

  auto event = syclex::make_event(Ctx1);

  bool exception = false;

  // Current limitation is that an event from different context
  // cannot be used with enqueue_wait_event
  try {
    syclex::enqueue_wait_event(Queue2, event);
  } catch (sycl::exception const &e) {
    exception = true;
    EXPECT_EQ(e.code(), sycl::errc::invalid);
    EXPECT_STREQ(e.what(), "Event context must match the queue context.");
  }

  EXPECT_TRUE(exception);

  Queue1.wait();
  Queue2.wait();
}

// Cross-context events with wait (multiple events).
// Current limitation is that the cross-context wait
// is not supported.
TEST_F(ReusableEventsTest, CrossContextEventsWait) {
  mock::getCallbacks().set_replace_callback("urDeviceGet",
                                            &redefinedUrDeviceGet);
  mock::getCallbacks().set_replace_callback("urDeviceRelease",
                                            &redefinedUrDeviceRelease);

  sycl::platform Plt = sycl::platform();
  auto Devices = Plt.get_devices();

  if (Devices.size() < 2) {
    GTEST_SKIP() << "Need at least 2 devices for this test";
  }

  const sycl::device Dev1 = Devices[0];
  const sycl::device Dev2 = Devices[1];
  sycl::context Ctx1{Dev1};
  sycl::context Ctx2{Dev2};

  sycl::queue Queue{Ctx1, Dev1};

  // Check if the exception is thrown if one of the events
  // has different context than the queue.
  auto event1 = syclex::make_event(Ctx1);
  auto event2 = syclex::make_event(Ctx2);

  std::vector<sycl::event> events{event1, event2};

  bool exception = false;

  // Current limitation is that an event from different context
  // cannot be used with enqueue_wait_event
  try {
    syclex::enqueue_wait_events(Queue, events);
  } catch (sycl::exception const &e) {
    exception = true;
    EXPECT_EQ(e.code(), sycl::errc::invalid);
    EXPECT_STREQ(e.what(), "Event context must match the queue context.");
  }

  EXPECT_TRUE(exception);

  Queue.wait();
}

// Cross-context make_event and signal event - not allowed
TEST_F(ReusableEventsTest, CrossContextMakeEventSignalEvent) {
  mock::getCallbacks().set_replace_callback("urDeviceGet",
                                            &redefinedUrDeviceGet);
  mock::getCallbacks().set_replace_callback("urDeviceRelease",
                                            &redefinedUrDeviceRelease);

  sycl::platform Plt = sycl::platform();
  auto Devices = Plt.get_devices();

  if (Devices.size() < 2) {
    GTEST_SKIP() << "Need at least 2 devices for this test";
  }

  const sycl::device Dev1 = Devices[0];
  const sycl::device Dev2 = Devices[1];
  sycl::context Ctx1{Dev1};
  sycl::context Ctx2{Dev2};

  sycl::queue Queue1{Ctx1, Dev1};

  auto event = syclex::make_event(Ctx2);

  bool exception = false;

  try {
    syclex::enqueue_signal_event(Queue1, event);
  } catch (sycl::exception const &e) {
    exception = true;
    EXPECT_EQ(e.code(), sycl::errc::invalid);
    EXPECT_STREQ(e.what(), "Event context must match the queue context.");
  }

  EXPECT_TRUE(exception);

  Queue1.wait();
}

// Empty event vector wait
TEST_F(ReusableEventsTest, EmptyEventVectorWait) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  std::vector<sycl::event> empty_events;

  EXPECT_NO_THROW({ syclex::enqueue_wait_events(Queue, empty_events); });

  EXPECT_EQ(RedefinedUrEnqueueEventsWaitWithBarrierExt_wait_counter, 0);

  Queue.wait();
}

TEST_F(ReusableEventsTest, LowPowerEventModeChainsSyncModeDesc) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  syclex::properties PropList{
      syclex::event_mode{syclex::event_mode_enum::low_power}};
  auto event = syclex::make_event(Ctx, PropList);

  syclex::enqueue_signal_event(Queue, event);

  EXPECT_EQ(UrEventCreateExp_counter, 1);
  EXPECT_TRUE(LastCreateHadLowPowerSyncDesc);

  Queue.wait();
}

TEST_F(ReusableEventsTest, NoneEventModeDoesNotChainSyncModeDesc) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  syclex::properties PropList{
      syclex::event_mode{syclex::event_mode_enum::none}};
  auto event = syclex::make_event(Ctx, PropList);
  syclex::enqueue_signal_event(Queue, event);

  EXPECT_EQ(UrEventCreateExp_counter, 1);
  EXPECT_FALSE(LastCreateHadLowPowerSyncDesc);

  Queue.wait();
}

TEST_F(ReusableEventsTest, MakeEventLowPowerWithoutPropertiesList) {
  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      &redefinedUrEnqueueEventsWaitWithBarrierExt_signal);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  auto event = syclex::make_event(
      Ctx, syclex::event_mode{syclex::event_mode_enum::low_power});
  syclex::enqueue_signal_event(Queue, event);

  EXPECT_EQ(UrEventCreateExp_counter, 1);
  EXPECT_TRUE(LastCreateHadLowPowerSyncDesc);
  Queue.wait();
}

// Queue with enable_profiling property
TEST_F(ReusableEventsTest, QueueWithProfilingProperty) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::enable_profiling{}};

  auto event = syclex::make_event(Ctx);

  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  // Event should capture profiling info because queue has profiling enabled
  EXPECT_NO_THROW({
    auto end_time =
        event.get_profiling_info<sycl::info::event_profiling::command_end>();
    (void)end_time;
  });
}

// The backend event created at the first signal inherits the queue's profiling.
TEST_F(ReusableEventsTest, SignalOnProfilingQueueCreatesProfilingBackendEvent) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::enable_profiling{}};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, event);

  EXPECT_TRUE(LastCreateHadProfilingFlag);
  Queue.wait();
}

// Signaling on a queue without profiling gives no profiling information.
TEST_F(ReusableEventsTest, SignalOnNonProfilingQueueHasNoProfilingInfo) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  try {
    event.get_profiling_info<sycl::info::event_profiling::command_end>();
    ADD_FAILURE() << "expected an exception";
  } catch (const sycl::exception &e) {
    EXPECT_EQ(e.code(), sycl::errc::invalid);
  }
}

// The start and end timestamps of a signal both represent its completion.
TEST_F(ReusableEventsTest, SignalStartAndEndTimestampsAreEqual) {
  mock::getCallbacks().set_replace_callback(
      "urEventGetProfilingInfo",
      &redefinedUrEventGetProfilingInfoDistinctStartEnd);
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::enable_profiling{}};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  auto Start =
      event.get_profiling_info<sycl::info::event_profiling::command_start>();
  auto End =
      event.get_profiling_info<sycl::info::event_profiling::command_end>();
  EXPECT_EQ(Start, End);
}

// A profiling tag event signaled again on a queue without profiling loses its
// profiling information.
TEST_F(ReusableEventsTest, ResignalProfilingTagOnNonProfilingQueue) {
  CheckUrEventReleaseHandle = false;
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev, sycl::property::queue::in_order{}};

  sycl::event event = syclex::submit_profiling_tag(Queue);
  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  try {
    event.get_profiling_info<sycl::info::event_profiling::command_end>();
    ADD_FAILURE() << "expected an exception";
  } catch (const sycl::exception &e) {
    EXPECT_EQ(e.code(), sycl::errc::invalid);
  }
}

// Profiling availability belongs to each signal: an earlier signal on a
// profiling queue does not carry over to a signal on a non-profiling queue.
TEST_F(ReusableEventsTest, SignalOnProfilingThenNonProfilingQueue) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue ProfilingQueue{Ctx, Dev,
                             sycl::property::queue::enable_profiling{}};
  sycl::queue Queue{Ctx, Dev};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(ProfilingQueue, event);
  event.wait();

  EXPECT_NO_THROW(
      event.get_profiling_info<sycl::info::event_profiling::command_end>());

  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  try {
    event.get_profiling_info<sycl::info::event_profiling::command_end>();
    ADD_FAILURE() << "expected an exception";
  } catch (const sycl::exception &e) {
    EXPECT_EQ(e.code(), sycl::errc::invalid);
  }
}

// A signal on a profiling queue has profiling information even if an earlier
// signal on a non-profiling queue did not.
TEST_F(ReusableEventsTest, SignalOnNonProfilingThenProfilingQueue) {
  sycl::platform Plt = sycl::platform();
  const sycl::device Dev = Plt.get_devices()[0];
  sycl::context Ctx{Dev};
  sycl::queue Queue{Ctx, Dev};
  sycl::queue ProfilingQueue{Ctx, Dev,
                             sycl::property::queue::enable_profiling{}};

  auto event = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Queue, event);
  event.wait();

  try {
    event.get_profiling_info<sycl::info::event_profiling::command_end>();
    ADD_FAILURE() << "expected an exception";
  } catch (const sycl::exception &e) {
    EXPECT_EQ(e.code(), sycl::errc::invalid);
  }

  syclex::enqueue_signal_event(ProfilingQueue, event);
  event.wait();

  EXPECT_NO_THROW(
      event.get_profiling_info<sycl::info::event_profiling::command_end>());
}
