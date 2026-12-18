//==------------ HostTaskAndBarrier.cpp --- Scheduler unit tests------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SchedulerTest.hpp"
#include "SchedulerTestUtils.hpp"

#include <helpers/ScopedEnvVar.hpp>
#include <helpers/TestKernel.hpp>
#include <helpers/UrMock.hpp>

#include <detail/global_handler.hpp>

#include <algorithm>
#include <atomic>
#include <future>
#include <mutex>
#include <vector>

namespace {
using namespace sycl;
using EventImplPtr = std::shared_ptr<sycl::detail::event_impl>;

constexpr auto DisableCleanupName = "SYCL_DISABLE_EXECUTION_GRAPH_CLEANUP";

class TestQueueImpl : public sycl::detail::queue_impl {
public:
  TestQueueImpl(sycl::detail::context_impl &SyclContext,
                sycl::detail::device_impl &Dev)
      : sycl::detail::queue_impl(Dev, SyclContext,
                                 SyclContext.get_async_handler(), {},
                                 sycl::detail::queue_impl::private_tag{}) {}
  using sycl::detail::queue_impl::MDefaultGraphDeps;
  using sycl::detail::queue_impl::MExtGraphDeps;
  using sycl::detail::queue_impl::MMutex;
};

enum TestCGType { KERNEL_TASK, HOST_TASK, BARRIER };

// The UR events of the barriers enqueued to the backend. They report
// UR_EVENT_STATUS_RUNNING while BarriersRunning is set, and
// UR_EVENT_STATUS_COMPLETE otherwise. The status query itself fails while
// BarrierStatusQueryFails is set.
std::mutex BarrierHandlesMutex;
std::vector<ur_event_handle_t> BarrierHandles;
std::atomic<bool> BarriersRunning{false};
std::atomic<bool> BarrierStatusQueryFails{false};

ur_result_t redefinedEnqueueEventsWaitWithBarrierExt(void *pParams) {
  auto Params =
      *static_cast<ur_enqueue_events_wait_with_barrier_ext_params_t *>(pParams);
  if (*Params.pphEvent) {
    std::lock_guard<std::mutex> Lock{BarrierHandlesMutex};
    BarrierHandles.push_back(**Params.pphEvent);
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t redefinedEventGetInfo(void *pParams) {
  auto Params = *static_cast<ur_event_get_info_params_t *>(pParams);
  if (*Params.ppropName != UR_EVENT_INFO_COMMAND_EXECUTION_STATUS ||
      !*Params.ppPropValue)
    return UR_RESULT_SUCCESS;
  std::lock_guard<std::mutex> Lock{BarrierHandlesMutex};
  if (std::find(BarrierHandles.begin(), BarrierHandles.end(),
                *Params.phEvent) == BarrierHandles.end())
    return UR_RESULT_SUCCESS;
  if (BarrierStatusQueryFails)
    return UR_RESULT_ERROR_DEVICE_LOST;
  *static_cast<ur_event_status_t *>(*Params.ppPropValue) =
      BarriersRunning ? UR_EVENT_STATUS_RUNNING : UR_EVENT_STATUS_COMPLETE;
  return UR_RESULT_SUCCESS;
}

class BarrierHandlingWithHostTask : public ::testing::Test {
protected:
  void SetUp() {
    {
      std::lock_guard<std::mutex> Lock{BarrierHandlesMutex};
      BarrierHandles.clear();
    }
    BarriersRunning = false;
    BarrierStatusQueryFails = false;
    mock::getCallbacks().set_after_callback(
        "urEnqueueEventsWaitWithBarrierExt",
        &redefinedEnqueueEventsWaitWithBarrierExt);
    mock::getCallbacks().set_after_callback("urEventGetInfo",
                                            &redefinedEventGetInfo);

    sycl::platform Plt = sycl::platform();

    sycl::context SyclContext(Plt);
    sycl::device SyclDev =
        sycl::detail::select_device(sycl::default_selector_v, SyclContext);
    QueueDevImpl.reset(
        new TestQueueImpl(*sycl::detail::getSyclObjImpl(SyclContext),
                          *sycl::detail::getSyclObjImpl(SyclDev)));

    MainLock.lock();
  }

  void TearDown() {
    BarriersRunning = false;
    BarrierStatusQueryFails = false;
    if (MainLock.owns_lock())
      MainLock.unlock();
  }

  sycl::event AddTask(TestCGType Type, bool BlockHostTask = true) {
    if (Type == TestCGType::HOST_TASK)
      return AddHostTask(BlockHostTask ? CustomHostLambda : [] {});
    if (Type == TestCGType::KERNEL_TASK) {
      auto L = [&](handler &CGH) { CGH.single_task<TestKernel>([] {}); };
      return QueueDevImpl->submit(sycl::detail::type_erased_cgfo_ty{L}, {},
                                  true);
    }
    // Type == TestCGType::BARRIER
    auto L = [&](handler &CGH) { CGH.ext_oneapi_barrier(); };
    return QueueDevImpl->submit(sycl::detail::type_erased_cgfo_ty{L}, {}, true);
  }

  sycl::event AddHostTask(std::function<void()> Func) {
    auto L = [&](handler &CGH) { CGH.host_task(Func); };
    return QueueDevImpl->submit(sycl::detail::type_erased_cgfo_ty{L}, {}, true);
  }

  sycl::event
  InsertBarrierWithWaitList(const std::vector<sycl::event> &WaitList) {
    auto L = [&](handler &CGH) { CGH.ext_oneapi_barrier(WaitList); };
    return QueueDevImpl->submit(sycl::detail::type_erased_cgfo_ty{L}, {}, true);
  }

  std::vector<event> BuildAndCheckInnerQueueState() {
    std::vector<event> Events;
    {
      std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
    }

    using sycl::detail::event_impl;
    using sycl::detail::getSyclObjImpl;

    sycl::event BlockedHostTask = AddTask(TestCGType::HOST_TASK);
    event_impl &BlockedHostTaskImpl = *getSyclObjImpl(BlockedHostTask);
    Events.push_back(BlockedHostTask);
    {
      std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 1u);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents[0].get(),
                &BlockedHostTaskImpl);
    }

    sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
    event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
    {
      std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier.get(),
                &BarrierEventImpl);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
    }
    Events.push_back(BarrierEvent);

    sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
    event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
    {
      std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier.get(),
                &BarrierEventImpl);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 1u);
      EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents[0].get(),
                &KernelEventImpl);
    }
    Events.push_back(KernelEvent);
    return Events;
  }

  sycl::unittest::UrMock<> Mock;
  sycl::unittest::ScopedEnvVar DisabledCleanup{
      DisableCleanupName, "1",
      sycl::detail::SYCLConfig<
          detail::SYCL_DISABLE_EXECUTION_GRAPH_CLEANUP>::reset};
  std::shared_ptr<TestQueueImpl> QueueDevImpl;

  std::mutex m;
  std::unique_lock<std::mutex> MainLock{m, std::defer_lock};
  std::function<void()> CustomHostLambda = [&]() {
    std::unique_lock<std::mutex> InsideHostTaskLock(this->m);
  };
};

TEST_F(BarrierHandlingWithHostTask, HostTaskBarrierKernel) {
  using namespace sycl::detail;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  EXPECT_EQ(HostTaskWaitList.size(), 0u);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 1u);
  EXPECT_EQ(BarrierWaitList[0].get(), &HostTaskEventImpl);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), false);

  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 1u);
  EXPECT_EQ(KernelWaitList[0].get(), &BarrierEventImpl);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), false);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, HostTaskKernelBarrier) {
  using namespace sycl::detail;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  EXPECT_EQ(HostTaskWaitList.size(), 0u);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 1u);
  EXPECT_EQ(BarrierWaitList[0].get(), &HostTaskEventImpl);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), false);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, BarrierHostTaskKernel) {
  using namespace sycl::detail;
  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 0u);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), true);

  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  ASSERT_EQ(HostTaskWaitList.size(), 1u);
  EXPECT_EQ(HostTaskWaitList[0].get(), &BarrierEventImpl);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, BarrierKernelHostTask) {
  using namespace sycl::detail;
  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 0u);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), true);

  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  ASSERT_EQ(HostTaskWaitList.size(), 1u);
  EXPECT_EQ(HostTaskWaitList[0].get(), &BarrierEventImpl);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, KernelHostTaskBarrier) {
  using namespace sycl::detail;
  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  ASSERT_EQ(HostTaskWaitList.size(), 0u);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 1u);
  EXPECT_EQ(BarrierWaitList[0].get(), &HostTaskEventImpl);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), false);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, KernelBarrierHostTask) {
  using namespace sycl::detail;
  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  ASSERT_EQ(BarrierWaitList.size(), 0u);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), true);

  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  ASSERT_EQ(HostTaskWaitList.size(), 1u);
  EXPECT_EQ(HostTaskWaitList[0].get(), &BarrierEventImpl);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask, HostTaskUnblockedWaitListBarrierKernel) {
  using namespace sycl::detail;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK, false);
  event_impl &HostTaskEventImpl = *getSyclObjImpl(HTEvent);
  auto HostTaskWaitList = HostTaskEventImpl.getWaitList();
  EXPECT_EQ(HostTaskWaitList.size(), 0u);
  EXPECT_EQ(HostTaskEventImpl.isEnqueued(), true);

  sycl::event BlockedHostTask = AddTask(TestCGType::HOST_TASK);
  event_impl &BlockedHostTaskImpl = *getSyclObjImpl(BlockedHostTask);
  auto BlockedHostTaskWaitList = BlockedHostTaskImpl.getWaitList();
  EXPECT_EQ(BlockedHostTaskWaitList.size(), 0u);
  EXPECT_EQ(BlockedHostTaskImpl.isEnqueued(), true);

  HostTaskEventImpl.wait();

  std::vector<sycl::event> WaitList{HTEvent};
  sycl::event BarrierEvent = InsertBarrierWithWaitList(WaitList);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  auto BarrierWaitList = BarrierEventImpl.getWaitList();
  // Events to wait by barrier are stored in a separated vector. Here we are
  // interested in implicit deps only.
  // Host task in barrier wait list could not be handled by backend so it is
  // added by RT to dependency list to initiate deps tracking by scheduler.
  ASSERT_EQ(BarrierWaitList.size(), 1u);
  EXPECT_EQ(BarrierEventImpl.isEnqueued(), true);

  sycl::event KernelEvent = AddTask(TestCGType::KERNEL_TASK);
  event_impl &KernelEventImpl = *getSyclObjImpl(KernelEvent);
  auto KernelWaitList = KernelEventImpl.getWaitList();
  ASSERT_EQ(KernelWaitList.size(), 0u);
  EXPECT_EQ(KernelEventImpl.isEnqueued(), true);

  MainLock.unlock();
  QueueDevImpl->wait();
}

TEST_F(BarrierHandlingWithHostTask,
       QueueInnerCleanupOnHostTaskCompletionNotBlocked) {
  // Checks that host task immediately cleans queue fields up if queue mutex is
  // not locked.
  (void)BuildAndCheckInnerQueueState();

  MainLock.unlock();
  QueueDevImpl->wait();
  // Make sure that all host task related stuff is done.
  detail::GlobalHandler::instance().drainThreadPool();
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
  }
}

TEST_F(BarrierHandlingWithHostTask,
       QueueInnerCleanupOnHostTaskCompletionBlocked) {
  // Checks that host task postpones cleaning of queue fields if queue mutex is
  // locked. Applicable for graph execution (waits for host task in submit call,
  // if thread is busy with other host task trying to cleanup resources - we
  // could get dead lock) and also better utilizes host task thread.
  std::vector<event> SubmittedCmdEvents = BuildAndCheckInnerQueueState();

  {
    // Block queue fields update.
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    MainLock.unlock();
    detail::GlobalHandler::instance().drainThreadPool();
  }
  // Queue mutex was locked and host task was not able to do cleanup.
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier.get(),
              &*detail::getSyclObjImpl(SubmittedCmdEvents[1]));
    ASSERT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 1u);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents[0].get(),
              &*detail::getSyclObjImpl(SubmittedCmdEvents[2]));
  }
  // Wait or new submission will do cleanup. Checks wait.
  QueueDevImpl->wait();
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
  }
}

TEST_F(BarrierHandlingWithHostTask,
       QueueInnerCleanupOnHostTaskCompletionBlocked2) {
  // Checks that host task postpones cleaning of queue fields if queue mutex is
  // locked. Applicable for graph execution (waits for host task in submit call,
  // if thread is busy with other host task trying to cleanup resources - we
  // could get dead lock) and also better utilizes host task thread.
  std::vector<event> SubmittedCmdEvents = BuildAndCheckInnerQueueState();

  {
    // Block queue fields update.
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    MainLock.unlock();
    detail::GlobalHandler::instance().drainThreadPool();
  }
  // Queue mutex was locked and host task was not able to do cleanup.
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier.get(),
              &*detail::getSyclObjImpl(SubmittedCmdEvents[1]));
    ASSERT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 1u);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents[0].get(),
              &*detail::getSyclObjImpl(SubmittedCmdEvents[2]));
  }
  // Wait or new submission will do cleanup. Checks new submission.
  std::ignore = AddTask(TestCGType::KERNEL_TASK);
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
  }
}

// A host task is ordered behind a barrier only through the queue's last
// barrier. The last barrier must be kept while the barrier is running, even
// after a host task completion has enqueued it to the backend.
TEST_F(BarrierHandlingWithHostTask, HostTaskAfterEnqueuedRunningBarrier) {
  using namespace sycl::detail;
  BarriersRunning = true;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);
  EXPECT_FALSE(BarrierEventImpl.isEnqueued());

  // The completion of the host task enqueues the barrier, then cleans up.
  MainLock.unlock();
  HTEvent.wait();
  detail::GlobalHandler::instance().drainThreadPool();
  ASSERT_TRUE(BarrierEventImpl.isEnqueued());
  ASSERT_FALSE(BarrierEventImpl.isCompleted());

  // Block the second host task: the cleanup that follows its completion must
  // not run before the barrier is reported as completed.
  MainLock.lock();
  sycl::event NextHTEvent = AddTask(TestCGType::HOST_TASK);
  auto NextHostTaskWaitList = getSyclObjImpl(NextHTEvent)->getWaitList();
  ASSERT_EQ(NextHostTaskWaitList.size(), 1u);
  EXPECT_EQ(NextHostTaskWaitList[0].get(), &BarrierEventImpl);

  // Once the barrier has completed, the cleanup drops it. The cleanup follows
  // the completion of the second host task on the thread pool, and is
  // postponed to the next wait if the queue mutex is busy.
  BarriersRunning = false;
  MainLock.unlock();
  QueueDevImpl->wait();
  detail::GlobalHandler::instance().drainThreadPool();
  QueueDevImpl->wait();
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier, nullptr);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.UnenqueuedCmdEvents.size(), 0u);
  }
}

// A host task submitted after a barrier must still be waited for by the next
// barrier when the cleanup runs after the first barrier has been enqueued.
TEST_F(BarrierHandlingWithHostTask, BarrierAfterHostTaskAfterEnqueuedBarrier) {
  using namespace sycl::detail;
  BarriersRunning = true;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);

  std::promise<void> RunningHostTaskStarted;
  std::promise<void> RunningHostTaskRelease;
  std::shared_future<void> Release = RunningHostTaskRelease.get_future();
  sycl::event RunningHTEvent = AddHostTask([&] {
    RunningHostTaskStarted.set_value();
    Release.wait();
  });
  event_impl &RunningHTEventImpl = *getSyclObjImpl(RunningHTEvent);

  {
    // Run the cleanup after the barrier has been enqueued and while the
    // second host task is running, independently of when the completion of
    // the first host task requests it.
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    MainLock.unlock();
    HTEvent.wait();
    RunningHostTaskStarted.get_future().wait();
    QueueDevImpl->doUnenqueuedCommandCleanup(nullptr);
  }
  ASSERT_TRUE(BarrierEventImpl.isEnqueued());

  sycl::event NextBarrierEvent = AddTask(TestCGType::BARRIER);
  auto NextBarrierWaitList = getSyclObjImpl(NextBarrierEvent)->getWaitList();
  bool NextBarrierEnqueued = getSyclObjImpl(NextBarrierEvent)->isEnqueued();

  RunningHostTaskRelease.set_value();
  BarriersRunning = false;
  QueueDevImpl->wait();

  ASSERT_EQ(NextBarrierWaitList.size(), 1u);
  EXPECT_EQ(NextBarrierWaitList[0].get(), &RunningHTEventImpl);
  EXPECT_FALSE(NextBarrierEnqueued);
}

// A failed status query of the last barrier must not make the cleanup throw
// out of an unrelated submission. The barrier is kept instead.
TEST_F(BarrierHandlingWithHostTask, BarrierStatusQueryFailureInCleanup) {
  using namespace sycl::detail;
  sycl::event HTEvent = AddTask(TestCGType::HOST_TASK);
  sycl::event BarrierEvent = AddTask(TestCGType::BARRIER);
  event_impl &BarrierEventImpl = *getSyclObjImpl(BarrierEvent);

  BarrierStatusQueryFails = true;
  {
    // Postpone the cleanup that follows the completion of the host task to the
    // next submission.
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    MainLock.unlock();
    HTEvent.wait();
    detail::GlobalHandler::instance().drainThreadPool();
  }
  ASSERT_TRUE(BarrierEventImpl.isEnqueued());

  EXPECT_NO_THROW(AddTask(TestCGType::KERNEL_TASK));
  {
    std::lock_guard<std::mutex> Guard(QueueDevImpl->MMutex);
    EXPECT_EQ(QueueDevImpl->MDefaultGraphDeps.LastBarrier.get(),
              &BarrierEventImpl);
  }

  BarrierStatusQueryFails = false;
  QueueDevImpl->wait();
}

} // namespace
