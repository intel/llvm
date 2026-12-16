// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %with-v1 ZE_ENABLE_TRACING_LAYER=1 UR_L0_EAGER_INIT=1 ./queue_eager_init-test
// UNSUPPORTED: static-link
// UNSUPPORTED: system-windows
// REQUIRES: v1

// With eager initialization, queue creation warms up regular command-lists in
// the context-wide cache. Creating and releasing queues on one context must
// reuse those command-lists instead of adding new ones to the cache for every
// queue.

#include "ze_tracer_common.hpp"
#include <uur/raii.h>

#include <atomic>
#include <memory>
#include <utility>

namespace {

std::atomic_size_t commandListCreateCount = 0;

void ZE_APICALL onCommandListCreate(ze_command_list_create_params_t *,
                                    ze_result_t, void *, void **) {
  commandListCreateCount.fetch_add(1, std::memory_order_relaxed);
}

struct urQueueEagerInitTest : uur::urContextTestWithParam<ur_queue_flags_t> {
  void SetUp() override {
    UUR_RETURN_ON_FATAL_FAILURE(urContextTestWithParam::SetUp());
    commandListCreateCount.store(0, std::memory_order_relaxed);

    zel_core_callbacks_t callbacks{};
    callbacks.CommandList.pfnCreateCb = onCommandListCreate;
    tracer = enableTracing(std::move(callbacks), {});
    ASSERT_NE(tracer, nullptr);
  }

  void TearDown() override {
    if (tracer) {
      EXPECT_EQ(zelTracerSetEnabled(tracer.get(), false), ZE_RESULT_SUCCESS);
      tracer.reset();
    }
    UUR_RETURN_ON_FATAL_FAILURE(urContextTestWithParam::TearDown());
  }

  void createAndReleaseQueue() {
    ur_queue_properties_t properties{UR_STRUCTURE_TYPE_QUEUE_PROPERTIES,
                                     nullptr, getParam()};
    uur::raii::Queue queue;
    ASSERT_SUCCESS(urQueueCreate(context, device, &properties, queue.ptr()));
  }

  std::shared_ptr<_zel_tracer_handle_t> tracer;
};

// Batched submission uses regular command-lists, which eager init caches.
UUR_DEVICE_TEST_SUITE_WITH_PARAM(
    urQueueEagerInitTest,
    testing::Values(UR_QUEUE_FLAG_SUBMISSION_BATCHED,
                    UR_QUEUE_FLAG_SUBMISSION_BATCHED |
                        UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE),
    uur::deviceTestWithParamPrinter<ur_queue_flags_t>);

TEST_P(urQueueEagerInitTest, CommandListCacheDoesNotGrowWithQueues) {
  UUR_RETURN_ON_FATAL_FAILURE(createAndReleaseQueue());
  const std::size_t warmupCount =
      commandListCreateCount.load(std::memory_order_relaxed);
  ASSERT_GE(warmupCount, 10u);

  for (int i = 0; i < 100; ++i) {
    UUR_RETURN_ON_FATAL_FAILURE(createAndReleaseQueue());
  }
  EXPECT_EQ(commandListCreateCount.load(std::memory_order_relaxed),
            warmupCount);
}

} // namespace
