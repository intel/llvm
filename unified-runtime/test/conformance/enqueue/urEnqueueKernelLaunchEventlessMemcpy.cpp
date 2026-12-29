// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// On an in-order queue, a device-to-host copy must observe the results of a
// kernel enqueued before it, even if the kernel was launched without an output
// event. The copy may run on a different engine than the kernel, so a missing
// or too weak dependency only shows up intermittently.

#include <uur/fixtures.h>
#include <uur/raii.h>

#include <cstring>
#include <vector>

struct urEnqueueKernelLaunchEventlessMemcpyTest : uur::urKernelExecutionTest {
  void SetUp() override {
    program_name = "fill_usm";
    UUR_RETURN_ON_FATAL_FAILURE(urKernelExecutionTest::SetUp());

    ur_device_usm_access_capability_flags_t support = 0;
    ASSERT_SUCCESS(uur::GetDeviceUSMDeviceSupport(device, support));
    if (!(support & UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS)) {
      GTEST_SKIP() << "Device USM is not supported.";
    }

    ASSERT_SUCCESS(
        urUSMDeviceAlloc(context, device, nullptr, nullptr, size, &src));
    ASSERT_SUCCESS(
        urUSMDeviceAlloc(context, device, nullptr, nullptr, size, &dst));
  }

  void TearDown() override {
    if (src) {
      EXPECT_SUCCESS(urUSMFree(context, src));
    }
    if (dst) {
      EXPECT_SUCCESS(urUSMFree(context, dst));
    }
    UUR_RETURN_ON_FATAL_FAILURE(urKernelExecutionTest::TearDown());
  }

  void run(ur_queue_handle_t ioq) {
    // fill_usm kernel: data[id] = val.
    AddPointerArg(dst);
    AddPodArg(uint32_t{0});
    ASSERT_EQ(GetNumArgs(), 2u);
    ur_exp_kernel_arg_properties_t args[2];
    std::memcpy(args, GetArgs(), sizeof(args));

    const size_t offset = 0;
    std::vector<uint32_t> input(count);
    for (uint32_t iter = 1; iter <= numIters; ++iter) {
      // H2D into src, D2D src->dst, eventless kernel overwriting dst, then D2H
      // from dst into pageable host memory.
      std::fill(input.begin(), input.end(), iter);
      ASSERT_SUCCESS(urEnqueueUSMMemcpy(ioq, false, src, input.data(), size, 0,
                                        nullptr, nullptr));
      ASSERT_SUCCESS(
          urEnqueueUSMMemcpy(ioq, false, dst, src, size, 0, nullptr, nullptr));

      const uint32_t expected = iter * 7 + 1;
      args[1].value.value = &expected;
      ASSERT_SUCCESS(urEnqueueKernelLaunchWithArgsExp(
          ioq, kernel, 1, &offset, &count, nullptr, 2, args, nullptr, 0,
          nullptr, nullptr));

      std::vector<uint32_t> output(count, 0);
      uur::raii::Event copyEvent;
      ASSERT_SUCCESS(urEnqueueUSMMemcpy(ioq, false, output.data(), dst, size, 0,
                                        nullptr, copyEvent.ptr()));
      ASSERT_SUCCESS(urEventWait(1, copyEvent.ptr()));

      ASSERT_EQ(output.front(), expected) << "iteration " << iter;
      ASSERT_EQ(output.back(), expected) << "iteration " << iter;
    }
  }

  static constexpr uint32_t numIters = 100;
  static constexpr size_t count = 1000;
  static constexpr size_t size = count * sizeof(uint32_t);
  void *src = nullptr;
  void *dst = nullptr;
};
UUR_INSTANTIATE_DEVICE_TEST_SUITE_MULTI_QUEUE(
    urEnqueueKernelLaunchEventlessMemcpyTest);

TEST_P(urEnqueueKernelLaunchEventlessMemcpyTest, Success) { run(queue); }

TEST_P(urEnqueueKernelLaunchEventlessMemcpyTest, SuccessProfiling) {
  const ur_queue_flags_t flags =
      getQueueMode() | UR_QUEUE_FLAG_PROFILING_ENABLE;
  ur_queue_properties_t props = {UR_STRUCTURE_TYPE_QUEUE_PROPERTIES, nullptr,
                                 flags};
  uur::raii::Queue profilingQueue;
  ASSERT_SUCCESS(urQueueCreate(context, device, &props, profilingQueue.ptr()));
  run(profilingQueue);
}
