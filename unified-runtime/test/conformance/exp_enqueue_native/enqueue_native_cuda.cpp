// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <chrono>
#include <cuda.h>
#include <thread>
#include <uur/fixtures.h>
#include <uur/known_failure.h>
#include <vector>

using T = uint32_t;

struct urCudaEnqueueNativeCommandTest : uur::urQueueTest {
  void SetUp() override {
    UUR_KNOWN_FAILURE_ON(uur::LevelZeroV2{});

    UUR_RETURN_ON_FATAL_FAILURE(uur::urQueueTest::SetUp());

    ur_bool_t native_enqueue_support = false;
    ASSERT_SUCCESS(urDeviceGetInfo(
        device, UR_DEVICE_INFO_ENQUEUE_NATIVE_COMMAND_SUPPORT_EXP,
        sizeof(native_enqueue_support), &native_enqueue_support, nullptr));
    if (!native_enqueue_support) {
      GTEST_SKIP();
    }

    host_vec = std::vector<T>(global_size, 0);
    ASSERT_EQ(host_vec.size(), global_size);
    ASSERT_SUCCESS(urUSMDeviceAlloc(context, device, nullptr, nullptr,
                                    allocation_size, &device_ptr));
    ASSERT_NE(device_ptr, nullptr);
  }
  static constexpr T val = 42;
  static constexpr uint32_t global_size = 1e7;
  std::vector<T> host_vec;
  void *device_ptr = nullptr;
  static constexpr size_t allocation_size = sizeof(val) * global_size;
};

UUR_INSTANTIATE_DEVICE_TEST_SUITE(urCudaEnqueueNativeCommandTest);

struct InteropData1 {
  void *fill_ptr;
};

// Fill a device ptr with the pattern val
void interop_func_1(ur_queue_handle_t hQueue, void *data) {
  CUstream stream;
  ASSERT_SUCCESS(
      urQueueGetNativeHandle(hQueue, nullptr, (ur_native_handle_t *)&stream));
  InteropData1 *func_data = reinterpret_cast<InteropData1 *>(data);

  ASSERT_EQ(cuMemsetD32Async((CUdeviceptr)func_data->fill_ptr,
                             urCudaEnqueueNativeCommandTest::val,
                             urCudaEnqueueNativeCommandTest::global_size,
                             stream),
            CUDA_SUCCESS);
}

struct InteropData2 {
  void *from, *to;
};

// Read from device ptr to host ptr
void interop_func_2(ur_queue_handle_t hQueue, void *data) {
  CUstream stream;
  ASSERT_SUCCESS(
      urQueueGetNativeHandle(hQueue, nullptr, (ur_native_handle_t *)&stream));
  InteropData2 *func_data = reinterpret_cast<InteropData2 *>(data);

  ASSERT_EQ(cuMemcpyDtoHAsync(func_data->to, (CUdeviceptr)func_data->from,
                              urCudaEnqueueNativeCommandTest::allocation_size,
                              stream),
            CUDA_SUCCESS);
}

TEST_P(urCudaEnqueueNativeCommandTest, Success) {
  InteropData1 data_1{device_ptr};
  ur_event_handle_t event_1;
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_1, &data_1, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 0, nullptr /*phEventWaitList=*/, &event_1));
}

TEST_P(urCudaEnqueueNativeCommandTest, Dependencies) {
  ur_event_handle_t event_1, event_2;

  InteropData1 data_1{device_ptr};
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_1, &data_1, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 0, nullptr /*phEventWaitList=*/, &event_1));

  InteropData2 data_2{device_ptr, host_vec.data()};
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_2, &data_2, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 1, &event_1, &event_2));
  urQueueFinish(queue);
  for (auto &i : host_vec) {
    ASSERT_EQ(i, val);
  }
}

TEST_P(urCudaEnqueueNativeCommandTest, DependenciesURBefore) {
  ur_event_handle_t event_1, event_2;

  ASSERT_SUCCESS(urEnqueueUSMFill(queue, device_ptr, sizeof(val), &val,
                                  allocation_size, 0,
                                  nullptr /*phEventWaitList=*/, &event_1));

  InteropData2 data_2{device_ptr, host_vec.data()};
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_2, &data_2, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 1, &event_1, &event_2));
  urQueueFinish(queue);
  for (auto &i : host_vec) {
    ASSERT_EQ(i, val);
  }
}

// Stall a stream so that the work enqueued after this is still pending when
// a dependent command is enqueued.
void interop_func_stall(ur_queue_handle_t hQueue, void *) {
  CUstream stream;
  ASSERT_SUCCESS(
      urQueueGetNativeHandle(hQueue, nullptr, (ur_native_handle_t *)&stream));
  ASSERT_EQ(cuLaunchHostFunc(
                stream,
                [](void *) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(200));
                },
                nullptr),
            CUDA_SUCCESS);
}

// The dependency is on a different queue, so it cannot be satisfied by
// reusing the stream it was enqueued to.
TEST_P(urCudaEnqueueNativeCommandTest, DependenciesOtherQueue) {
  ur_queue_handle_t other_queue = nullptr;
  ASSERT_SUCCESS(urQueueCreate(context, device, nullptr, &other_queue));

  constexpr T zero = 0;
  ASSERT_SUCCESS(urEnqueueUSMFill(queue, device_ptr, sizeof(zero), &zero,
                                  allocation_size, 0, nullptr, nullptr));
  ASSERT_SUCCESS(urQueueFinish(queue));

  ur_event_handle_t event_1, event_2;
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      other_queue, &interop_func_stall, nullptr, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 0, nullptr /*phEventWaitList=*/, nullptr));
  ASSERT_SUCCESS(urEnqueueUSMFill(other_queue, device_ptr, sizeof(val), &val,
                                  allocation_size, 0,
                                  nullptr /*phEventWaitList=*/, &event_1));

  InteropData2 data_2{device_ptr, host_vec.data()};
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_2, &data_2, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 1, &event_1, &event_2));
  ASSERT_SUCCESS(urQueueFinish(queue));
  for (auto &i : host_vec) {
    ASSERT_EQ(i, val);
  }
  ASSERT_SUCCESS(urQueueFinish(other_queue));
  ASSERT_SUCCESS(urEventRelease(event_1));
  ASSERT_SUCCESS(urEventRelease(event_2));
  ASSERT_SUCCESS(urQueueRelease(other_queue));
}

TEST_P(urCudaEnqueueNativeCommandTest, DependenciesURAfter) {
  ur_event_handle_t event_1;

  InteropData1 data_1{device_ptr};
  ASSERT_SUCCESS(urEnqueueNativeCommandExp(
      queue, &interop_func_1, &data_1, 0, nullptr /*phMemList=*/,
      nullptr /*pProperties=*/, 0, nullptr /*phEventWaitList=*/, &event_1));

  urEnqueueUSMMemcpy(queue, /*blocking*/ true, host_vec.data(), device_ptr,
                     allocation_size, 1, &event_1, nullptr);
  for (auto &i : host_vec) {
    ASSERT_EQ(i, val);
  }
}
