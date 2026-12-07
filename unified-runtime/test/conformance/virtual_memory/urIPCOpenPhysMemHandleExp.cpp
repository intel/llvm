// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "urIPCPhysMemHandleExpFixtures.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

using urIPCOpenPhysMemHandleExpTest = urIPCPhysMemHandleTest;
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urIPCOpenPhysMemHandleExpTest);

TEST_P(urIPCOpenPhysMemHandleExpTest, Success) {
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_SUCCESS(urIPCOpenPhysMemHandleExp(
      context, device, ipc_handle_data, ipc_handle_size, &opened_physical_mem));
  ASSERT_NE(opened_physical_mem, nullptr);
  ASSERT_SUCCESS(urIPCClosePhysMemHandleExp(context, opened_physical_mem));
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidNullHandleContext) {
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_EQ_RESULT(urIPCOpenPhysMemHandleExp(nullptr, device, ipc_handle_data,
                                             ipc_handle_size,
                                             &opened_physical_mem),
                   UR_RESULT_ERROR_INVALID_NULL_HANDLE);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidNullHandleDevice) {
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_EQ_RESULT(urIPCOpenPhysMemHandleExp(context, nullptr, ipc_handle_data,
                                             ipc_handle_size,
                                             &opened_physical_mem),
                   UR_RESULT_ERROR_INVALID_NULL_HANDLE);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidNullPointerIPCHandleData) {
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_EQ_RESULT(urIPCOpenPhysMemHandleExp(context, device, nullptr,
                                             ipc_handle_size,
                                             &opened_physical_mem),
                   UR_RESULT_ERROR_INVALID_NULL_POINTER);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidNullPointerPhysMem) {
  ASSERT_EQ_RESULT(urIPCOpenPhysMemHandleExp(context, device, ipc_handle_data,
                                             ipc_handle_size, nullptr),
                   UR_RESULT_ERROR_INVALID_NULL_POINTER);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidValue) {
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  // Pass a size that differs from the real handle data size to trigger
  // UR_RESULT_ERROR_INVALID_VALUE.
  ASSERT_EQ_RESULT(urIPCOpenPhysMemHandleExp(context, device, ipc_handle_data,
                                             ipc_handle_size + 1,
                                             &opened_physical_mem),
                   UR_RESULT_ERROR_INVALID_VALUE);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, InvalidValueStaleHandle) {
  // An IPC handle is usable only while the physical memory object it was
  // exported from exists. Export a handle from a second physical memory
  // object, keep a byte-for-byte copy of the handle data, and release the
  // object. Opening the stale copy must fail.
  ur_physical_mem_properties_t properties{
      UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES, nullptr,
      UR_PHYSICAL_MEM_FLAG_ENABLE_IPC};
  ur_physical_mem_handle_t stale_physical_mem = nullptr;
  ASSERT_SUCCESS(urPhysicalMemCreate(context, device, size, &properties,
                                     &stale_physical_mem));

  void *stale_handle_data = nullptr;
  size_t stale_handle_size = 0;
  ur_result_t get_result = urIPCGetPhysMemHandleExp(
      context, stale_physical_mem, &stale_handle_data, &stale_handle_size);
  std::vector<uint8_t> handle_copy;
  if (get_result == UR_RESULT_SUCCESS && stale_handle_data) {
    handle_copy.assign(static_cast<const uint8_t *>(stale_handle_data),
                       static_cast<const uint8_t *>(stale_handle_data) +
                           stale_handle_size);
  }
  // Deliberately no urIPCPutPhysMemHandleExp: releasing the physical memory
  // object must be enough to invalidate the handle.
  ASSERT_SUCCESS(urPhysicalMemRelease(stale_physical_mem));
  ASSERT_SUCCESS(get_result);
  ASSERT_FALSE(handle_copy.empty());

  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_EQ_RESULT(
      urIPCOpenPhysMemHandleExp(context, device, handle_copy.data(),
                                handle_copy.size(), &opened_physical_mem),
      UR_RESULT_ERROR_INVALID_VALUE);
}

TEST_P(urIPCOpenPhysMemHandleExpTest, SuccessAfterPutOfAnotherHandle) {
  // Releasing a handle must not invalidate another handle exported from the
  // same physical memory object, whether that one was exported before or
  // after the release.
  void *other_handle_data = nullptr;
  size_t other_handle_size = 0;
  ASSERT_SUCCESS(urIPCGetPhysMemHandleExp(
      context, physical_mem, &other_handle_data, &other_handle_size));
  ASSERT_NE(other_handle_data, nullptr);
  ASSERT_SUCCESS(urIPCPutPhysMemHandleExp(context, other_handle_data));

  // The fixture's handle was exported before the put above.
  ur_physical_mem_handle_t opened_physical_mem = nullptr;
  ASSERT_SUCCESS(urIPCOpenPhysMemHandleExp(
      context, device, ipc_handle_data, ipc_handle_size, &opened_physical_mem));
  ASSERT_NE(opened_physical_mem, nullptr);
  ASSERT_SUCCESS(urIPCClosePhysMemHandleExp(context, opened_physical_mem));

  // A handle exported after the put above.
  void *new_handle_data = nullptr;
  size_t new_handle_size = 0;
  ASSERT_SUCCESS(urIPCGetPhysMemHandleExp(context, physical_mem,
                                          &new_handle_data, &new_handle_size));
  ASSERT_NE(new_handle_data, nullptr);
  opened_physical_mem = nullptr;
  ur_result_t open_result = urIPCOpenPhysMemHandleExp(
      context, device, new_handle_data, new_handle_size, &opened_physical_mem);
  EXPECT_SUCCESS(urIPCPutPhysMemHandleExp(context, new_handle_data));
  ASSERT_SUCCESS(open_result);
  ASSERT_NE(opened_physical_mem, nullptr);
  ASSERT_SUCCESS(urIPCClosePhysMemHandleExp(context, opened_physical_mem));
}

// Adapter-specific (level_zero_v2) tests that rely on the internal layout of
// the opaque IPC handle data now live in
// unified-runtime/test/adapters/level_zero/v2/urIPCOpenPhysMemHandleExpInvalidHandleData.cpp
