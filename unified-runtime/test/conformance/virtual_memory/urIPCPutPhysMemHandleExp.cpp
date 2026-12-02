// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "urIPCPhysMemHandleExpFixtures.hpp"

#if defined(__linux__)
#include <dirent.h>
#endif

using urIPCPutPhysMemHandleExpTest = urIPCPhysMemHandleTest;
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urIPCPutPhysMemHandleExpTest);

TEST_P(urIPCPutPhysMemHandleExpTest, Success) {
  ASSERT_SUCCESS(urIPCPutPhysMemHandleExp(context, ipc_handle_data));
  // Prevent TearDown from attempting a second put.
  ipc_handle_data = nullptr;
}

TEST_P(urIPCPutPhysMemHandleExpTest, InvalidNullHandleContext) {
  ASSERT_EQ_RESULT(urIPCPutPhysMemHandleExp(nullptr, ipc_handle_data),
                   UR_RESULT_ERROR_INVALID_NULL_HANDLE);
}

TEST_P(urIPCPutPhysMemHandleExpTest, InvalidNullPointerIPCHandleData) {
  ASSERT_EQ_RESULT(urIPCPutPhysMemHandleExp(context, nullptr),
                   UR_RESULT_ERROR_INVALID_NULL_POINTER);
}

#if defined(__linux__)
static size_t countOpenFds() {
  size_t Count = 0;
  if (DIR *Dir = opendir("/proc/self/fd")) {
    while (readdir(Dir))
      ++Count;
    closedir(Dir);
  }
  return Count;
}

using urIPCPhysMemExportLifetimeTest = urIPCPhysMemTest;
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urIPCPhysMemExportLifetimeTest);

TEST_P(urIPCPhysMemExportLifetimeTest, NoFdLeakAfterRelease) {
  // Exporting a physical memory object must not leave any file descriptor
  // open once its IPC handles have been put and the object itself released.
  auto ExportAndRelease = [&]() {
    ur_physical_mem_properties_t properties{
        UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES, nullptr,
        UR_PHYSICAL_MEM_FLAG_ENABLE_IPC};
    ur_physical_mem_handle_t exported_physical_mem = nullptr;
    ASSERT_SUCCESS(urPhysicalMemCreate(context, device, size, &properties,
                                       &exported_physical_mem));
    for (int i = 0; i < 2; ++i) {
      void *handle_data = nullptr;
      size_t handle_size = 0;
      ASSERT_SUCCESS(urIPCGetPhysMemHandleExp(context, exported_physical_mem,
                                              &handle_data, &handle_size));
      ASSERT_SUCCESS(urIPCPutPhysMemHandleExp(context, handle_data));
    }
    ASSERT_SUCCESS(urPhysicalMemRelease(exported_physical_mem));
  };

  // Run once first so anything opened lazily is not counted as a leak.
  UUR_RETURN_ON_FATAL_FAILURE(ExportAndRelease());
  size_t fds_before = countOpenFds();
  for (int i = 0; i < 16; ++i) {
    UUR_RETURN_ON_FATAL_FAILURE(ExportAndRelease());
  }
  ASSERT_EQ(countOpenFds(), fds_before);
}
#endif // defined(__linux__)
