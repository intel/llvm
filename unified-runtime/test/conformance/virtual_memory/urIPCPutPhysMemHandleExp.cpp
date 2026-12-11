// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "urIPCPhysMemHandleExpFixtures.hpp"

#if defined(__linux__)
#include <cstring>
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
// Counts the file descriptors this process has open. Returns false if they
// cannot be listed, e.g. because /proc is not mounted.
static bool countOpenFds(size_t &Count) {
  DIR *Dir = opendir("/proc/self/fd");
  if (!Dir)
    return false;
  Count = 0;
  while (const dirent *Entry = readdir(Dir)) {
    if (std::strcmp(Entry->d_name, ".") != 0 &&
        std::strcmp(Entry->d_name, "..") != 0)
      ++Count;
  }
  closedir(Dir);
  return true;
}

// Exporting a physical memory object must not leave any file descriptor open
// once the object has been released, whether or not its IPC handles were put
// first: urIPCPutPhysMemHandleExp is optional.
struct urIPCPhysMemExportLifetimeTest : urIPCPhysMemTest {
  void ExportAndRelease(bool PutHandles) {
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
      if (PutHandles) {
        ASSERT_SUCCESS(urIPCPutPhysMemHandleExp(context, handle_data));
      }
    }
    ASSERT_SUCCESS(urPhysicalMemRelease(exported_physical_mem));
  }

  void CheckNoFdLeak(bool PutHandles) {
    // Run once first so anything opened lazily is not counted as a leak.
    UUR_RETURN_ON_FATAL_FAILURE(ExportAndRelease(PutHandles));
    size_t fds_before = 0;
    if (!countOpenFds(fds_before)) {
      GTEST_SKIP() << "Cannot list open file descriptors in /proc/self/fd.";
    }
    for (int i = 0; i < 16; ++i) {
      UUR_RETURN_ON_FATAL_FAILURE(ExportAndRelease(PutHandles));
    }
    size_t fds_after = 0;
    ASSERT_TRUE(countOpenFds(fds_after));
    ASSERT_EQ(fds_after, fds_before);
  }
};
UUR_INSTANTIATE_DEVICE_TEST_SUITE(urIPCPhysMemExportLifetimeTest);

TEST_P(urIPCPhysMemExportLifetimeTest, NoFdLeakAfterRelease) {
  CheckNoFdLeak(/*PutHandles=*/true);
}

TEST_P(urIPCPhysMemExportLifetimeTest, NoFdLeakAfterReleaseWithoutPut) {
  CheckNoFdLeak(/*PutHandles=*/false);
}
#endif // defined(__linux__)
