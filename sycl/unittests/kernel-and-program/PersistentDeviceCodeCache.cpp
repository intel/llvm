//==----- PersistentDeviceCodeCache.cpp --- Persistent cache tests ---------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This file contains tests covering persistena device code cache functionality.
// Detailed description of the tests cases can be seen per test function.
#include "../thread_safety/ThreadUtils.h"
#include "detail/persistent_device_code_cache.hpp"
#include <detail/device_binary_image.hpp>
#include <gtest/gtest.h>
#include <helpers/ScopedEnvVar.hpp>
#include <helpers/UrMock.hpp>
#include <llvm/ADT/SmallString.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/IOSandbox.h>
#include <sycl/detail/os_util.hpp>
#include <sycl/sycl.hpp>

#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <vector>

#define ASSERT_NO_ERROR(x)                                                     \
  if (std::error_code EC = x) {                                                \
    FAIL() << #x ": did not return errc::success.\n"                           \
           << "error number: " << EC.value() << "\n"                           \
           << "error message: " << EC.message() << "\n";                       \
  }

namespace {
using namespace sycl;

/* Vector of programs which can be used for testing
 */
std::vector<std::vector<int>> Progs = {
    {128},   /*tiny program for 1 target device, 128 B long*/
    {10240}, /*small program for 1 target device, 10 kB long*/
    {1024 * 1024, 1024, 256, 1024 * 64}, /*big program for 4 target
                                           device, ~1 MB long*/
};

static unsigned char DeviceCodeID = 2;

static ur_result_t redefinedProgramGetInfoAfter(void *pParams) {
  auto params = *static_cast<ur_program_get_info_params_t *>(pParams);
  if (*params.ppropName == UR_PROGRAM_INFO_NUM_DEVICES) {
    auto value = reinterpret_cast<unsigned int *>(*params.ppPropValue);
    *value = Progs[DeviceCodeID].size();
  }

  if (*params.ppropName == UR_PROGRAM_INFO_DEVICES) {
    if (*params.ppPropValue) {
      for (size_t i = 0; i < Progs[DeviceCodeID].size(); i++) {
        auto devs = static_cast<ur_device_handle_t *>(*params.ppPropValue);
        devs[i] = reinterpret_cast<ur_device_handle_t>(i + 1);
      }
    }
    if (*params.ppPropSizeRet)
      **params.ppPropSizeRet =
          sizeof(ur_device_handle_t) * Progs[DeviceCodeID].size();
    return UR_RESULT_SUCCESS;
  }

  if (*params.ppropName == UR_PROGRAM_INFO_BINARY_SIZES) {
    auto value = reinterpret_cast<size_t *>(*params.ppPropValue);
    for (size_t i = 0; i < Progs[DeviceCodeID].size(); ++i)
      value[i] = Progs[DeviceCodeID][i];
  }

  if (*params.ppropName == UR_PROGRAM_INFO_BINARIES) {
    auto value = reinterpret_cast<unsigned char **>(*params.ppPropValue);
    for (size_t i = 0; i < Progs[DeviceCodeID].size(); ++i) {
      for (int j = 0; j < Progs[DeviceCodeID][i]; ++j) {
        value[i][j] = i;
      }
    }
  }

  return UR_RESULT_SUCCESS;
}

class PersistentDeviceCodeCache
    : public ::testing::TestWithParam<sycl_device_binary_type> {
public:
#ifdef _WIN32
  int setenv(const char *name, const char *value, int overwrite) {
    int errcode = 0;
    if (!overwrite) {
      size_t envsize = 0;
      errcode = getenv_s(&envsize, NULL, 0, name);
      if (errcode || envsize)
        return errcode;
    }
    return _putenv_s(name, value);
  }
#endif

  std::optional<std::string> SYCLCachePersistentBefore;
  bool SYCLCachePersistentChanged = false;

  std::string RootSYCLCacheDir;

  // Cache directory of the current test, see SetTestSYCLCacheDirEnv().
  static constexpr const char *TestCacheDirEnvVar =
      "SYCL_UNITTEST_PERSISTENT_CACHE_TEST_DIR";
  std::string TestCacheDir;
  bool OwnsTestCacheDir = false;

  // This test makes many calls to llvm::sys::fs calls, which as of RFC
  // https://discourse.llvm.org/t/rfc-file-system-sandboxing-in-clang-llvm/88791
  // now errors upon using llvm::sys::fs calls without disabling the sandbox.
  //
  // Disable the sandbox for the duration of this test.
  llvm::sys::sandbox::ScopedSetting BypassSandbox =
      llvm::sys::sandbox::scopedDisable();

  // Caches the initial value of the SYCL_CACHE_PERSISTENT environment variable
  // before overwriting it with the new value.
  // Tear-down will reset the environment variable.
  void SetSYCLCachePersistentEnv(const char *NewValue) {
    char *SYCLCachePersistent = getenv("SYCL_CACHE_PERSISTENT");
    // We can skip if the new value is the same as the old one.
    if ((!NewValue && !SYCLCachePersistent) ||
        (NewValue && SYCLCachePersistent &&
         !strcmp(NewValue, SYCLCachePersistent)))
      return;

    // Cache the old value of SYCL_CACHE_PERSISTENT if it is not already saved.
    if (!SYCLCachePersistentChanged && SYCLCachePersistent)
      SYCLCachePersistentBefore = std::string{SYCLCachePersistent};

    // Set the environment variable and signal the configuration file and the
    // persistent cache.
    unittest::set_env("SYCL_CACHE_PERSISTENT", NewValue);
    sycl::detail::SYCLConfig<sycl::detail::SYCL_CACHE_PERSISTENT>::reset();
    SYCLCachePersistentChanged = true;
  }

  // Set SYCL_CACHE_MAX_SIZE.
  void SetDiskCacheEvictionEnv(const char *NewValue) {
    unittest::set_env("SYCL_CACHE_MAX_SIZE", NewValue);
    sycl::detail::SYCLConfig<sycl::detail::SYCL_CACHE_MAX_SIZE>::reset();
  }

  // Points SYCL_CACHE_DIR to a cache directory owned by the current test.
  //
  // The directory is unique per test *and* per process: the same test may be
  // run by several processes at once (e.g. concurrent test runs sharing
  // SYCL_CACHE_DIR) and those must not remove or overwrite each other's cache
  // items.
  void SetTestSYCLCacheDirEnv() {
    if (const char *InheritedDir = getenv(TestCacheDirEnvVar);
        InheritedDir && *InheritedDir) {
      TestCacheDir = InheritedDir;
    } else {
      llvm::SmallString<256> UniqueDir;
      ASSERT_NO_ERROR(llvm::sys::fs::create_directories(RootSYCLCacheDir));
      ASSERT_NO_ERROR(llvm::sys::fs::createUniqueDirectory(
          RootSYCLCacheDir + "/pdcc", UniqueDir));
      TestCacheDir = std::string{UniqueDir};
      OwnsTestCacheDir = true;
      unittest::set_env(TestCacheDirEnvVar, TestCacheDir.c_str());
    }
    unittest::set_env("SYCL_CACHE_DIR", TestCacheDir.c_str());
    sycl::detail::SYCLConfig<sycl::detail::SYCL_CACHE_DIR>::reset();
  }

  // Get the list of binary files in the cache directory.
  std::vector<std::string> getBinaryFileNames(std::string CachePath) {

    std::vector<std::string> FileNames;
    std::error_code EC;
    for (llvm::sys::fs::directory_iterator DirIt(CachePath, EC);
         DirIt != llvm::sys::fs::directory_iterator(); DirIt.increment(EC)) {
      // Check if the file is a binary file.
      std::string filename = DirIt->path();
      if (filename.find(".bin") != std::string::npos) {
        // Just return the file name without the path.
        FileNames.push_back(filename.substr(filename.find_last_of("/\\") + 1));
      }
    }

    return FileNames;
  }

  void ResetSYCLCacheDirEnv() {
    unittest::set_env("SYCL_CACHE_DIR", RootSYCLCacheDir.c_str());
    sycl::detail::SYCLConfig<sycl::detail::SYCL_CACHE_DIR>::reset();
  }

  void SetUp() override {
    if (RootSYCLCacheDir == "")
      FAIL() << "Please set SYCL_CACHE_DIR environment variable pointing to "
                "cache location.";

    // Use a separate cache directory to prevent conflicts with other tests
    // running in parallel.
    SetTestSYCLCacheDirEnv();
    if (HasFatalFailure())
      return;

    // Enable persistent cache
    SetSYCLCachePersistentEnv("1");
  }

  void TearDown() override {
    // If we changed the cache, set it back to the old value.
    if (SYCLCachePersistentChanged)
      SetSYCLCachePersistentEnv(SYCLCachePersistentBefore
                                    ? SYCLCachePersistentBefore->c_str()
                                    : nullptr);

    // Reset SYCL_CACHE_MAX_SIZE.
    SetDiskCacheEvictionEnv(nullptr);
    ResetSYCLCacheDirEnv();

    if (OwnsTestCacheDir) {
      unittest::set_env(TestCacheDirEnvVar, nullptr);
      (void)llvm::sys::fs::remove_directories(TestCacheDir);
    }
  }

  PersistentDeviceCodeCache() : Mock{}, Plt{sycl::platform()} {

    char *SYCLCacheDir = getenv("SYCL_CACHE_DIR");
    if (!SYCLCacheDir) {
      std::clog << "This test requires the SYCL_CACHE_DIR environment variable "
                   "to be set.";
      return;
    }
    RootSYCLCacheDir = SYCLCacheDir;

    Dev = Plt.get_devices()[0];
    mock::getCallbacks().set_after_callback("urProgramGetInfo",
                                            &redefinedProgramGetInfoAfter);
  }

  /* Helper function for concurent cache item read/write from different number
   * of threads with different cache item sizes:
   *  ProgramID   - defines program parameters to be used for testing (see Progs
   *              vector above.
   *  ThreadCount - number of parallel executors used for the test*/
  void ConcurentReadWriteCache(unsigned char ProgramID, size_t ThreadCount) {
    std::string BuildOptions{"--concurrent-access=" +
                             std::to_string(ThreadCount)};
    DeviceCodeID = ProgramID;
    std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
        *detail::getSyclObjImpl(Dev), {&Img},
        {'S', 'p', 'e', 'c', 'C', 'o', 'n', 's', 't', ProgramID}, BuildOptions);
    ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

    Barrier b(ThreadCount);
    {
      auto testLambda = [&](std::size_t threadId) {
        b.wait();
        detail::PersistentDeviceCodeCache::putItemToDisc(
            {Dev}, {&Img},
            std::vector<unsigned char>(
                {'S', 'p', 'e', 'c', 'C', 'o', 'n', 's', 't', ProgramID}),
            BuildOptions, NativeProg);
        auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc(
            {Dev}, {&Img},
            std::vector<unsigned char>(
                {'S', 'p', 'e', 'c', 'C', 'o', 'n', 's', 't', ProgramID}),
            BuildOptions);
        for (size_t i = 0; i < Res.size(); ++i) {
          for (size_t j = 0; j < Res[i].size(); ++j) {
            EXPECT_EQ(Res[i][j], static_cast<char>(i))
                << "Corrupted image loaded from persistent cache";
          }
        }
      };

      ThreadPool MPool(ThreadCount, testLambda);
    }
    ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
  }

protected:
  unittest::UrMock<> Mock;
  platform Plt;
  device Dev;
  const char *EntryName = "Entry";
  _sycl_offload_entry_struct EntryStruct = {
      /*addr*/ nullptr, const_cast<char *>(EntryName), strlen(EntryName),
      /*flags*/ 0, /*reserved*/ 0};
  sycl_device_binary_struct BinStruct{/*Version*/ 3,
                                      /*Kind*/ 4,
                                      /*Format*/ GetParam(),
                                      /*DeviceTargetSpec*/ nullptr,
                                      /*CompileOptions*/ nullptr,
                                      /*LinkOptions*/ nullptr,
                                      /*BinaryStart*/ nullptr,
                                      /*BinaryEnd*/ nullptr,
                                      /*EntriesBegin*/ &EntryStruct,
                                      /*EntriesEnd*/ &EntryStruct + 1,
                                      /*PropertySetsBegin*/ nullptr,
                                      /*PropertySetsEnd*/ nullptr};
  sycl_device_binary Bin = &BinStruct;
  detail::RTDeviceBinaryImage Img{Bin};
  ur_program_handle_t NativeProg;
};

/* Checks that key values with \0 symbols are processed correctly
 */
#ifdef _WIN32
// https://github.com/intel/llvm/issues/23137
TEST_P(PersistentDeviceCodeCache, DISABLED_KeysWithNullTermSymbol) {
#else
TEST_P(PersistentDeviceCodeCache, KeysWithNullTermSymbol) {
#endif
  std::string Key{'1', '\0', '3', '4', '\0'};
  std::vector<unsigned char> SpecConst(Key.begin(), Key.end());
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, SpecConst, Key);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, SpecConst,
                                                   Key, NativeProg);
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img},
                                                                SpecConst, Key);
  EXPECT_NE(Res.size(), static_cast<size_t>(0)) << "Failed to load cache item";
  for (size_t i = 0; i < Res.size(); ++i) {
    EXPECT_NE(Res[i].size(), static_cast<size_t>(0))
        << "Failed to load device image";
    for (size_t j = 0; j < Res[i].size(); ++j) {
      EXPECT_EQ(Res[i][j], static_cast<unsigned char>(i))
          << "Corrupted image loaded from persistent cache";
    }
  }

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

TEST_P(PersistentDeviceCodeCache, MultipleImages) {
  const char *ExtraEntryName = "ExtraEntry";
  _sycl_offload_entry_struct ExtraEntryStruct = {
      /*addr*/ nullptr, const_cast<char *>(ExtraEntryName),
      strlen(ExtraEntryName), /*flags*/ 0, /*reserved*/ 0};
  sycl_device_binary_struct ExtraBinStruct{/*Version*/ 3,
                                           /*Kind*/ 4,
                                           /*Format*/ GetParam(),
                                           /*DeviceTargetSpec*/ nullptr,
                                           /*CompileOptions*/ nullptr,
                                           /*LinkOptions*/ nullptr,
                                           /*BinaryStart*/ nullptr,
                                           /*BinaryEnd*/ nullptr,
                                           /*EntriesBegin*/ &ExtraEntryStruct,
                                           /*EntriesEnd*/ &ExtraEntryStruct + 1,
                                           /*PropertySetsBegin*/ nullptr,
                                           /*PropertySetsEnd*/ nullptr};
  sycl_device_binary ExtraBin = &ExtraBinStruct;
  detail::RTDeviceBinaryImage ExtraImg{ExtraBin};
  std::string BuildOptions{"--multiple-images"};

  std::vector<const detail::RTDeviceBinaryImage *> Imgs{&Img, &ExtraImg};
  // Images are supposed to be sorted before requesting cache item path.
  std::sort(Imgs.begin(), Imgs.end(),
            [](const detail::RTDeviceBinaryImage *A,
               const detail::RTDeviceBinaryImage *B) {
              return std::strcmp(A->getRawData().EntriesBegin->GetName(),
                                 B->getRawData().EntriesBegin->GetName()) < 0;
            });
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), Imgs, {}, BuildOptions);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, Imgs, {},
                                                   BuildOptions, NativeProg);
  // Check that the order of images does not affect the result.
  std::reverse(Imgs.begin(), Imgs.end());
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, Imgs, {},
                                                                BuildOptions);
  EXPECT_NE(Res.size(), static_cast<size_t>(0)) << "Failed to load cache item";
  for (size_t i = 0; i < Res.size(); ++i) {
    EXPECT_NE(Res[i].size(), static_cast<size_t>(0))
        << "Failed to load device image";
    for (size_t j = 0; j < Res[i].size(); ++j) {
      EXPECT_EQ(Res[i][j], static_cast<unsigned char>(i))
          << "Corrupted image loaded from persistent cache";
    }
  }

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

/* Images are not required to have offload entries: images which only provide
 * virtual functions, device library images and images coming from a SYCLBIN
 * file have none. Check that such images do not break the cache key and that
 * the key still does not depend on the order the images are passed in.
 */
TEST_P(PersistentDeviceCodeCache, ImagesWithoutEntries) {
  // Entry-less images are only told apart by their device code, so it must be
  // distinct. "A" is a prefix of "AB" to also cover that case.
  auto SetDeviceCode = [](sycl_device_binary_struct &Bin, const char *Code) {
    Bin.BinaryStart = reinterpret_cast<const unsigned char *>(Code);
    Bin.BinaryEnd = Bin.BinaryStart + strlen(Code);
  };
  _sycl_offload_entry_struct UnnamedEntry{/*addr*/ nullptr, /*name*/ nullptr,
                                          /*size*/ 0, /*flags*/ 0,
                                          /*reserved*/ 0};

  // An image with a null entry range, one with an empty (but non-null) entry
  // range and one whose single entry has no name.
  sycl_device_binary_struct NullRangeBin = BinStruct, EmptyRangeBin = BinStruct,
                            UnnamedEntryBin = BinStruct;
  NullRangeBin.EntriesBegin = NullRangeBin.EntriesEnd = nullptr;
  EmptyRangeBin.EntriesBegin = EmptyRangeBin.EntriesEnd = &UnnamedEntry;
  UnnamedEntryBin.EntriesBegin = &UnnamedEntry;
  UnnamedEntryBin.EntriesEnd = &UnnamedEntry + 1;
  SetDeviceCode(NullRangeBin, "A");
  SetDeviceCode(EmptyRangeBin, "AB");
  SetDeviceCode(UnnamedEntryBin, "C");
  detail::RTDeviceBinaryImage NullRangeImg{&NullRangeBin},
      EmptyRangeImg{&EmptyRangeBin}, UnnamedEntryImg{&UnnamedEntryBin};

  std::string BuildOptions{"--images-without-entries"};
  std::vector<const detail::RTDeviceBinaryImage *> Imgs{
      &Img, &NullRangeImg, &EmptyRangeImg, &UnnamedEntryImg};
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), Imgs, {}, BuildOptions);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, Imgs, {},
                                                   BuildOptions, NativeProg);
  EXPECT_TRUE(llvm::sys::fs::exists(ItemDir + "/0.bin"))
      << "Failed to store cache item for images without entries";

  // The item must be found again no matter which order the images come in.
  std::reverse(Imgs.begin(), Imgs.end());
  EXPECT_NE(detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, Imgs, {},
                                                               BuildOptions)
                .size(),
            static_cast<size_t>(0))
      << "Cache key depends on the order of images without entries";

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

/* Do read/write for the same cache item to/from 300 threads for small device
 * code size. Make sure that there is no data corruption or crashes.
 */
TEST_P(PersistentDeviceCodeCache, ConcurentReadWriteSmallItem) {
  ConcurentReadWriteCache(0, 300);
}

/* Do read/write for the same cache item to/from 100 threads for medium device
 * code size. Make sure that there is no data corruption or crashes.
 */
TEST_P(PersistentDeviceCodeCache, ConcurentReadWriteCacheMediumItem) {
  ConcurentReadWriteCache(1, 100);
}

/* Do read/write for the same cache item to/from 20 threads from big device
 * code size. Make sure that there is no data corruption or crashes.
 */
TEST_P(PersistentDeviceCodeCache, ConcurentReadWriteCacheBigItem) {
  ConcurentReadWriteCache(2, 20);
}

/* Checks that no crash happens when cache items are corrupted on cache read.
 * The case when source or binary files are corrupted is treated as cache miss.
 *  - only source file is present;
 *  - only binary file is present;
 *  - source file is corrupted;
 *  - binary file is corrupted.
 */
TEST_P(PersistentDeviceCodeCache, CorruptedCacheFiles) {
  std::string BuildOptions{"--corrupted-file"};
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  // Only source file is present
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_FALSE(llvm::sys::fs::remove(ItemDir + "/0.bin"))
      << "Failed to remove binary file";
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc(
      {Dev}, {&Img}, {}, BuildOptions);
  EXPECT_EQ(Res.size(), static_cast<size_t>(0))
      << "Item with missed binary file was read";
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  // Only binary file is present
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_FALSE(llvm::sys::fs::remove(ItemDir + "/0.src"))
      << "Failed to remove source file";
  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);
  EXPECT_EQ(Res.size(), static_cast<size_t>(0))
      << "Item with missed source file was read";
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  // Binary file is corrupted
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  {
    std::ofstream FileStream(ItemDir + "/0.bin",
                             std::ofstream::out | std::ofstream::trunc);
    // Emulate binary which is truncated from 23 bytes to 4.
    FileStream << 1 << 23 << "1234";
    FileStream.close();
    EXPECT_FALSE(FileStream.fail()) << "Failed to create trancated binary file";
  }
  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);
  EXPECT_EQ(Res.size(), static_cast<size_t>(0))
      << "Item with corrupted binary file was read";

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  // Source file is empty
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  {
    std::ofstream FileStream(ItemDir + "/0.src",
                             std::ofstream::out | std::ofstream::trunc);
  }
  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);
  EXPECT_EQ(Res.size(), static_cast<size_t>(0))
      << "Item with corrupted binary file was read";
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

// Death tests (ASSERT_DEATH) rely on assert which is not available in release
// mode.
#ifndef NDEBUG
  // Unexpected 2 binaries in a single file.
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  {
    std::ofstream FileStream(ItemDir + "/0.bin",
                             std::ofstream::out | std::ofstream::trunc);
    // Emulate binaries for 2 devices in a single file.
    FileStream << 2 << 12 << "123456789012" << 4 << "1234";
    FileStream.close();
    EXPECT_FALSE(FileStream.fail())
        << "Failed to create a file containing 2 binaries";
  }
  ASSERT_DEATH(detail::PersistentDeviceCodeCache::getItemFromDisc(
                   {Dev}, {&Img}, {}, BuildOptions),
               "NumBinaries == 1");
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
#endif
}

/* Checks that lock file affects cache operations as expected:
 *  - new cache item is created if existing one is locked on write operation;
 *  - cache miss happens on read operation.
 */
TEST_P(PersistentDeviceCodeCache, LockFile) {
  std::string BuildOptions{"--obsolete-lock"};
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));

  // Create 1st cahe item
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_TRUE(llvm::sys::fs::exists(ItemDir + "/0.bin")) << "No file created";
  std::string LockFile = ItemDir + "/0.lock";
  EXPECT_FALSE(llvm::sys::fs::exists(LockFile)) << "Cache item locked";

  // Create lock file for the 1st cache item
  { std::ofstream File{LockFile}; }

  // Cache item is locked, cache miss happens on read
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc(
      {Dev}, {&Img}, {}, BuildOptions);
  EXPECT_EQ(Res.size(), static_cast<size_t>(0)) << "Locked item was read";

  // Cache item is locked - new cache item to be created
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_TRUE(llvm::sys::fs::exists(ItemDir + "/1.bin")) << "No file created";

  // Second cache item is locked, cache miss happens on read
  { std::ofstream File{ItemDir + "/1.lock"}; }
  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);

  EXPECT_EQ(Res.size(), static_cast<size_t>(0)) << "Locked item was read";

  // First cache item was unlocked and successfully read
  std::remove(LockFile.c_str());
  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);
  for (size_t i = 0; i < Res.size(); ++i) {
    for (size_t j = 0; j < Res[i].size(); ++j) {
      EXPECT_EQ(Res[i][j], static_cast<unsigned char>(i))
          << "Corrupted image loaded from persistent cache";
    }
  }
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

#ifndef _WIN32
// llvm::sys::fs::setPermissions does not make effect on Windows
/* Checks cache behavior when filesystem read/write operations fail
 */
TEST_P(PersistentDeviceCodeCache, AccessDeniedForCacheDir) {
  std::string BuildOptions{"--build-options"};
  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_TRUE(llvm::sys::fs::exists(ItemDir + "/0.bin")) << "No file created";
  ASSERT_NO_ERROR(llvm::sys::fs::setPermissions(ItemDir + "/0.bin",
                                                llvm::sys::fs::no_perms));
  // No access to binary file new cache item to be created
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);
  EXPECT_TRUE(llvm::sys::fs::exists(ItemDir + "/1.bin")) << "No file created";

  ASSERT_NO_ERROR(llvm::sys::fs::setPermissions(ItemDir + "/1.bin",
                                                llvm::sys::fs::no_perms));
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc(
      {Dev}, {&Img}, {}, BuildOptions);

  // No image to be read due to lack of permissions from source file
  EXPECT_EQ(Res.size(), static_cast<size_t>(0))
      << "Read from the file without permissions.";

  ASSERT_NO_ERROR(llvm::sys::fs::setPermissions(ItemDir + "/0.bin",
                                                llvm::sys::fs::all_perms));
  ASSERT_NO_ERROR(llvm::sys::fs::setPermissions(ItemDir + "/1.bin",
                                                llvm::sys::fs::all_perms));

  Res = detail::PersistentDeviceCodeCache::getItemFromDisc({Dev}, {&Img}, {},
                                                           BuildOptions);
  // Image should be successfully read
  for (size_t i = 0; i < Res.size(); ++i) {
    for (size_t j = 0; j < Res[i].size(); ++j) {
      EXPECT_EQ(Res[i][j], static_cast<unsigned char>(i))
          << "Corrupted image loaded from persistent cache";
    }
  }
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}
#endif //_WIN32

// Unit tests for testing eviction in persistent cache.
TEST_P(PersistentDeviceCodeCache, BasicEviction) {

  // Cleanup the cache directory.
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  // Disable eviction for the time being.
  SetDiskCacheEvictionEnv("9000000");

  std::string BuildOptions{"--eviction"};
  // Put 3 items to the cache.
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  size_t SizeOfOneEntry = (size_t)(detail::getDirectorySize(ItemDir));

  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  // Retrieve 0.bin from the cache.
  auto Res = detail::PersistentDeviceCodeCache::getItemFromDisc(
      {Dev}, {&Img}, {}, BuildOptions);

  // Get the number of binary files in the cached item folder.
  auto BinFiles = getBinaryFileNames(ItemDir);
  EXPECT_EQ(BinFiles.size(), static_cast<size_t>(3))
      << "Missing binary files. Eviction should not have happened.";

  // Set SYCL_CACHE_MAX_SIZE.
  SetDiskCacheEvictionEnv(std::to_string(3 * SizeOfOneEntry).c_str());

  // Put 4th item to the cache. This should trigger eviction. Three of the
  // items should be evicted as we evict till the size of cache is less than
  // the half of cache size.
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  // We should have two binary files: 0.bin, 3.bin.
  BinFiles = getBinaryFileNames(ItemDir);
  EXPECT_EQ(BinFiles.size(), static_cast<size_t>(1))
      << "Eviction failed. Wrong number of binary files in the cache.";

  // Check that 1.bin, 2.bin, and 0.bin was evicted.
  for (const auto &File : BinFiles) {
    EXPECT_NE(File, "1.bin")
        << "Eviction failed. 1.bin should have been evicted.";
    EXPECT_NE(File, "2.bin")
        << "Eviction failed. 2.bin should have been evicted.";
    EXPECT_NE(File, "0.bin")
        << "Eviction failed. 0.bin should have been evicted.";
  }

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

// The cache size file can record less than what is on disk, e.g. when items
// were added while eviction was disabled. Eviction must then stop at zero
// instead of wrapping the size around and evicting every entry.
TEST_P(PersistentDeviceCodeCache, EvictionWithUnderCountedCacheSize) {
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  // Large limit: no eviction while the first items are added.
  SetDiskCacheEvictionEnv("9000000");

  std::string BuildOptions{"--eviction-undercount"};
  for (int I = 0; I < 3; ++I)
    detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                     BuildOptions, NativeProg);

  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  ASSERT_EQ(getBinaryFileNames(ItemDir).size(), static_cast<size_t>(3));

  // Size that the cache accounts for one item.
  size_t ItemSize = detail::getFileSize(ItemDir + "/0.bin") +
                    detail::getFileSize(ItemDir + "/0.src");
  ASSERT_GE(ItemSize, static_cast<size_t>(4));

  // Record 3/4 of one item although three items are on disk.
  const std::string CacheSizeFile = CacheRoot + "/cache_size.txt";
  {
    std::ofstream FileStream{CacheSizeFile, std::ios::trunc};
    FileStream << ItemSize * 3 / 4;
  }

  // Adding a 4th item brings the recorded size above the limit. Evicting the
  // oldest item leaves 3/4 of an item, still above half the limit, so a second
  // item is evicted: more than the recorded size.
  SetDiskCacheEvictionEnv(std::to_string(ItemSize).c_str());
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  EXPECT_EQ(getBinaryFileNames(ItemDir).size(), static_cast<size_t>(2))
      << "Eviction removed a wrong number of items.";

  // The size written back must not have wrapped around.
  std::ifstream FileStream{CacheSizeFile};
  size_t RecordedSize = std::numeric_limits<size_t>::max();
  FileStream >> RecordedSize;
  EXPECT_LE(RecordedSize, ItemSize);
  FileStream.close();

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

// An access time file holding a value that does not fit in uint64_t must be
// treated as the oldest entry and evicted first, not sorted last.
TEST_P(PersistentDeviceCodeCache, EvictionWithOverflowingAccessTime) {
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  // Large limit: no eviction while the first items are added.
  SetDiskCacheEvictionEnv("9000000");

  std::string BuildOptions{"--eviction-overflow"};
  for (int I = 0; I < 3; ++I)
    detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                     BuildOptions, NativeProg);

  std::string ItemDir = detail::PersistentDeviceCodeCache::getCacheItemPath(
      *detail::getSyclObjImpl(Dev), {&Img}, {}, BuildOptions);
  ASSERT_EQ(getBinaryFileNames(ItemDir).size(), static_cast<size_t>(3));
  size_t SizeOfOneEntry = (size_t)(detail::getDirectorySize(ItemDir)) / 3;

  // 0 and 1 are old; 2 holds UINT64_MAX + 1.
  auto WriteAccessTime = [&](int Idx, const char *Value) {
    std::ofstream FileStream{ItemDir + "/" + std::to_string(Idx) +
                                 "_access_time.txt",
                             std::ios::trunc};
    FileStream << Value;
  };
  WriteAccessTime(0, "1");
  WriteAccessTime(1, "2");
  WriteAccessTime(2, "18446744073709551616");

  // Adding a 4th item triggers eviction of three items. The newest one must
  // survive; with the bug, item 2 sorted last and survived instead.
  SetDiskCacheEvictionEnv(std::to_string(3 * SizeOfOneEntry).c_str());
  detail::PersistentDeviceCodeCache::putItemToDisc({Dev}, {&Img}, {},
                                                   BuildOptions, NativeProg);

  auto BinFiles = getBinaryFileNames(ItemDir);
  ASSERT_EQ(BinFiles.size(), static_cast<size_t>(1))
      << "Eviction failed. Wrong number of binary files in the cache.";
  EXPECT_EQ(BinFiles[0], "3.bin")
      << "Entry with an out-of-range access time was not evicted first.";

  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(ItemDir));
}

// Unit test for testing size file creation and update, concurrently.
TEST_P(PersistentDeviceCodeCache, ConcurentReadWriteCacheFileSize) {
  // Cleanup the cache directory.
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  // Insanely large value (1GB) to not trigger eviction. This test just
  // checks for deadlocks/crashes when updating the size file concurrently.
  SetDiskCacheEvictionEnv("1000000000");
  ConcurentReadWriteCache(1, 100);
}

// Unit test for adding and evicting cache, concurrently.
TEST_P(PersistentDeviceCodeCache, ConcurentReadWriteCacheEviction) {
  // Cleanup the cache directory.
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  SetDiskCacheEvictionEnv("1000");
  ConcurentReadWriteCache(2, 100);
}

// Unit test for ensuring that os_utils::getDirectorySize is thread-safe.
TEST_P(PersistentDeviceCodeCache, ConcurentDirectorySizeCalculation) {
  // Cleanup the cache directory.
  std::string CacheRoot = detail::PersistentDeviceCodeCache::getRootDir();
  ASSERT_NO_ERROR(llvm::sys::fs::remove_directories(CacheRoot));
  ASSERT_NO_ERROR(llvm::sys::fs::create_directories(CacheRoot));

  // Spawn multiple threads to calculate the size of the directory concurrently
  // and adding/removing file simultaneously.
  constexpr size_t ThreadCount = 50;
  Barrier b(ThreadCount);
  {
    auto testLambda = [&](std::size_t threadId) {
      b.wait();
      // Create a file named: test_file_<thread_id>.txt
      std::string FileName =
          CacheRoot + "/test_file_" + std::to_string(threadId) + ".txt";
      std::ofstream FileStream(FileName,
                               std::ofstream::out | std::ofstream::trunc);
      FileStream << "Test file for thread: " << threadId;
      FileStream.close();

      // Calculate the size of the directory.
      [[maybe_unused]] auto i = detail::getDirectorySize(CacheRoot, true);

      // Remove the created file.
      ASSERT_NO_ERROR(llvm::sys::fs::remove(FileName));
    };

    ThreadPool MPool(ThreadCount, testLambda);
  }
}

INSTANTIATE_TEST_SUITE_P(PersistentDeviceCodeCacheImpl,
                         PersistentDeviceCodeCache,
                         ::testing::Values(SYCL_DEVICE_BINARY_TYPE_SPIRV,
                                           SYCL_DEVICE_BINARY_TYPE_NATIVE));
} // namespace
