// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: ./sysman_free_memory-test

#include "sysman_memory.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>
#include <thread>

namespace {

TEST(SysmanMemoryScopeCache, ReusesScopeAcrossConcurrentQueries) {
  ur::level_zero::SysmanMemoryScopeCache Cache;
  std::atomic<unsigned> Queries{0};
  auto Query = [&](std::optional<uint32_t> &Id) {
    ++Queries;
    Id = 1;
    return UR_RESULT_SUCCESS;
  };
  std::vector<std::thread> Threads;
  for (unsigned I = 0; I != 8; ++I) {
    Threads.emplace_back([&] {
      std::optional<uint32_t> Id;
      EXPECT_EQ(Cache.get({nullptr, true, false}, Query, Id),
                UR_RESULT_SUCCESS);
      EXPECT_EQ(Id, 1u);
    });
  }
  for (auto &Thread : Threads)
    Thread.join();
  EXPECT_EQ(Queries.load(), 1u);
}

TEST(SysmanMemoryScopeCache, CachesUnsupportedButRetriesDeviceErrors) {
  ur::level_zero::SysmanMemoryScopeCache Cache;
  unsigned Queries = 0;
  ur_result_t Result = UR_RESULT_ERROR_DEVICE_LOST;
  auto Query = [&](std::optional<uint32_t> &) {
    ++Queries;
    return Result;
  };
  std::optional<uint32_t> Id = 42;
  EXPECT_EQ(Cache.get({nullptr, true, false}, Query, Id),
            UR_RESULT_ERROR_DEVICE_LOST);
  Result = UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  for (unsigned I = 0; I != 2; ++I) {
    EXPECT_EQ(Cache.get({nullptr, true, false}, Query, Id),
              UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
    EXPECT_EQ(Id, 42u);
  }
  EXPECT_EQ(Queries, 2u);
}

TEST(SysmanMemoryScopeCache, ExceptionClearsInFlightState) {
  ur::level_zero::SysmanMemoryScopeCache Cache;
  unsigned Queries = 0;
  auto ThrowingQuery = [&](std::optional<uint32_t> &) -> ur_result_t {
    ++Queries;
    throw std::runtime_error("topology query failed");
  };
  std::optional<uint32_t> Id;
  EXPECT_THROW((void)Cache.get({nullptr, true, false}, ThrowingQuery, Id),
               std::runtime_error);
  auto Query = [&](std::optional<uint32_t> &ScopedId) {
    ++Queries;
    ScopedId = 7;
    return UR_RESULT_SUCCESS;
  };
  EXPECT_EQ(Cache.get({nullptr, true, false}, Query, Id), UR_RESULT_SUCCESS);
  EXPECT_EQ(Id, 7u);
  EXPECT_EQ(Queries, 2u);
}

TEST(SysmanMemoryScopeCache, RecomputesForDifferentSysmanInputs) {
  ur::level_zero::SysmanMemoryScopeCache Cache;
  unsigned Queries = 0;
  auto Query = [&](std::optional<uint32_t> &Id) {
    ++Queries;
    Id.reset();
    return UR_RESULT_SUCCESS;
  };
  int HandleStorage;
  auto Handle = reinterpret_cast<zes_device_handle_t>(&HandleStorage);
  const ur::level_zero::SysmanMemoryScopeCache::Key Keys[] = {
      {nullptr, true, false},
      {Handle, true, false},
      {Handle, false, false},
      {Handle, false, true}};
  for (const auto &Key : Keys) {
    for (unsigned I = 0; I != 2; ++I) {
      std::optional<uint32_t> Id = 42;
      EXPECT_EQ(Cache.get(Key, Query, Id), UR_RESULT_SUCCESS);
      EXPECT_FALSE(Id.has_value());
    }
  }
  EXPECT_EQ(Queries, 4u);
}

TEST(SysmanMemoryScope, SharedRootsSelectOneTile) {
  std::optional<uint32_t> Id;
  ASSERT_EQ(ur::level_zero::getSysmanRootMemoryScope(0, {1}, false, Id),
            UR_RESULT_SUCCESS);
  EXPECT_EQ(Id, 0u);
  ASSERT_EQ(ur::level_zero::getSysmanRootMemoryScope(1, {0}, false, Id),
            UR_RESULT_SUCCESS);
  EXPECT_EQ(Id, 1u);
}

TEST(SysmanMemoryScope, IndependentRootKeepsWholeDevice) {
  std::optional<uint32_t> Id = 1;
  ASSERT_EQ(ur::level_zero::getSysmanRootMemoryScope(0, {}, false, Id),
            UR_RESULT_SUCCESS);
  EXPECT_FALSE(Id.has_value());
}

TEST(SysmanMemoryScope, AmbiguousOrHiddenTileIsUnsupported) {
  std::optional<uint32_t> Id;
  EXPECT_EQ(ur::level_zero::getSysmanRootMemoryScope(0, {0}, false, Id),
            UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
  EXPECT_EQ(ur::level_zero::getSysmanRootMemoryScope(0, {}, true, Id),
            UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
  EXPECT_EQ(ur::level_zero::getSysmanRootMemoryScope(1, {0}, true, Id),
            UR_RESULT_SUCCESS);
  EXPECT_EQ(Id, 1u);
}

struct Module {
  ze_bool_t OnSubdevice;
  uint32_t SubdeviceId;
  uint64_t Free;
  unsigned StateQueries = 0;
};

class SysmanFreeMemoryTest : public ::testing::Test {
protected:
  ur_result_t read(std::optional<uint32_t> SubdeviceId, uint64_t &Free) {
    return ur::level_zero::readSysmanFreeMemory(
        Handles, SubdeviceId,
        [this](zes_mem_handle_t Handle, zes_mem_properties_t *Properties) {
          const auto &Memory = *reinterpret_cast<Module *>(Handle);
          Properties->onSubdevice = Memory.OnSubdevice;
          Properties->subdeviceId = Memory.SubdeviceId;
          return PropertiesResult;
        },
        [this](zes_mem_handle_t Handle, zes_mem_state_t *State) {
          auto &Memory = *reinterpret_cast<Module *>(Handle);
          ++Memory.StateQueries;
          State->free = Memory.Free;
          return StateResult;
        },
        Free);
  }

  void setModules(std::initializer_list<Module *> Modules) {
    Handles.clear();
    for (auto *Memory : Modules)
      Handles.push_back(reinterpret_cast<zes_mem_handle_t>(Memory));
  }

  std::vector<zes_mem_handle_t> Handles;
  ur_result_t PropertiesResult = UR_RESULT_SUCCESS;
  ur_result_t StateResult = UR_RESULT_SUCCESS;
};

TEST_F(SysmanFreeMemoryTest, AllocationOnlyChangesOwningTile) {
  Module Tile0{true, 0, 64};
  Module Tile1{true, 1, 64};
  setModules({&Tile0, &Tile1});
  uint64_t Free = 0;
  for (uint32_t Id : {0, 1}) {
    ASSERT_EQ(read(Id, Free), UR_RESULT_SUCCESS);
    EXPECT_EQ(Free, 64u);
  }
  Tile0.Free -= 60;
  ASSERT_EQ(read(0, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 4u);
  ASSERT_EQ(read(1, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 64u);
  Tile1.Free -= 32;
  ASSERT_EQ(read(0, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 4u);
  ASSERT_EQ(read(1, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 32u);
}

TEST_F(SysmanFreeMemoryTest, MissingOrUnscopedTileDataIsUnsupported) {
  Module Unscoped{false, 0, 64};
  setModules({&Unscoped});
  uint64_t Free = 123;
  for (uint32_t Id : {0, 1}) {
    EXPECT_EQ(read(Id, Free), UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
    EXPECT_EQ(Free, 123u);
  }
  EXPECT_EQ(Unscoped.StateQueries, 0u);

  Unscoped.OnSubdevice = true;
  EXPECT_EQ(read(1, Free), UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
  EXPECT_EQ(Free, 123u);
  EXPECT_EQ(Unscoped.StateQueries, 0u);
  Handles.clear();
  EXPECT_EQ(read(std::nullopt, Free), UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION);
}

TEST_F(SysmanFreeMemoryTest, WholeCardAndSingleTileKeepTheirMemory) {
  Module Tile0{true, 0, 4};
  Module Tile1{true, 1, 64};
  setModules({&Tile0, &Tile1});
  uint64_t Free = 0;
  ASSERT_EQ(read(std::nullopt, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 68u);

  // The ID of an unscoped single-tile module must not affect its ownership.
  Module SingleTile{false, 99, 64};
  setModules({&SingleTile});
  ASSERT_EQ(read(std::nullopt, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 64u);
}

TEST_F(SysmanFreeMemoryTest, SumsOnlyScopedModulesAndAcceptsExhaustedMemory) {
  Module Unscoped{false, 1, 128};
  Module Tile0{true, 0, 64};
  Module Tile1A{true, 1, 2};
  Module Tile1B{true, 1, 3};
  setModules({&Unscoped, &Tile0, &Tile1A, &Tile1B});
  uint64_t Free = 0;
  ASSERT_EQ(read(1, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 5u);
  EXPECT_EQ(Unscoped.StateQueries, 0u);
  EXPECT_EQ(Tile0.StateQueries, 0u);

  Tile1A.Free = Tile1B.Free = 0;
  ASSERT_EQ(read(1, Free), UR_RESULT_SUCCESS);
  EXPECT_EQ(Free, 0u);
}

TEST_F(SysmanFreeMemoryTest, QueryErrorsAreNotReportedAsFreeMemory) {
  Module Tile{true, 0, 64};
  setModules({&Tile});
  uint64_t Free = 123;
  PropertiesResult = UR_RESULT_ERROR_DEVICE_LOST;
  EXPECT_EQ(read(0, Free), UR_RESULT_ERROR_DEVICE_LOST);
  EXPECT_EQ(Free, 123u);
  EXPECT_EQ(Tile.StateQueries, 0u);

  PropertiesResult = UR_RESULT_SUCCESS;
  StateResult = UR_RESULT_ERROR_DEVICE_LOST;
  EXPECT_EQ(read(0, Free), UR_RESULT_ERROR_DEVICE_LOST);
  EXPECT_EQ(Free, 123u);
}

} // namespace
