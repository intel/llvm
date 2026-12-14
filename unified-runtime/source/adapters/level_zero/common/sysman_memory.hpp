// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <unified-runtime/ur_api.h>
#include <zes_api.h>

#include <condition_variable>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

namespace ur::level_zero {

class SysmanMemoryScopeCache {
public:
  using Key = std::tuple<zes_device_handle_t, bool, bool>;

  template <typename Query>
  ur_result_t get(const Key &KeyValue, Query QueryScope,
                  std::optional<uint32_t> &SubdeviceId) {
    std::unique_lock<std::mutex> Lock(Mutex);
    for (;;) {
      if (CachedKey && *CachedKey == KeyValue && !InProgress) {
        if (CachedResult == UR_RESULT_SUCCESS)
          SubdeviceId = CachedId;
        return CachedResult;
      }
      // Wait for any in-flight query so expensive Level Zero work is not
      // duplicated for the same single-slot cache.
      if (InProgress) {
        Ready.wait(Lock);
        continue;
      }
      InProgress = true;
      break;
    }
    Lock.unlock();

    std::optional<uint32_t> Id;
    ur_result_t Result = UR_RESULT_SUCCESS;
    try {
      Result = QueryScope(Id);
    } catch (...) {
      // Clear the in-flight flag so waiters are not stranded forever.
      Lock.lock();
      InProgress = false;
      Ready.notify_all();
      throw;
    }

    Lock.lock();
    InProgress = false;
    // Device errors are not permanent topology decisions.
    if (Result != UR_RESULT_SUCCESS &&
        Result != UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION) {
      Ready.notify_all();
      return Result;
    }
    CachedKey = KeyValue;
    CachedResult = Result;
    CachedId = Id;
    Ready.notify_all();
    if (CachedResult == UR_RESULT_SUCCESS)
      SubdeviceId = CachedId;
    return CachedResult;
  }

private:
  std::mutex Mutex;
  std::condition_variable Ready;
  bool InProgress = false;
  // Sysman handle, legacy initialization mode, and presence of an affinity
  // mask.
  std::optional<Key> CachedKey;
  ur_result_t CachedResult = UR_RESULT_SUCCESS;
  std::optional<uint32_t> CachedId;
};

inline ur_result_t
getSysmanRootMemoryScope(uint32_t CoreId, const std::vector<uint32_t> &PeerIds,
                         bool MayHaveHiddenPeers,
                         std::optional<uint32_t> &SubdeviceId) {
  SubdeviceId.reset();
  // With masked enumeration, no visible peers cannot prove a single-tile card.
  // Rejecting this also disables reporting on indistinguishable single-tile
  // GPUs.
  if (PeerIds.empty())
    return MayHaveHiddenPeers ? UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION
                              : UR_RESULT_SUCCESS;
  for (auto PeerId : PeerIds) {
    if (PeerId == CoreId)
      return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }
  SubdeviceId = CoreId;
  return UR_RESULT_SUCCESS;
}

template <typename GetProperties, typename GetState>
ur_result_t readSysmanFreeMemory(const std::vector<zes_mem_handle_t> &Modules,
                                 std::optional<uint32_t> SubdeviceId,
                                 GetProperties GetModuleProperties,
                                 GetState GetModuleState,
                                 uint64_t &FreeMemory) {
  uint64_t Total = 0;
  bool FoundModule = false;
  for (auto Module : Modules) {
    zes_mem_properties_t Properties{};
    Properties.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
    auto Result = GetModuleProperties(Module, &Properties);
    if (Result != UR_RESULT_SUCCESS)
      return Result;

    // An unscoped module's subdeviceId is undefined, not tile zero.
    if (SubdeviceId &&
        (!Properties.onSubdevice || Properties.subdeviceId != *SubdeviceId))
      continue;

    zes_mem_state_t State{};
    State.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
    Result = GetModuleState(Module, &State);
    if (Result != UR_RESULT_SUCCESS)
      return Result;
    Total += State.free;
    FoundModule = true;
  }
  if (!FoundModule)
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  FreeMemory = Total;
  return UR_RESULT_SUCCESS;
}

} // namespace ur::level_zero
