//===--------- context.hpp - Level Zero Adapter --------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <unified-runtime/ur_api.h>

#include <ze_api.h>

#include <unordered_set>

#include "../common/interfaces.hpp"
#include "command_list_cache.hpp"
#include "common.hpp"
#include "common/ur_ref_count.hpp"
#include "event_pool_cache.hpp"
#include "logger/ur_logger.hpp"
#include "usm.hpp"

namespace ur::level_zero::v2 {

enum class PoolCacheType { Immediate, Regular };

struct ur_context_handle_t_ : ur_context_common_t {
  ur_context_handle_t_(ze_context_handle_t hContext, uint32_t numDevices,
                       const ur_device_handle_t *phDevices, bool ownZeContext);
  ~ur_context_handle_t_();

  ur_result_t retain();

  ur_usm_pool_handle_t getDefaultUSMPool();
  ur_usm_pool_handle_t getAsyncPool();

  uint64_t getMaxHostAllocSize() const { return maxHostAllocSize; }

  void addUsmPool(ur_usm_pool_handle_t hPool);
  void removeUsmPool(ur_usm_pool_handle_t hPool);
  void changeResidentDevice(ur_device_handle_t hDevice,
                            ur_device_handle_t peerDevice, bool isAdding);

  template <typename Func> void forEachUsmPool(Func func) {
    std::shared_lock<ur_shared_mutex> lock(Mutex);
    for (const auto &hPool : usmPoolHandles) {
      if (!func(hPool))
        break;
    }
  }

  std::vector<ur_device_handle_t>
  getDevicesWhoseAllocationsCanBeAccessedFrom(ur_device_handle_t hDevice);

  std::vector<ur_device_handle_t>
  getDevicesWhichCanAccessAllocationsPresentOn(ur_device_handle_t hDevice);

  event_pool &getNativeEventsPool() { return nativeEventsPool; }
  command_list_cache_t &getCommandListCache() { return commandListCache; }
  event_pool_cache &getEventPoolCache(PoolCacheType type) {
    switch (type) {
    case PoolCacheType::Immediate:
      return eventPoolCacheImmediate;
    case PoolCacheType::Regular:
      return eventPoolCacheRegular;
    }
    UR_FFAILURE("Requested invalid event pool cache type");
  }

  event_pool_cache &getReusableEventPoolCache() {
    return reusableEventPoolCache;
  }

  ur_exp_graph_handle_t getGraphFromZeHandle(ze_graph_handle_t zeGraph) {
    auto it = zeToUrGraphMap.find(zeGraph);
    return (it != zeToUrGraphMap.end()) ? it->second : nullptr;
  }

  void registerGraph(ze_graph_handle_t zeGraph, ur_exp_graph_handle_t hGraph) {
    zeToUrGraphMap[zeGraph] = hGraph;
  }

  void unregisterGraph(ze_graph_handle_t zeGraph) {
    zeToUrGraphMap.erase(zeGraph);
  }

  // Normalized result of zeCommandListIsGraphCaptureEnabledExp:
  // ZE_RESULT_QUERY_TRUE, ZE_RESULT_QUERY_FALSE (also if the query, or graph
  // capture on the list, is not supported), or an error.
  ze_result_t queryGraphCaptureState(ze_command_list_handle_t commandList);

  // Kernels appended to a capturing command list are referenced by the graph
  // being recorded, not by the list. The context holds them until the capture
  // ends, because ending a capture also ends the forks recorded on other
  // command lists.
  // Call with GraphMapMutex held (shared), right after the kernel append.
  // Returns the number of kernels retained for commandList.
  size_t retainCapturedKernel(ze_command_list_handle_t commandList,
                              ur_kernel_handle_t hKernel);
  // Hand the kernels of endingList to hGraph. Every other list that is not
  // known to be capturing (a possible fork) shares its kernels with hGraph:
  // hGraph gets its own references and the list keeps its entry until its
  // own capture end or finish, so that the kernels stay alive whichever
  // capture the list belongs to.
  // Call with GraphMapMutex held exclusively, right after ending the capture.
  void transferCapturedKernels(ur_exp_graph_handle_t hGraph,
                               ze_command_list_handle_t endingList);
  // Release the kernels retained for commandList if it is not capturing.
  // If the list is being destroyed while it may still be capturing, the graph
  // that needs its kernels is unknown, so keep them until the context is
  // destroyed.
  // Returns the number of kernels still retained for commandList.
  size_t releaseCapturedKernels(ze_command_list_handle_t commandList,
                                bool listDestroyed);
  // Same, for a caller that already holds GraphMapMutex (in any mode).
  size_t releaseCapturedKernelsLocked(ze_command_list_handle_t commandList,
                                      bool listDestroyed);

  ur::RefCount RefCount;

  ur_shared_mutex GraphMapMutex;

private:
  // Largest maxMemAllocSize among the context's devices.
  // Zero means relaxed allocation limits are enabled or no limit is available.
  uint64_t maxHostAllocSize = 0;

  const raii::ze_context_handle_t hContext;
  command_list_cache_t commandListCache;
  event_pool_cache eventPoolCacheImmediate;
  event_pool_cache eventPoolCacheRegular;
  event_pool_cache reusableEventPoolCache;

  // pool used for urEventCreateWithNativeHandle when native handle is NULL
  // (uses non-counter based events to allow for signaling from host)
  event_pool nativeEventsPool;

  ur_usm_pool_handle_t_ defaultUSMPool;
  ur_usm_pool_handle_t_ asyncPool;
  std::list<ur_usm_pool_handle_t> usmPoolHandles;

  // Graph fork-join may occur from direct L0 submissions, so we must map
  // L0 graph handles to UR handles to query across different command list
  // managers. Caller must protect accesses with GraphMapMutex.
  std::unordered_map<ze_graph_handle_t, ur_exp_graph_handle_t> zeToUrGraphMap;

  // Captured kernels by command list; each kernel holds one reference per
  // entry. Lock order: GraphMapMutex, then capturedKernelsMutex.
  struct captured_kernels_t {
    std::unordered_set<ur_kernel_handle_t> kernels;
    // Already shared with a graph whose capture ended on another list, see
    // transferCapturedKernels. Reset whenever a kernel is recorded.
    bool sharedWithGraph = false;
  };
  ur_mutex capturedKernelsMutex;
  std::unordered_map<ze_command_list_handle_t, captured_kernels_t>
      capturedKernels;
  // Kernels of destroyed lists that may still have been capturing, one
  // reference each. The graph that needs them is unknown, so they are held
  // until the context is destroyed. Protected by capturedKernelsMutex.
  std::unordered_set<ur_kernel_handle_t> orphanedKernels;
};

} // namespace ur::level_zero::v2
