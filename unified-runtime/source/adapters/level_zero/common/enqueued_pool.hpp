//===--------- enqueued_pool.hpp - Level Zero Adapter ---------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

// Pulls in the L0 umf2urResult customization point (defines
// UMF_GET_PROVIDER_NATIVE_ERROR) and <umf_helpers.hpp> itself. Must precede any
// other include that reaches <umf_helpers.hpp>.
#include "helpers/shared_helpers.hpp"

#include "unified-runtime/ur_api.h"
#include <functional>
#include <optional>
#include <set>

#include <umf_pools/disjoint_pool_config_parser.hpp>

#include "ur_pool_manager.hpp"
#include <ur/ur.hpp>

namespace ur::level_zero {

class EnqueuedPool {
public:
  struct Allocation {
    void *Ptr;
    size_t Size;
    ::ur_event_handle_t Event;
    // Queue handle, used as an identifier for the associated queue.
    // This can either be a `ur_queue_handle_t` or a pointer to a v2 queue
    // object.
    void *Queue;
  };

  using event_release_callback_t = ur_result_t (*)(::ur_event_handle_t);
  using event_is_complete_callback_t = bool (*)(::ur_event_handle_t);
  using memory_free_callback_t = std::function<ur_result_t(void *)>;

  EnqueuedPool(event_release_callback_t EventReleaseFn,
               memory_free_callback_t MemFreeFn)
      : EventReleaseFn(std::move(EventReleaseFn)),
        MemFreeFn(std::move(MemFreeFn)) {}

  ~EnqueuedPool();
  std::optional<Allocation> getBestFit(size_t Size, void *Queue);
  void insert(void *Ptr, size_t Size, ::ur_event_handle_t Event, void *Queue);
  bool cleanup();
  bool
  cleanupForQueue(void *Queue,
                  event_is_complete_callback_t EventIsCompleteFn = nullptr);

private:
  struct Comparator {
    bool operator()(const Allocation &lhs, const Allocation &rhs) const {
      if (lhs.Queue != rhs.Queue) {
        return lhs.Queue < rhs.Queue; // Compare by queue handle first
      }
      if (lhs.Size != rhs.Size) {
        return lhs.Size < rhs.Size; // Then by size
      }
      return lhs.Ptr < rhs.Ptr; // Finally by pointer address
    }
  };

  using AllocationSet = std::set<Allocation, Comparator>;
  ur_mutex Mutex;
  AllocationSet Freelist;
  event_release_callback_t EventReleaseFn;
  memory_free_callback_t MemFreeFn;
};

} // namespace ur::level_zero
