//===--------- enqueued_pool.cpp - Level Zero Adapter ---------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "enqueued_pool.hpp"
#include "../usm.hpp"

#include <unified-runtime/ur_api.h>

namespace ur::level_zero {

EnqueuedPool::~EnqueuedPool() { cleanup(); }

std::optional<EnqueuedPool::Allocation> EnqueuedPool::getBestFit(size_t Size,
                                                                 void *Queue) {
  auto Lock = std::lock_guard(Mutex);

  Allocation Alloc = {nullptr, Size, nullptr, Queue};

  auto It = Freelist.lower_bound(Alloc);
  if (It != Freelist.end() && It->Size >= Size && It->Queue == Queue) {
    Allocation BestFit = *It;
    Freelist.erase(It);

    return BestFit;
  }

  return std::nullopt;
}

void EnqueuedPool::insert(void *Ptr, size_t Size, ::ur_event_handle_t Event,
                          void *Queue) {
  auto Lock = std::lock_guard(Mutex);

  Freelist.emplace(Allocation{Ptr, Size, Event, Queue});
}

bool EnqueuedPool::cleanup() {
  auto Lock = std::lock_guard(Mutex);
  auto FreedAllocations = !Freelist.empty();

  auto Ret [[maybe_unused]] = UR_RESULT_SUCCESS;
  for (auto It : Freelist) {
    Ret = MemFreeFn(It.Ptr);
    assert(Ret == UR_RESULT_SUCCESS);

    if (It.Event)
      EventReleaseFn(It.Event);
  }
  Freelist.clear();

  return FreedAllocations;
}

bool EnqueuedPool::cleanupForQueue(
    void *Queue, event_is_complete_callback_t EventIsCompleteFn) {
  auto Lock = std::lock_guard(Mutex);

  Allocation Alloc = {nullptr, 0, nullptr, Queue};
  // first allocation on the freelist with the specific queue
  auto It = Freelist.lower_bound(Alloc);

  bool FreedAllocations = false;

  auto Ret [[maybe_unused]] = UR_RESULT_SUCCESS;
  while (It != Freelist.end() && It->Queue == Queue) {
    if (EventIsCompleteFn && (!It->Event || !EventIsCompleteFn(It->Event))) {
      ++It;
      continue;
    }
    Ret = MemFreeFn(It->Ptr);
    assert(Ret == UR_RESULT_SUCCESS);

    if (It->Event)
      EventReleaseFn(It->Event);

    // Erase the current allocation and move to the next one
    It = Freelist.erase(It);
    FreedAllocations = true;
  }

  return FreedAllocations;
}

} // namespace ur::level_zero
