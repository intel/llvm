//===--------- event.hpp - Level Zero Adapter -----------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <stack>

#include <unified-runtime/ur_api.h>
#include <ur/ur.hpp>
#include <ze_api.h>

#include "adapters/level_zero/v2/queue_api.hpp"
#include "common.hpp"
#include "common/ur_ref_count.hpp"
#include "event_provider.hpp"

namespace ur::level_zero::v2 {

using ur_event_generation_t = int64_t;

class event_pool;

// Lets events trigger the submission of the batch of the batched queue that
// created them, without owning the queue. The queue empties `submitBatch` in
// its destructor, which waits for callbacks that are still running; events can
// outlive the queue and keep this object alive. `submitBatch` must not be a
// virtual call: the queue's vtable is rewritten when its destruction starts.
struct batch_owner {
  explicit batch_owner(std::function<ur_result_t(ur_event_generation_t)> submit)
      : submitBatch(std::move(submit)) {}

  ur_mutex mutex;
  std::function<ur_result_t(ur_event_generation_t)> submitBatch;
};

struct event_profiling_data_t {
  event_profiling_data_t(ze_event_handle_t hZeEvent) : hZeEvent(hZeEvent) {}

  // Cache the device timer resolution/mask and mark the event as
  // timestamp-recording.
  void initTimestampRecording(ur_device_handle_t hDevice);

  uint64_t getEventEndTimestamp();
  uint64_t *eventEndTimestampAddr();

  bool recordingStarted() const;

  // clear the profiling data, allowing the event to be reused
  // for a new command
  void reset();

private:
  ze_event_handle_t hZeEvent;

  // TODO: drop both alignas once GSD-13449 is fixed in the driver.
  // On some platforms the device's 8-byte write of the recorded timestamp also
  // rewrites the rest of the aligned 64-byte block around it, with stale
  // contents. Host writes to members sharing that block are lost - including
  // timestampRecorded, which then makes a recorded event report
  // UR_RESULT_ERROR_PROFILING_INFO_NOT_AVAILABLE. Keep the timestamp in a block
  // of its own; both alignas are needed for that.
  alignas(64) uint64_t recordEventEndTimestamp = 0;
  alignas(64) uint64_t adjustedEventEndTimestamp = 0;

  // Timer resolution in nanoseconds (converted from cycles/sec)
  double zeTimerResolution = 0;
  uint64_t timestampMaxValue = 0;

  bool timestampRecorded = false;
};

struct ur_event_handle_t_ : v2::ur_object_t {
public:
  // The variant alternative encodes how the L0 event handle is torn down:
  // - cache_borrowed_event: pooled event; it is returned to the pool.
  // - ze_event_handle_t: standalone/native event; the wrapper's ownZeHandle
  //   flag controls whether zeEventDestroy runs on destruction.
  // - ipc_event_handle_t: opened from an IPC handle in another process;
  //   torn down via zeEventCounterBasedCloseIpcHandle.
  using event_variant =
      std::variant<v2::raii::cache_borrowed_event, v2::raii::ze_event_handle_t,
                   v2::raii::ipc_event_handle_t>;

  ur_event_handle_t_(ur_context_handle_t hContext,
                     v2::raii::cache_borrowed_event eventAllocation,
                     v2::event_pool *pool);

  ur_event_handle_t_(ur_context_handle_t hContext,
                     ur_native_handle_t hNativeEvent,
                     const ur_event_native_properties_t *pProperties);

  ur_event_handle_t_(ur_context_handle_t hContext, event_variant hZeEvent,
                     v2::event_flags_t flags);

  // Set the queue and command that this event is associated with
  void setQueue(ur_queue_t_ *hNewQueue);
  void setCommandType(ur_command_t newCommandType);

  // For batched queues
  // Set the batch that this event is associated with, and the owner used to
  // submit it
  void setBatch(std::shared_ptr<batch_owner> owner,
                ur_event_generation_t batch_generation);
  // Ensure that the batch associated with this event is submitted for
  // execution, otherwise the event will never be signalled
  void onWaitListUse();

  void reset();
  ze_event_handle_t getZeEvent() const;

  ur_result_t retain();

  // releases event immediately, or adds to a list for deffered deletion
  ur_result_t release();

  // releases a signaled and no longer in-use event, that's on the
  // deffered events list in the queue
  ur_result_t releaseDeferred();

  // Tells if this event was created as a timestamp event, allowing profiling
  // info even if profiling is not enabled.
  bool isTimestamped() const;

  // Tells if this event comes from a pool that has profiling enabled.
  bool isProfilingEnabled() const;

  // True for IPC-shareable events.
  bool isIpcCapable() const;

  // True for events opened via urIPCOpenEventHandleExp.
  bool isIpcImported() const;

  // Queue associated with this event. Can be nullptr (for native events)
  ur_queue_t_ *getQueue() const;

  // Context associated with this event
  ur_context_handle_t getContext() const;

  // Get the type of the command that this event is associated with
  ur_command_t getCommandType() const;

  std::optional<ur_event_generation_t> getBatch() const;

  // Get the device associated with this event
  ur_device_handle_t getDevice() const;

  // Mark this event as recording a GPU-written global timestamp, obtainable via
  // urEventGetProfilingInfo. setQueue must be called first.
  void initTimestampRecording();

  // Get pointer to the timestamp storage, and ze event handle.
  // Caller is responsible for signaling the event once the timestamp is ready.
  std::pair<uint64_t *, ze_event_handle_t> getEventEndTimestampAndHandle();

  uint64_t getEventEndTimestamp();

  ur::RefCount RefCount;

  bool isCounter() const { return flags & v2::EVENT_FLAGS_COUNTER; }

private:
  ur_event_handle_t_(ur_context_handle_t hContext, event_variant hZeEvent,
                     v2::event_flags_t flags, v2::event_pool *pool);

protected:
  ur_context_handle_t hContext;

  // Pool is used if and only if this is a pooled event
  v2::event_pool *event_pool = nullptr;
  event_variant hZeEvent;

  // queue and commandType that this event is associated with, set by enqueue
  // commands
  ur_queue_t_ *hQueue = nullptr;
  // Both are set for events created by batched queues
  std::shared_ptr<batch_owner> batchOwner;
  std::optional<ur_event_generation_t> batchGeneration;
  ur_command_t commandType = UR_COMMAND_FORCE_UINT32;
  ur_device_handle_t hDevice = nullptr;

  v2::event_flags_t flags;
  event_profiling_data_t profilingData;
};

} // namespace ur::level_zero::v2
