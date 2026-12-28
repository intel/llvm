//==--------------------- NativeRecordingMock.hpp---------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Mock UR native graph support and test fixture for the SYCL native-recording
// path.

#pragma once

#include "Common.hpp"

#include <gmock/gmock.h>
#include <sycl/ext/oneapi/experimental/reusable_events.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace NativeRecordingMock {

// UR function name and associated object handle for tracing UR calls.
struct TraceEntry {
  std::string EntryPoint;
  const void *Handle;
  // The call's UR event wait list (relevant for enqueue ops)
  std::optional<std::vector<ur_event_handle_t>> WaitList;
  // The event handle supplied as the output of a barrier call, if any.
  std::optional<ur_event_handle_t> OutputEvent;
  // The enqueue flags of a barrier call.
  ur_exp_enqueue_ext_flags_t Flags = 0;
};

// Unique per-graph state
struct GraphState {
  uint64_t Id = 0;
  bool IsEmpty = true;
  std::vector<ur_exp_graph_destruction_callback_t> DestructionCallbacks = {};
  std::vector<void *> DestructionCallbacksData = {};
};

inline constexpr uint64_t FirstGraphId = 1;

inline const experimental::properties External{experimental::graph_external{}};

// Singleton state the mock callbacks share.
struct MockState {
  bool SupportsNativeRecording = true;
  bool SupportsGraphExternalEvents = true;

  std::vector<TraceEntry> Trace;
  std::unordered_map<ur_exp_graph_handle_t, GraphState> Graphs;
  std::unordered_map<ur_queue_handle_t, ur_exp_graph_handle_t> PrimaryCapturing;
  std::unordered_map<ur_event_handle_t, ur_exp_event_flags_t> EventCreateFlags;
  uint64_t NextGraphId = FirstGraphId;

  GraphState &graph(ur_exp_graph_handle_t Handle);
};

MockState &state();

// Records a call to EntryPoint, optionally against the object it was about.
void trace(
    std::string EntryPoint, const void *Handle = nullptr,
    std::optional<std::vector<ur_event_handle_t>> WaitList = std::nullopt,
    std::optional<ur_event_handle_t> OutputEvent = std::nullopt,
    ur_exp_enqueue_ext_flags_t Flags = 0);

// Fails EntryPoint before its mock implementation runs while still tracing the
// call
#define FAIL_UR_BEFORE(EntryPoint, Error)                                      \
  mock::getCallbacks().set_before_callback(                                    \
      #EntryPoint, [](void *) -> ur_result_t {                                 \
        static_assert(Error != UR_RESULT_SUCCESS,                              \
                      "Injected error must be a failure");                     \
        NativeRecordingMock::trace(#EntryPoint);                               \
        return Error;                                                          \
      })

// Fails EntryPoint after its mock implementation ran
#define FAIL_UR_AFTER(EntryPoint, Error)                                       \
  mock::getCallbacks().set_after_callback(                                     \
      #EntryPoint, [](void *) -> ur_result_t {                                 \
        static_assert(Error != UR_RESULT_SUCCESS,                              \
                      "Injected error must be a failure");                     \
        return Error;                                                          \
      })

// Runs Operation, which is expected to throw, and checks the SYCL / UR error
// codes from the exception. The error message is returned to the user.
template <typename FnT>
std::string expectFailure(FnT Operation,
                          std::optional<ur_result_t> ExpectedUrError,
                          sycl::errc ExpectedCode = sycl::errc::runtime) {
  try {
    Operation();
  } catch (sycl::exception &E) {
    EXPECT_EQ(E.code(), ExpectedCode);
    if (ExpectedUrError) {
      EXPECT_EQ(sycl::detail::get_ur_error(E),
                static_cast<int32_t>(*ExpectedUrError));
      EXPECT_THAT(E.what(), ::testing::HasSubstr(
                                sycl::detail::codeToString(*ExpectedUrError)));
    }
    return E.what();
  }
  ADD_FAILURE() << "Expected an exception";
  return {};
}

size_t traceCount(std::string_view EntryPoint);

// Calls to EntryPoint that were about Handle, for tests with more than one
// graph or queue in flight.
size_t traceCount(std::string_view EntryPoint, const void *Handle);

// Position of the first call to EntryPoint, so that comparing two positions
// orders two calls. Fails the test and returns npos if it was never called.
size_t traceIndex(std::string_view EntryPoint);

using UrWaitLists = std::vector<std::vector<ur_event_handle_t>>;

// Event wait list seen by each call to EntryPoint, in call order.
UrWaitLists getUrWaitLists(std::string_view EntryPoint);

// Whether each call to urEnqueueEventsWaitWithBarrierExt, in call order, set
// UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL.
std::vector<bool> getUrBarrierGraphExternalFlags();

using UrOutputEvents = std::vector<std::optional<ur_event_handle_t>>;

// Output event of each call to urEnqueueEventsWaitWithBarrierExt, in call
// order.
UrOutputEvents getUrBarrierOutputEvents();

// Flags urEventCreateExp was called with to create Event.
ur_exp_event_flags_t getUrEventCreateFlags(ur_event_handle_t Event);

// Resets the mock state and registers the callbacks. Must run after the UrMock
// constructor. The default callbacks are meant to
// simulate "success" states. To test error handling, the user should override
// these defaults as needed.
void registerDefaultCallbacks();

} // namespace NativeRecordingMock

// Fixture for the native-recording path
class NativeRecordingTest : public ::testing::Test {
public:
  NativeRecordingTest();

protected:
  using ModifiableGraph =
      experimental::command_graph<experimental::graph_state::modifiable>;
  using ExecutableGraph =
      experimental::command_graph<experimental::graph_state::executable>;

  ModifiableGraph makeGraph();

  static ur_exp_graph_handle_t nativeHandle(const ModifiableGraph &Graph);

  static ur_exp_executable_graph_handle_t
  nativeHandle(const ExecutableGraph &ExecGraph);

  unittest::UrMock<> Mock;
  sycl::platform Plat;
  sycl::device Dev;
  sycl::queue Queue;
};
