// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "fixtures.h"

// Runs on every device, also those without graph support: if the device
// doesn't support graph-external events, the flag is rejected even before the
// capture state is checked.
using urEnqueueEventsWaitWithBarrierExtGraphExternalAnyDeviceTest =
    uur::urQueueTest;
UUR_INSTANTIATE_DEVICE_TEST_SUITE(
    urEnqueueEventsWaitWithBarrierExtGraphExternalAnyDeviceTest);

TEST_P(urEnqueueEventsWaitWithBarrierExtGraphExternalAnyDeviceTest,
       InvalidUnsupportedFeature) {
  ur_bool_t supported = false;
  UUR_ASSERT_SUCCESS_OR_UNSUPPORTED(
      urDeviceGetInfo(device, UR_DEVICE_INFO_GRAPH_EXTERNAL_EVENTS_SUPPORT_EXP,
                      sizeof(supported), &supported, nullptr));
  if (supported) {
    GTEST_SKIP() << "Graph-external events are supported";
  }

  ur_exp_enqueue_ext_properties_t props{
      UR_STRUCTURE_TYPE_EXP_ENQUEUE_EXT_PROPERTIES, nullptr,
      UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL};
  ur_event_handle_t event = nullptr;
  ASSERT_EQ_RESULT(
      UR_RESULT_ERROR_UNSUPPORTED_FEATURE,
      urEnqueueEventsWaitWithBarrierExt(queue, &props, 0, nullptr, &event));
  ASSERT_EQ(event, nullptr);
}
