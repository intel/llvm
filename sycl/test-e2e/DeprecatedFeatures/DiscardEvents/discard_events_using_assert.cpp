//===-------------------discard_events_using_assert.cpp--------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Verifies that the last parameter is not `nullptr` for
/// urEnqueueKernelLaunchWithArgsExp when the queue has the discard_events
/// property.
///
//===----------------------------------------------------------------------===//
// RUN: %{build} -o %t.out
// RUN: env SYCL_UR_TRACE=2 %{run-100} %t.out &> %t.txt && \
// RUN: FileCheck %s --input-file %t.txt

// CHECK: <--- urEnqueueKernelLaunchWithArgsExp
// CHECK-NOT: ({{.*}}.phEvent = nullptr
// CHECK: -> UR_RESULT_SUCCESS
// CHECK: The test passed.

#include "discard_events_kernel_using_assert.hpp"
