//===-------------------assert_in_one_kernel_ndebug.cpp--------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Tests disabling device assertion handling in an application.
/// Verifies that the assertion isn't reported and the application prints
/// "The test ended." before termination.
///
//===----------------------------------------------------------------------===//
// RUN: %clangxx -fsycl %{sycl_target_opts} -DNDEBUG %S/assert_in_one_kernel.cpp -o %t.out
// RUN: %{run} %t.out 2>&1 | FileCheck %s
//
// CHECK-NOT: from assert statement
// CHECK: The test ended.
