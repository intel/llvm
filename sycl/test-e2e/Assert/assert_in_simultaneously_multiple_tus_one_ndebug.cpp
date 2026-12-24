//===---------assert_in_simultaneously_multiple_tus_one_ndebug.cpp---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Tests device-side assertion failures in kernels defined in two translation
/// units and submitted concurrently by four host threads, each using its own
/// queue. Defines NDEBUG in the second translation unit only. Verifies that an
/// assertion diagnostic from the first translation unit is printed, none from
/// the second is printed, and the program does not reach normal completion.
///
//===----------------------------------------------------------------------===//
// XFAIL: (opencl && gpu)
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/11364

// UNSUPPORTED: level_zero && gpu
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/24228

// RUN: %{build} %cxx_std_optionc++20 -DDEFINE_NDEBUG_INFILE2 \
// RUN: %S/assert_in_simultaneously_multiple_tus.cpp %S/Inputs/kernels_in_file2.cpp -o %t.out %threads_lib
// RUN: %if cpu %{ %{run} %t.out &> %t.cpu.txt ; \
// RUN: FileCheck %s --input-file %t.cpu.txt --implicit-check-not="this message from file2" %}
// Enable indirect access tracking to defer releasing buffer allocations until
// the asynchronous kernels complete. The test waits on each queue after the
// buffer-owning helper returns.
// Suppress runtime messages so the test can match toolchain assert output.
// DEFINE: %{gpu_env} = env SYCL_PI_LEVEL_ZERO_TRACK_INDIRECT_ACCESS_MEMORY=1 SYCL_PI_SUPPRESS_ERROR_MESSAGE=1
// RUN: %if gpu %{ %{gpu_env} %{run} %t.out &> %t.gpu.txt ; \
// RUN: FileCheck %s --input-file %t.gpu.txt --implicit-check-not="this message from file2" %}

// CHECK:      this message from file1
// CHECK-NOT:  The test ended.
