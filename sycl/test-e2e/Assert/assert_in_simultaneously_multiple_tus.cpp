//===--------------assert_in_simultaneously_multiple_tus.cpp---------------===//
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
/// queue. Verifies that an assertion diagnostic from either translation unit
/// is printed and that the program does not reach normal completion.
///
//===----------------------------------------------------------------------===//
// XFAIL: (opencl && gpu)
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/11364

// UNSUPPORTED: gpu-intel-gen12
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/21023

// RUN: %{build} %cxx_std_optionc++20 %S/Inputs/kernels_in_file2.cpp -o %t.out %threads_lib
// Track indirect accesses so Level Zero does not release buffer allocations
// before the asynchronous kernels complete; each helper returns before Q->wait.
// Suppress runtime messages so the test can match toolchain assert output.
// DEFINE: %{gpu_env} = env SYCL_PI_LEVEL_ZERO_TRACK_INDIRECT_ACCESS_MEMORY=1 SYCL_PI_SUPPRESS_ERROR_MESSAGE=1
// RUN: %if gpu %{ %{gpu_env} %} %{run-100} %t.out &> %t.txt; FileCheck %s --input-file %t.txt

// CHECK:      {{this message from file1|this message from file2}}
// CHECK-NOT:  The test ended.

#include "Inputs/kernels_in_file2.hpp"
#include <cstdio>
#include <iostream>
#include <latch>
#include <memory>
#include <sycl/detail/core.hpp>
#include <thread>
#include <vector>

#ifdef DEFINE_NDEBUG_INFILE1
#define NDEBUG
#else
#undef NDEBUG
#endif

#include <cassert>

using namespace sycl;
using namespace sycl::access;

static constexpr size_t NUM_THREADS = 4;
static constexpr size_t BUFFER_SIZE = 10;

template <class kernel_name> void enqueueKernel(queue *Q, std::latch *Sync) {
  sycl::range<1> numOfItems{BUFFER_SIZE};
  sycl::buffer<int, 1> Buf(numOfItems);
  Sync->arrive_and_wait();

  Q->submit([&](handler &CGH) {
    auto Acc = Buf.template get_access<access_mode::read_write>(CGH);

    CGH.parallel_for<kernel_name>(numOfItems, [=](sycl::id<1> wiID) {
      Acc[wiID] = 0;
      if (wiID == BUFFER_SIZE - 1)
        assert(false && "this message from file1");
    });
  });
}

void runTestForTid(queue *Q, size_t Tid) {
  // Synchronize host threads before submitting their kernels to increase the
  // chance that the kernels run simultaneously.
  static std::latch Sync(NUM_THREADS);

  switch (Tid % 4) {
  case 0: {
    enqueueKernel<class kernel_name1>(Q, &Sync);
    Q->wait();
    break;
  }
  case 1: {
    enqueueKernel<class kernel_name2>(Q, &Sync);
    Q->wait();
    break;
  }
  case 2: {
    enqueueKernel_1_fromFile2(Q, &Sync);
    Q->wait();
    break;
  }
  case 3: {
    enqueueKernel_2_fromFile2(Q, &Sync);
    Q->wait();
    break;
  }
  }
}

int main() {
#ifndef __SYCL_DEVICE_ONLY__
  // On Windows, concurrent stderr output can be interleaved. Use line buffering
  // so FileCheck can match complete diagnostics.
  if (setvbuf(stderr, nullptr, _IOLBF, BUFSIZ)) {
    std::cerr << "Can't set line-buffering mode for stderr\n";
    return 1;
  }
#endif

  std::vector<std::thread> threadPool;
  threadPool.reserve(NUM_THREADS);

  std::vector<std::unique_ptr<queue>> Queues;
  for (size_t i = 0; i < NUM_THREADS; ++i) {
    Queues.push_back(std::make_unique<queue>());
  }

  for (size_t tid = 0; tid < NUM_THREADS; ++tid) {
    threadPool.push_back(std::thread(runTestForTid, Queues[tid].get(), tid));
  }

  for (auto &currentThread : threadPool) {
    currentThread.join();
  }

  std::cout << "The test ended." << std::endl;
  return 0;
}
