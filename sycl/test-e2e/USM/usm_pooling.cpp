// REQUIRES: level_zero
// RUN: %{build} -o %t.out

// UNSUPPORTED: level_zero_v2_adapter
// UNSUPPORTED-INTENDED: this test uses a Legacy allocator-configuration
// variable name, and checks a residency call sequence that L0v2 does not
// reproduce. Whether L0v2 should honor the Legacy configuration name, and
// how residency should be covered for L0v2, are open questions.

// UNSUPPORTED: windows
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/21556

// UNSUPPORTED: level_zero_usm_pooling_disabled
// UNSUPPORTED-INTENDED: USM pooling is disabled in the Level Zero adapter on
// Xe2 or newer devices with Intel L0 driver build at least
// UR_L0_USM_POOLING_DISABLED_MIN_DRIVER_BUILD.

// Allocate 2 items of 2MB. Free 2. Allocate 3 more of 2MB.

// With no pooling: 1,2,3,4,5 allocs lead to ZE call.
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR=1 %{run} %t.out h 2>&1 | FileCheck %s --check-prefix CHECK-NOPOOL
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR=1 %{run} %t.out d 2>&1 | FileCheck %s --check-prefix CHECK-NOPOOL
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR=1 %{run} %t.out s 2>&1 | FileCheck %s --check-prefix CHECK-NOPOOL

// With pooling enabled and MaxPooolable=1MB: 1,2,3,4,5 allocs lead to ZE call.
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;1M,4,64K" %{run} %t.out h 2>&1 | FileCheck %s --check-prefix CHECK-12345
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;1M,4,64K" %{run} %t.out d 2>&1 | FileCheck %s --check-prefix CHECK-12345
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;1M,4,64K" %{run} %t.out s 2>&1 | FileCheck %s --check-prefix CHECK-12345

// With pooling enabled and capacity=1: 1,2,4,5 allocs lead to ZE call.
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,1,64K" %{run} %t.out h 2>&1 | FileCheck %s --check-prefix CHECK-1245
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,1,64K" %{run} %t.out d 2>&1 | FileCheck %s --check-prefix CHECK-1245
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,1,64K" %{run} %t.out s 2>&1 | FileCheck %s --check-prefix CHECK-1245

// With pooling enabled and MaxPoolSize=2MB: 1,2,4,5 allocs lead to ZE call.
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";2M;2M,4,64K" %{run} %t.out h 2>&1 | FileCheck %s --check-prefix CHECK-1245
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";2M;2M,4,64K" %{run} %t.out d 2>&1 | FileCheck %s --check-prefix CHECK-1245
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";2M;2M,4,64K" %{run} %t.out s 2>&1 | FileCheck %s --check-prefix CHECK-1245

// With pooling enabled and SlabMinSize of 4 MB: 1,5 allocs lead to ZE call.
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,4,4M" %{run} %t.out h 2>&1 | FileCheck %s --check-prefix CHECK-15
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,4,4M" %{run} %t.out d 2>&1 | FileCheck %s --check-prefix CHECK-15
// RUN: env UR_L0_DEBUG=1 SYCL_PI_LEVEL_ZERO_USM_RESIDENT=0 SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR=";;2M,4,4M" %{run} %t.out s 2>&1 | FileCheck %s --check-prefix CHECK-15

#include "sycl/detail/core.hpp"

#include <sycl/usm.hpp>

#include <iostream>
using namespace sycl;

constexpr size_t SIZE = 2 * 1024 * 1024;

void test_host(context C) {

  void *ph1 = malloc_host(SIZE, C);
  void *ph2 = malloc_host(SIZE, C);
  free(ph1, C);
  free(ph2, C);
  void *ph3 = malloc_host(SIZE, C);
  void *ph4 = malloc_host(SIZE, C);
  void *ph5 = malloc_host(SIZE, C);
  free(ph3, C);
  free(ph4, C);
  free(ph5, C);
}

void test_device(context C, device D) {

  void *ph1 = malloc_device(SIZE, D, C);
  void *ph2 = malloc_device(SIZE, D, C);
  free(ph1, C);
  free(ph2, C);
  void *ph3 = malloc_device(SIZE, D, C);
  void *ph4 = malloc_device(SIZE, D, C);
  void *ph5 = malloc_device(SIZE, D, C);
  free(ph3, C);
  free(ph4, C);
  free(ph5, C);
}

void test_shared(context C, device D) {

  void *ph1 = malloc_shared(SIZE, D, C);
  void *ph2 = malloc_shared(SIZE, D, C);
  free(ph1, C);
  free(ph2, C);
  void *ph3 = malloc_shared(SIZE, D, C);
  void *ph4 = malloc_shared(SIZE, D, C);
  void *ph5 = malloc_shared(SIZE, D, C);
  free(ph3, C);
  free(ph4, C);
  free(ph5, C);
}

int main(int argc, char *argv[]) {
  queue Q;
  device D = Q.get_device();
  context C = Q.get_context();

  if (*argv[1] == 'h') {
    std::cerr << "Test zeMemAllocHost\n";
    test_host(C);
  } else if (*argv[1] == 'd') {
    std::cerr << "Test zeMemAllocDevice\n";
    test_device(C, D);
  } else if (*argv[1] == 's') {
    std::cerr << "Test zeMemAllocShared\n";
    test_shared(C, D);
  }

  return 0;
}

// CHECK-NOPOOL: Test [[API:zeMemAllocHost|zeMemAllocDevice|zeMemAllocShared]]
// CHECK-NOPOOL-NEXT:  zeDeviceGetMemoryAccessProperties
// CHECK-NOPOOL-NEXT:  [[API]](
// CHECK-NOPOOL-NEXT:  [[API]](
// CHECK-NOPOOL:  zeMemFree
// CHECK-NOPOOL:  zeMemFree
// CHECK-NOPOOL-NEXT:  [[API]](
// CHECK-NOPOOL-NEXT:  [[API]](
// CHECK-NOPOOL-NEXT:  [[API]](

// CHECK-12345: Test [[API:zeMemAllocHost|zeMemAllocDevice|zeMemAllocShared]]
// CHECK-12345-NEXT:  zeDeviceGetMemoryAccessProperties
// CHECK-12345-NEXT:  [[API]](
// CHECK-12345-NEXT:  [[API]](
// CHECK-12345:  zeMemFree
// CHECK-12345:  zeMemFree
// CHECK-12345-NEXT:  [[API]](
// CHECK-12345-NEXT:  [[API]](
// CHECK-12345-NEXT:  [[API]](

// CHECK-1245: Test [[API:zeMemAllocHost|zeMemAllocDevice|zeMemAllocShared]]
// CHECK-1245-NEXT:  zeDeviceGetMemoryAccessProperties
// CHECK-1245-NEXT:  [[API]](
// CHECK-1245-NEXT:  [[API]](
// CHECK-1245:  zeMemFree
// CHECK-1245-NEXT:  [[API]](
// CHECK-1245-NEXT:  [[API]](

// CHECK-15: Test [[API:zeMemAllocHost|zeMemAllocDevice|zeMemAllocShared]]
// CHECK-15-NEXT:  zeDeviceGetMemoryAccessProperties
// CHECK-15-NEXT:  [[API]](
// CHECK-15-NEXT:  [[API]](
// CHECK-15:  zeMemFree
