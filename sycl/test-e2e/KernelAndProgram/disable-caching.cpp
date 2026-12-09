// This test ensures created program/kernels are not retained
// if and only if caching is disabled.

// RUN: %{build} -o %t.out
// RUN: env ZE_DEBUG=-6 SYCL_UR_TRACE=2 SYCL_CACHE_IN_MEM=0 %{run} %t.out \
// RUN: | FileCheck %s
// The cached programs and kernels are released at the very end of the program,
// by which point the UR trace output has moved from stdout to stderr.
// RUN: env ZE_DEBUG=-6 SYCL_UR_TRACE=2 %{run} %t.out 2>&1 \
// RUN: | FileCheck %s --check-prefixes=CHECK-CACHE%if !windows %{,CHECK-RELEASE%}

#include <sycl/detail/core.hpp>

#include <sycl/kernel_bundle.hpp>
#include <sycl/specialization_id.hpp>
#include <sycl/usm.hpp>

using namespace sycl;

constexpr specialization_id<int> spec_id;

int main() {
  queue q;
  // iteration 0:
  // CHECK: <--- urProgramCreate
  // CHECK-NOT: <--- urProgramRetain
  // CHECK: <--- urKernelCreate
  // CHECK-NOT: <--- urKernelRetain
  // CHECK: <--- urEnqueueKernelLaunch
  // CHECK: <--- urProgramRelease
  // CHECK: <--- urKernelRelease
  // CHECK: <--- urEventWait
  // iteration 1:
  // CHECK: <--- urProgramCreate
  // CHECK-NOT: <--- urProgramRetain
  // CHECK: <--- urKernelCreate
  // CHECK-NOT: <--- urKernelRetain
  // CHECK: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK: <--- urProgramRelease
  // CHECK: <--- urKernelRelease
  // CHECK: <--- urEventWait

  // iteration 0:
  // CHECK-CACHE: <--- urProgramCreate
  // CHECK-CACHE: <--- urProgramRetain
  // CHECK-CACHE-NOT: <--- urProgramRetain
  // CHECK-CACHE: <--- urKernelCreate
  // CHECK-CACHE: <--- urKernelRetain
  // CHECK-CACHE-NOT: <--- urKernelCreate
  // CHECK-CACHE: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK-CACHE-NOT: <--- urProgramRelease
  // CHECK-CACHE: <--- urEventWait
  // iteration 1:
  // CHECK-CACHE: <--- urEnqueueKernelLaunch
  // CHECK-CACHE-NOT: <--- urProgramRelease
  // CHECK-CACHE: <--- urEventWait
  for (int i = 0; i < 2; ++i)
    q.single_task([] {}).wait();

  // CHECK: <--- urProgramCreate
  // CHECK-NOT: <--- urProgramRetain
  // CHECK: <--- urKernelCreate
  // CHECK-NOT: <--- urKernelRetain
  // CHECK: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK: <--- urKernelRelease
  // CHECK: <--- urProgramRelease
  // CHECK: <--- urEventWait

  // CHECK-CACHE: <--- urProgramCreate
  // CHECK-CACHE: <--- urProgramRetain
  // CHECK-CACHE-NOT: <--- urProgramRetain
  // CHECK-CACHE: <--- urKernelCreate
  // CHECK-CACHE: <--- urKernelRetain
  // CHECK-CACHE-NOT: <--- urKernelCreate
  // CHECK-CACHE: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK-CACHE: <--- urKernelRelease
  // CHECK-CACHE: <--- urProgramRelease
  // CHECK-CACHE: <--- urEventWait

  // CHECK: <--- urProgramCreate
  // CHECK-NOT: <--- urProgramRetain
  // CHECK: <--- urKernelCreate
  // CHECK-NOT: <--- urKernelRetain
  // CHECK: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK: <--- urKernelRelease
  // CHECK: <--- urProgramRelease
  // CHECK: <--- urEventWait

  // CHECK-CACHE: <--- urProgramCreate
  // CHECK-CACHE: <--- urProgramRetain
  // CHECK-CACHE-NOT: <--- urProgramRetain
  // CHECK-CACHE: <--- urKernelCreate
  // CHECK-CACHE: <--- urKernelRetain
  // CHECK-CACHE-NOT: <--- urKernelCreate
  // CHECK-CACHE: <--- urEnqueueKernelLaunchWithArgsExp
  // CHECK-CACHE: <--- urKernelRelease
  // CHECK-CACHE: <--- urProgramRelease
  // CHECK-CACHE: <--- urEventWait
  auto *p = malloc_device<int>(1, q);
  for (int i = 0; i < 2; ++i)
    q.submit([&](handler &cgh) {
       cgh.set_specialization_constant<spec_id>(i);
       cgh.parallel_for(1, [=](auto, kernel_handler kh) {
         *p = kh.get_specialization_constant<spec_id>();
       });
     }).wait();

  free(p, q);
}

// On Windows, dlls unloading is inconsistent and if we try to release these UR
// objects manually, inconsistent hangs happen due to a race between unloading
// the UR adapters dlls (in addition to their dependency dlls) and the releasing
// of these UR objects. So, we currently shutdown without releasing them and
// windows should handle the memory cleanup.

// (Program cache releases at the end of the program, before the default
// context is released in late shutdown)
// CHECK-RELEASE: <--- urQueueRelease
// CHECK-RELEASE: <--- urKernelRelease
// CHECK-RELEASE: <--- urProgramRelease
// CHECK-RELEASE: <--- urKernelRelease
// CHECK-RELEASE: <--- urProgramRelease
// CHECK-RELEASE: <--- urKernelRelease
// CHECK-RELEASE: <--- urProgramRelease
// CHECK-RELEASE: <--- urKernelRelease
// CHECK-RELEASE: <--- urProgramRelease
// CHECK-RELEASE: <--- urContextRelease
