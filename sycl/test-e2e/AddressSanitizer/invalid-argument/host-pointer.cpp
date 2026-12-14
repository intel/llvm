// REQUIRES: linux, cpu || (gpu && level_zero)
// RUN: %{build} %device_asan_flags -O2 -g -o %t
// RUN: env UR_LAYER_ASAN_OPTIONS="detect_kernel_arguments:1" %{run} %t 2>&1 | FileCheck --check-prefixes %if aspect-usm_system_allocations %{ CHECK-SYSTEM-USM %} %else %{ CHECK-NO-SYSTEM-USM %} %s

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>

int main() {
  sycl::queue Q;
  auto *array = sycl::malloc_device<uintptr_t>(1, Q);
  auto hostPtr = new int;

  Q.submit([&](sycl::handler &h) {
    h.single_task<class MyKernel>([=]() { array[0] = (uintptr_t)hostPtr; });
  });
  Q.wait();

  // A pointer that isn't a known USM allocation is reported only on devices
  // without shared system USM; devices with it can access host memory.
  // CHECK-NO-SYSTEM-USM: ERROR: DeviceSanitizer: invalid-argument
  // CHECK-NO-SYSTEM-USM: The {{[0-9]+}}th argument {{.*}} is not a USM pointer
  // CHECK-SYSTEM-USM-NOT: ERROR: DeviceSanitizer: invalid-argument
  // CHECK-SYSTEM-USM: PASS

  sycl::free(array, Q);
  delete hostPtr;
  puts("PASS\n");
  return 0;
}
