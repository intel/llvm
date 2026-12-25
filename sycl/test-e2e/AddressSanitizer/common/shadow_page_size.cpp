// REQUIRES: linux, gpu && level_zero
// RUN: %{build} %device_asan_flags -O0 -g -o %t.out
// RUN: env UR_LOG_SANITIZER=level:debug %{run} %t.out 2>&1 | FileCheck %s --implicit-check-not="[ERROR]"

// Shadow on GPU is mapped in 2 MiB pages, so the shadow of a multi-GB
// allocation doesn't take seconds to map 64 KiB at a time. The pages must lie
// inside the shadow reservation, so it has to start on a 2 MiB boundary.

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>

int main() {
  sycl::queue Q;
  // CHECK: ShadowMemory(Global, 0x{{[0-9a-f]*[02468ace]00000}} ~

  char *Array = sycl::malloc_device<char>(4 * 1024 * 1024, Q);
  // The shadow is mapped when a kernel is launched.
  Q.single_task<class MyKernel>([=] { Array[0] = 0; }).wait();
  // CHECK: urVirtualMemMap: 0x{{[0-9a-f]*[02468ace]00000}} ~ 0x{{[0-9a-f]*[13579bdf]fffff$}}
  sycl::free(Array, Q);
  return 0;
}
