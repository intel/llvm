// RUN: %clangxx -fsycl --offload-host-only -S -emit-llvm -o - %s \
// RUN:   | FileCheck %s --implicit-check-not=submit_with_event_impl \
// RUN:       --implicit-check-not=submit_without_event_impl \
// RUN:       --implicit-check-not=7handler

// This test checks that the queue enqueue functions launch a free function
// kernel whose parameters are all processed trivially without a handler:
// the host code calls the direct submit entry point and never builds a command
// group. The check covers the whole module, so every launch in this file has to
// take the direct path.

// CHECK: declare {{.*}}submit_free_function_direct_without_event_impl

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/free_function_traits.hpp>
#include <sycl/ext/oneapi/work_group_scratch_memory.hpp>
#include <sycl/marray.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

struct Trivial {
  int *Ptr;
  float Value;
};

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::single_task_kernel))
void singleTask(int *, const int, Trivial, sycl::id<1>) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void ndRange(int, float *, Trivial, sycl::marray<int, 3>) {}

// Device copyable without being trivially copyable.
struct DeviceCopyable {
  DeviceCopyable(int Value) : Value(Value) {}
  DeviceCopyable(const DeviceCopyable &Other) : Value(Other.Value) {}
  int Value;
};

template <> struct sycl::is_device_copyable<DeviceCopyable> : std::true_type {};

static_assert(!std::is_trivially_copyable_v<DeviceCopyable>);
static_assert(sycl::is_device_copyable_v<DeviceCopyable>);

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::single_task_kernel))
void deviceCopyable(DeviceCopyable) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::single_task_kernel))
void noParams() {}

void launch(sycl::queue &Q, int *Ptr) {
  syclexp::single_task(Q, syclexp::kernel_function<singleTask>, Ptr, 1,
                       Trivial{Ptr, 2.f}, sycl::id<1>{3});
  syclexp::single_task(Q, syclexp::kernel_function<noParams>);
  syclexp::single_task(Q, syclexp::kernel_function<deviceCopyable>,
                       DeviceCopyable{1});

  sycl::nd_range<1> Range{16, 4};
  syclexp::nd_launch(Q, Range, syclexp::kernel_function<ndRange>, 1, nullptr,
                     Trivial{}, sycl::marray<int, 3>{});
  syclexp::launch_config Config{
      Range, syclexp::properties{syclexp::work_group_scratch_size(16)}};
  syclexp::nd_launch(Q, Config, syclexp::kernel_function<ndRange>, 1, nullptr,
                     Trivial{}, sycl::marray<int, 3>{});
}
