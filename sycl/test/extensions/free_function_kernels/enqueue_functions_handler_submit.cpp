// RUN: %clangxx -fsycl --offload-host-only -S -emit-llvm -o - %s \
// RUN:   | FileCheck %s \
// RUN:       --implicit-check-not=submit_free_function_direct_without_event_impl

// This test checks that the queue enqueue functions launch a free function
// kernel through the handler when one of its parameters is not processed
// trivially. The check covers the whole module, so no launch in this file may
// take the direct path.

// CHECK: declare {{.*}}submit_without_event_impl

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/free_function_traits.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::single_task_kernel))
void singleTask(int *, sycl::accessor<int, 1>) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void ndRange(int, sycl::sampler) {}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void workGroupMemory(syclexp::work_group_memory<int>) {}

void launch(sycl::queue &Q, int *Ptr, sycl::buffer<int, 1> &Buf) {
  sycl::accessor<int, 1> Acc{Buf};
  syclexp::single_task(Q, syclexp::kernel_function<singleTask>, Ptr, Acc);

  sycl::sampler Sampler{sycl::coordinate_normalization_mode::unnormalized,
                        sycl::addressing_mode::none,
                        sycl::filtering_mode::nearest};
  sycl::nd_range<1> Range{16, 4};
  syclexp::nd_launch(Q, Range, syclexp::kernel_function<ndRange>, 1, Sampler);
  syclexp::launch_config Config{Range};
  syclexp::nd_launch(Q, Config, syclexp::kernel_function<ndRange>, 1, Sampler);
  syclexp::nd_launch(Q, Range, syclexp::kernel_function<workGroupMemory>,
                     syclexp::work_group_memory<int>{syclexp::indeterminate});
}
