// REQUIRES: aspect-usm_shared_allocations
// UNSUPPORTED: target-amd
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/16072

// RUN: %{build} -D__DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS -o %t.out
// RUN: %{run} %t.out

// Checks that sycl_khr_free_function_kernels kernels run with the arguments
// they are launched with, through the queue and handler launch functions and
// SYCL_KHR_KERNEL_CALL, and that a kernel taking a leading nd_item receives
// the nd_item of the calling work-item.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/free_function_queries.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/khr/free_function_kernels.hpp>
#include <sycl/usm.hpp>

namespace khr = sycl::khr;

SYCL_KHR_KERNEL()
void plain(float *p, float v) {
  size_t i = sycl::ext::oneapi::this_work_item::get_nd_item<1>()
                 .get_global_linear_id();
  p[i] = v;
}

SYCL_KHR_KERNEL()
void with_item(sycl::nd_item<1> it, float *p, float v) {
  p[it.get_global_linear_id()] = v + static_cast<float>(it.get_local_id(0));
}

template <int Dims, typename T>
SYCL_KHR_KERNEL()
void fill(sycl::nd_item<Dims> it, T *p, T v) {
  p[it.get_global_linear_id()] = v + static_cast<T>(it.get_group_linear_id());
}

SYCL_KHR_KERNEL()
void task(int *p, int v) { *p = v; }

constexpr size_t N = 64;
constexpr size_t L = 16;

int check_with_item(const float *p, float v) {
  int Failed = 0;
  for (size_t i = 0; i < N; ++i)
    Failed += p[i] != v + static_cast<float>(i % L);
  return Failed;
}

int main() {
  sycl::queue q;
  float *f = sycl::malloc_shared<float>(N, q);
  int *ip = sycl::malloc_shared<int>(N, q);
  sycl::range<1> global{N}, local{L};
  int Failed = 0;

  khr::launch_grouped(q, global, local, khr::kernel_function<plain>, f, 1.0f);
  q.wait();
  for (size_t i = 0; i < N; ++i)
    Failed += f[i] != 1.0f;

  khr::launch_grouped(q, global, local, khr::kernel_function<with_item>,
                      khr::nd_item_arg<1>, f, 100.0f);
  q.wait();
  Failed += check_with_item(f, 100.0f);

  q.submit([&](sycl::handler &h) {
     khr::launch_grouped(h, global, local, khr::kernel_function<with_item>,
                         khr::nd_item_arg<1>, f, 200.0f);
   }).wait();
  Failed += check_with_item(f, 200.0f);

  // The int argument converts to the float parameter, as in a call.
  khr::launch_grouped(
      q, global, local,
      SYCL_KHR_KERNEL_CALL(with_item, khr::nd_item_arg<1>, f, 7));
  q.wait();
  Failed += check_with_item(f, 7.0f);

  // Dims and T are deduced from the placeholder and the arguments.
  khr::launch_grouped(q, sycl::range<2>{8, 8}, sycl::range<2>{4, 4},
                      SYCL_KHR_KERNEL_CALL(fill, khr::nd_item_arg<2>, ip, 5));
  q.wait();
  for (size_t i = 0; i < N; ++i) {
    // Row-major 8x8 grid of 4x4 work-groups.
    size_t Row = i / 8, Col = i % 8;
    Failed += ip[i] != 5 + static_cast<int>((Row / 4) * 2 + Col / 4);
  }

  khr::launch_task(q, khr::kernel_function<task>, ip, 42);
  q.wait();
  Failed += ip[0] != 42;

  q.submit([&](sycl::handler &h) {
     khr::launch_task(h, SYCL_KHR_KERNEL_CALL(task, ip, 43));
   }).wait();
  Failed += ip[0] != 43;

  sycl::kernel_id Id = khr::get_kernel_id<with_item>();
  auto Bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      q.get_context(), {Id});
  Failed += !Bundle.has_kernel(Id);

  sycl::free(f, q);
  sycl::free(ip, q);
  return Failed;
}
