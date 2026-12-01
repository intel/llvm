// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Checks that the work_group_size property embedded via
// sycl_khr_kernel_properties is applied to kernels launched with the
// sycl_ext_oneapi_enqueue_functions free functions, through both the queue and
// the handler, with and without a launch_config: a launch that matches it
// succeeds, and one with another work-group size throws.

#define __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/khr/kernel_properties.hpp>
#include <sycl/reduction.hpp>
#include <sycl/usm.hpp>

#include <iostream>

namespace kp = sycl::khr::property;
namespace syclex = sycl::ext::oneapi::experimental;
using namespace sycl;

constexpr std::size_t WGSize = 16;

struct WGKernel {
  std::size_t *Out;
  void operator()(nd_item<1> It) const {
    if (It.get_global_linear_id() == 0)
      *Out = It.get_local_range(0);
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<WGSize>;
  }
};

struct WGReductionKernel {
  std::size_t *Out;
  template <typename Reducer>
  void operator()(nd_item<1> It, Reducer &Sum) const {
    if (It.get_global_linear_id() == 0)
      *Out = It.get_local_range(0);
    Sum += 1;
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<WGSize>;
  }
};

struct SingleTaskKernel {
  std::size_t *Out;
  void operator()() const { *Out = 1; }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<1>;
  }
};

template <typename F> bool throws(errc Code, F &&Func) {
  try {
    Func();
  } catch (const sycl::exception &E) {
    return E.code() == Code;
  }
  return false;
}

int main() {
  queue Q;
  if (WGSize > Q.get_device().get_info<info::device::max_work_group_size>())
    return 0;

  std::size_t *Out = malloc_shared<std::size_t>(1, Q);
  int *Sum = malloc_shared<int>(1, Q);
  int Failures = 0;

  // Launches `Launch` with a matching and a mismatching local size.
  auto Check = [&](const char *What, auto Launch) {
    *Out = 0;
    Launch(nd_range<1>{WGSize * 4, WGSize});
    Q.wait();
    if (*Out != WGSize) {
      std::cerr << What << " positive failed\n";
      ++Failures;
    }
    if (!throws(errc::nd_range, [&] {
          Launch(nd_range<1>{WGSize * 4, WGSize / 2});
          Q.wait();
        })) {
      std::cerr << What << " negative failed\n";
      ++Failures;
    }
  };

  Check("nd_launch(queue)",
        [&](nd_range<1> R) { syclex::nd_launch(Q, R, WGKernel{Out}); });
  Check("nd_launch(handler)", [&](nd_range<1> R) {
    syclex::submit(
        Q, [&](handler &CGH) { syclex::nd_launch(CGH, R, WGKernel{Out}); });
  });
  Check("nd_launch(queue, launch_config)", [&](nd_range<1> R) {
    syclex::nd_launch(Q, syclex::launch_config{R}, WGKernel{Out});
  });
  Check("nd_launch(handler, launch_config)", [&](nd_range<1> R) {
    syclex::submit(Q, [&](handler &CGH) {
      syclex::nd_launch(CGH, syclex::launch_config{R}, WGKernel{Out});
    });
  });
  // Only the matching launch runs.
  *Sum = 0;
  Check("nd_launch(queue, reduction)", [&](nd_range<1> R) {
    syclex::nd_launch(Q, R, WGReductionKernel{Out}, reduction(Sum, plus<>()));
  });
  if (*Sum != WGSize * 4) {
    std::cerr << "nd_launch(queue, reduction) sum failed\n";
    ++Failures;
  }

  *Out = 0;
  syclex::single_task(Q, SingleTaskKernel{Out});
  Q.wait();
  if (*Out != 1) {
    std::cerr << "single_task(queue) failed\n";
    ++Failures;
  }

  free(Sum, Q);
  free(Out, Q);
  return Failures;
}
