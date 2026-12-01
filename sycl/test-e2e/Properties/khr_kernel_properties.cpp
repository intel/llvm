// RUN: %{build} -Wno-error=incorrect-sub-group-size -o %t.out
// RUN: %{run} %t.out

// XFAIL: target-native_cpu
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/20142

// Checks that the work_group_size and sub_group_size properties embedded via
// sycl_khr_kernel_properties are applied to the kernel: a launch that matches
// them succeeds, and one with another work-group size or on a device without
// the sub-group size throws, also for kernels with reductions. The
// work_group_size_hint property is only checked to compile and run.

#define __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
#include <sycl/detail/core.hpp>
#include <sycl/khr/kernel_properties.hpp>
#include <sycl/reduction.hpp>
#include <sycl/sub_group.hpp>
#include <sycl/usm.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>

namespace kp = sycl::khr::property;
using namespace sycl;

template <std::size_t WGSize> struct WGKernel {
  std::size_t *Out;
  void operator()(nd_item<1> It) const {
    if (It.get_global_linear_id() == 0)
      *Out = It.get_local_range(0);
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<WGSize>;
  }
};

template <std::size_t WGSize> struct WGReductionKernel {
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

template <std::uint32_t SGSize> struct SGKernel {
  std::size_t *Out;
  void operator()(nd_item<1> It) const {
    if (It.get_global_linear_id() == 0)
      *Out = It.get_sub_group().get_max_local_range()[0];
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::sub_group_size<SGSize>;
  }
};

struct WGHintKernel {
  void operator()(nd_item<1>) const {}
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size_hint<16>;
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

// Launches a kernel embedding sub_group_size<S>, which succeeds if the device
// supports S and throws otherwise.
template <std::uint32_t S> bool checkSG(queue &Q, std::size_t *Out) {
  auto Sizes = Q.get_device().get_info<info::device::sub_group_sizes>();
  if (std::find(Sizes.begin(), Sizes.end(), S) == Sizes.end())
    return throws(errc::kernel_not_supported, [&] {
      Q.parallel_for(nd_range<1>{S, S}, SGKernel<S>{Out}).wait();
    });
  *Out = 0;
  Q.parallel_for(nd_range<1>{S * 4, S}, SGKernel<S>{Out}).wait();
  return *Out == S;
}

int main() {
  queue Q;
  device Dev = Q.get_device();
  std::size_t *Out = malloc_shared<std::size_t>(1, Q);
  int Failures = 0;
  auto Check = [&](bool Cond, const char *What) {
    if (!Cond) {
      std::cerr << What << " failed\n";
      ++Failures;
    }
  };

  constexpr std::size_t WGSize = 16;
  if (WGSize <= Dev.get_info<info::device::max_work_group_size>()) {
    *Out = 0;
    Q.parallel_for(nd_range<1>{WGSize * 4, WGSize}, WGKernel<WGSize>{Out})
        .wait();
    Check(*Out == WGSize, "work_group_size positive");
    Check(throws(errc::nd_range,
                 [&] {
                   Q.parallel_for(nd_range<1>{WGSize * 4, WGSize / 2},
                                  WGKernel<WGSize>{Out})
                       .wait();
                 }),
          "work_group_size negative");

    int *Sum = malloc_shared<int>(1, Q);
    *Sum = 0;
    *Out = 0;
    Q.submit([&](handler &CGH) {
       CGH.parallel_for(nd_range<1>{WGSize * 4, WGSize},
                        reduction(Sum, plus<>()),
                        WGReductionKernel<WGSize>{Out});
     }).wait();
    Check(*Out == WGSize && *Sum == WGSize * 4,
          "work_group_size reduction positive");
    Check(throws(errc::nd_range,
                 [&] {
                   Q.submit([&](handler &CGH) {
                      CGH.parallel_for(nd_range<1>{WGSize * 4, WGSize / 2},
                                       reduction(Sum, plus<>()),
                                       WGReductionKernel<WGSize>{Out});
                    }).wait();
                 }),
          "work_group_size reduction negative");
    free(Sum, Q);
  }

  Check(checkSG<8>(Q, Out), "sub_group_size<8>");
  Check(checkSG<16>(Q, Out), "sub_group_size<16>");
  Check(checkSG<32>(Q, Out), "sub_group_size<32>");

  Q.parallel_for(nd_range<1>{64, 16}, WGHintKernel{}).wait();

  free(Out, Q);
  return Failures;
}
