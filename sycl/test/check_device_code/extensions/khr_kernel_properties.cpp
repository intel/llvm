// RUN: %clangxx -fsycl-device-only -S -Xclang -emit-llvm %s -o - | FileCheck %s
//
// Checks that the kernel properties embedded via
// sycl_khr_kernel_properties(sycl::khr::property::tag::kernel) are lowered to
// IR attributes, for each kind of kernel invocation.

#define __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
#include <sycl/sycl.hpp>

namespace kp = sycl::khr::property;
using namespace sycl::khr;

struct NDRangeKernel {
  void operator()(sycl::nd_item<2>) const {}
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return properties{kp::work_group_size<8, 4>, kp::work_group_size_hint<2, 2>,
                      kp::sub_group_size<16>};
  }
};

struct SingleTaskKernel {
  void operator()() const {}
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<1>;
  }
};

struct RangeKernel {
  void operator()(sycl::item<1>) const {}
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size<1, 2, 3>;
  }
};

struct ReductionKernel {
  template <typename T> void operator()(sycl::nd_item<1>, T &sum) const {
    sum += 1;
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::sub_group_size<32>;
  }
};

struct RangeReductionKernel {
  template <typename T> void operator()(sycl::id<1>, T &sum) const { sum += 1; }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::work_group_size_hint<8>;
  }
};

struct MultiReductionKernel {
  template <typename T, typename U>
  void operator()(sycl::nd_item<1>, T &sum, U &max) const {
    sum += 1;
    max.combine(1);
  }
  auto sycl_khr_kernel_properties(kp::tag::kernel) const {
    return kp::sub_group_size<16>;
  }
};

struct ListKernel {
  void operator()(sycl::nd_item<1>) const {}
};

struct ListReductionKernel {
  template <typename T> void operator()(sycl::nd_item<1>, T &sum) const {
    sum += 1;
  }
};

void test(sycl::queue &q, int *sum) {
  q.submit([&](sycl::handler &cgh) {
    // CHECK-DAG: spir_kernel void @{{.*}}NDRangeKernel{{.*}} #[[NDRangeAttrs:[0-9]+]]
    cgh.parallel_for<class NDRangeKernel>(sycl::nd_range<2>{{16, 16}, {8, 4}},
                                          NDRangeKernel{});
    // CHECK-DAG: spir_kernel void @{{.*}}SingleTaskKernel{{.*}} #[[SingleTaskAttrs:[0-9]+]]
    cgh.single_task<class SingleTaskKernel>(SingleTaskKernel{});
    // Range rounding generates a second kernel wrapping the function object;
    // both get the property.
    // CHECK-DAG: spir_kernel void @_ZTS11RangeKernel() {{.*}} #[[RangeAttrs:[0-9]+]]
    // CHECK-DAG: spir_kernel void @{{.*}}RoundedRangeKernel{{.*}}RangeKernel{{.*}} #[[RoundedRangeAttrs:[0-9]+]]
    cgh.parallel_for<class RangeKernel>(sycl::range<1>{1000}, RangeKernel{});
    // CHECK-DAG: spir_kernel void @{{.*}}ReductionKernel{{.*}} #[[ReductionAttrs:[0-9]+]]
    cgh.parallel_for<class ReductionKernel>(
        sycl::nd_range<1>{1024, 64}, sycl::reduction(sum, sycl::plus<int>()),
        ReductionKernel{});
    // CHECK-DAG: spir_kernel void @{{.*}}RangeReductionKernel{{.*}} #[[RangeReductionAttrs:[0-9]+]]
    cgh.parallel_for<class RangeReductionKernel>(
        sycl::range<1>{1000}, sycl::reduction(sum, sycl::plus<int>()),
        RangeReductionKernel{});
    // CHECK-DAG: spir_kernel void @{{.*}}MultiReductionKernel{{.*}} #[[MultiReductionAttrs:[0-9]+]]
    cgh.parallel_for<class MultiReductionKernel>(
        sycl::nd_range<1>{1024, 64}, sycl::reduction(sum, sycl::plus<int>()),
        sycl::reduction(sum + 1, sycl::maximum<int>()), MultiReductionKernel{});
    // The properties can also be passed to the kernel invocation function,
    // also alongside reductions.
    // CHECK-DAG: spir_kernel void @{{.*}}ListKernel{{.*}} #[[ListAttrs:[0-9]+]]
    cgh.parallel_for<class ListKernel>(
        sycl::nd_range<1>{1024, 64},
        sycl::khr::properties{kp::work_group_size<64>, kp::sub_group_size<16>},
        ListKernel{});
    // CHECK-DAG: spir_kernel void @{{.*}}ListReductionKernel{{.*}} #[[ListReductionAttrs:[0-9]+]]
    cgh.parallel_for<class ListReductionKernel>(
        sycl::nd_range<1>{1024, 64},
        sycl::khr::properties{kp::sub_group_size<8>},
        sycl::reduction(sum, sycl::plus<int>()), ListReductionKernel{});
  });
}

// CHECK-DAG: attributes #[[NDRangeAttrs]] = { {{.*}}"sycl-sub-group-size"="16"{{.*}}"sycl-work-group-size"="8,4"{{.*}}"sycl-work-group-size-hint"="2,2"
// CHECK-DAG: attributes #[[SingleTaskAttrs]] = { {{.*}}"sycl-single-task"{{.*}}"sycl-work-group-size"="1"
// CHECK-DAG: attributes #[[RangeAttrs]] = { {{.*}}"sycl-work-group-size"="1,2,3"
// CHECK-DAG: attributes #[[RoundedRangeAttrs]] = { {{.*}}"sycl-work-group-size"="1,2,3"
// CHECK-DAG: attributes #[[ReductionAttrs]] = { {{.*}}"sycl-sub-group-size"="32"
// CHECK-DAG: attributes #[[RangeReductionAttrs]] = { {{.*}}"sycl-work-group-size-hint"="8"
// CHECK-DAG: attributes #[[MultiReductionAttrs]] = { {{.*}}"sycl-sub-group-size"="16"
// CHECK-DAG: attributes #[[ListAttrs]] = { {{.*}}"sycl-sub-group-size"="16"{{.*}}"sycl-work-group-size"="64"
// CHECK-DAG: attributes #[[ListReductionAttrs]] = { {{.*}}"sycl-sub-group-size"="8"
