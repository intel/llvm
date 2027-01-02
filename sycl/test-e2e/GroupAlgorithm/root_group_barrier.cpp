// Fails with opencl non-cpu, enable when fixed.
// XFAIL: (opencl && !cpu)
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/14641

// RUN: %{build} -o %t.out %if target-nvidia %{ -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_75 %}
// RUN: %{run} %t.out

// UNSUPPORTED: target-native_cpu
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/20142

// Checks that a root group barrier waits for all work-items of all work-groups,
// and that many barriers in a row neither hang nor release a work-group early.

#include <cassert>

#include <sycl/atomic_ref.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/kernel_queue_info.hpp>
#include <sycl/ext/oneapi/experimental/root_group.hpp>
#include <sycl/group_barrier.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/usm.hpp>

namespace syclex = sycl::ext::oneapi::experimental;

using AtomicRef = sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                   sycl::memory_scope::device>;

// Each work-item writes its element and reads the one of the next work-group
// after the barrier. One work-item, which is not the first of its work-group,
// writes late.
struct LateWorkItemKernel {
  int *Data;
  int *Errors;
  int *Delay;
  void operator()(sycl::nd_item<1> It) const {
    const size_t Id = It.get_global_id(0);
    const size_t Next = (Id + It.get_local_range(0)) % It.get_global_range(0);
    const auto Root = It.ext_oneapi_get_root_group();
    for (int I = 1; I <= 10; I++) {
      if (Id == It.get_local_range(0) - 1)
        for (int J = 0; J < 2000; J++)
          AtomicRef(*Delay)++;
      AtomicRef(Data[Id]).store(I);
      sycl::group_barrier(Root);
      if (AtomicRef(Data[Next]).load() != I)
        AtomicRef(*Errors)++;
      sycl::group_barrier(Root);
    }
  }
  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::use_root_sync};
  }
};

// The number of barriers is odd, so that a barrier that alternates between two
// states does not end in the state in which it started.
struct RepeatedBarrierKernel {
  int *Data;
  int *Errors;
  void operator()(sycl::nd_item<1> It) const {
    const size_t Group = It.get_group(0);
    const auto Root = It.ext_oneapi_get_root_group();
    for (int I = 1; I <= 33; I++) {
      if (It.get_local_id(0) == 0)
        AtomicRef(Data[Group]).store(I);
      sycl::group_barrier(Root);
      if (AtomicRef(Data[(Group + I) % It.get_group_range(0)]).load() != I)
        AtomicRef(*Errors)++;
      sycl::group_barrier(Root);
      sycl::group_barrier(Root);
    }
  }
  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::use_root_sync};
  }
};

template <typename KernelT> size_t getMaxWGs(sycl::queue &Q, size_t WGSize) {
  const auto Bundle =
      sycl::get_kernel_bundle<sycl::bundle_state::executable>(Q.get_context());
  return Bundle.template get_kernel<KernelT>()
      .template ext_oneapi_get_info<
          syclex::info::kernel_queue_specific::max_num_work_groups>(
          Q, sycl::range<1>(WGSize), 0);
}

int main() {
  sycl::queue Q;
  int *Errors = sycl::malloc_device<int>(1, Q);
  int *Delay = sycl::malloc_device<int>(1, Q);
  Q.fill(Errors, 0, 1).wait();
  Q.fill(Delay, 0, 1).wait();
  const auto GetErrors = [&] {
    int Result = 0;
    Q.copy(Errors, &Result, 1).wait();
    return Result;
  };

  {
    // Several sub-groups, so that the late work-item does not hold up the first
    // work-item of its work-group.
    const size_t WGSize = 256;
    const size_t NumWGs = getMaxWGs<LateWorkItemKernel>(Q, WGSize);
    int *Data = sycl::malloc_device<int>(NumWGs * WGSize, Q);
    Q.fill(Data, 0, NumWGs * WGSize).wait();
    Q.parallel_for(sycl::nd_range<1>(NumWGs * WGSize, WGSize),
                   LateWorkItemKernel{Data, Errors, Delay})
        .wait();
    assert(GetErrors() == 0 && "The barrier did not wait for all work-items");
    sycl::free(Data, Q);
  }

  for (size_t WGSize : {1, 8}) {
    const size_t MaxWGs = getMaxWGs<RepeatedBarrierKernel>(Q, WGSize);
    int *Data = sycl::malloc_device<int>(MaxWGs, Q);
    Q.fill(Data, 0, MaxWGs).wait();
    // Change the number of work-groups between launches.
    for (size_t I = 0; I < 5; I++) {
      const size_t NumWGs = MaxWGs > I ? MaxWGs - I : 1;
      Q.parallel_for(sycl::nd_range<1>(NumWGs * WGSize, WGSize),
                     RepeatedBarrierKernel{Data, Errors})
          .wait();
    }
    assert(GetErrors() == 0 && "A work-group left a barrier too early");
    sycl::free(Data, Q);
  }

  sycl::free(Delay, Q);
  sycl::free(Errors, Q);
  return 0;
}
