// RUN: %{build} -O3 -DSYCL_DISABLE_IMAGE_ASPECT_WARNING=1 -o %t.out
// RUN: %{run} %t.out
#include "../perf_harness.hpp"

#include <sycl/detail/core.hpp>

int main() {
  sycl::device d;

#define ASPECT(A)                                                              \
  perf::measure(                                                               \
      "aspect::" #A, [&] { (void)d.has(sycl::aspect::A); },                    \
      perf::Opts().unit(perf::Unit::ns));

#define __SYCL_ASPECT(A, ID) ASPECT(A)
#define __SYCL_ASPECT_DEPRECATED(ASPECT, ID, MSG) __SYCL_ASPECT(ASPECT, ID)
#include <sycl/info/aspects.def>
#include <sycl/info/aspects_deprecated.def>
#undef __SYCL_ASPECT_DEPRECATED
#undef __SYCL_ASPECT
}
