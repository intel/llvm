// RUN: %clangxx -O2 -fsycl -fsycl-device-only -S -emit-llvm %s -o %t.ll
// RUN: FileCheck %s -input-file=%t.ll --check-prefix=CHECK-FE --implicit-check-not=RegisterAllocMode
// RUN: sycl-post-link -split=auto -split-esimd -lower-esimd -properties -symbols -S %t.ll -o %t.table
// RUN: FileCheck %s -input-file=%t_0.esimd.ll --check-prefix=CHECK-ESIMD --implicit-check-not=RegisterAllocMode
// RUN: FileCheck %s -input-file=%t_0.esimd.prop --check-prefix=CHECK-PROP

// A non-ESIMD functor wrapping ESIMD code gets both "sycl-grf-size" and
// !RegisterAllocMode from the FE; sycl-post-link must drop the metadata when
// promoting it to ESIMD.

#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace esimd = sycl::ext::intel::esimd;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int VL = 16;

struct EsimdBody {
  float *A;
  [[intel::sycl_explicit_simd]] void operator()(sycl::nd_item<1> it) const {
    const int off = it.get_global_id(0) * VL;
    esimd::simd<float, VL> va(A + off);
    (va * 2.0f).copy_to(A + off);
  }
};

// Non-ESIMD operator() calling ESIMD code.
struct WrapperKernel {
  EsimdBody body;
  void operator()(sycl::nd_item<1> it) const { body(it); }
  auto get(syclex::properties_tag) const {
    return syclex::properties{intelex::grf_size<256>};
  }
};

// Natively ESIMD kernel, for comparison.
struct NativeEsimdKernel {
  EsimdBody body;
  [[intel::sycl_explicit_simd]] void operator()(sycl::nd_item<1> it) const {
    body(it);
  }
  auto get(syclex::properties_tag) const {
    return syclex::properties{intelex::grf_size<256>};
  }
};

void foo(sycl::queue &q, float *A) {
  sycl::nd_range<1> R{sycl::range<1>{256}, sycl::range<1>{16}};
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for(R, WrapperKernel{EsimdBody{A}});
  });
  q.submit([&](sycl::handler &cgh) {
    cgh.parallel_for(R, NativeEsimdKernel{EsimdBody{A}});
  });
}

// Front end output: the wrapper kernel gets both the attribute and the
// metadata, the native ESIMD kernel only the attribute.
// CHECK-FE: define {{.*}}spir_kernel void @{{.*}}WrapperKernel({{.*}}) {{.*}}#[[ATTRS:[0-9]+]] {{.*}}!RegisterAllocMode ![[LARGE_GRF:[0-9]+]]
// CHECK-FE: define {{.*}}spir_kernel void @{{.*}}NativeEsimdKernel({{.*}}) {{.*}}#[[ATTRS]]
// CHECK-FE: attributes #[[ATTRS]] = { {{.*}}"sycl-grf-size"="256"
// CHECK-FE: ![[LARGE_GRF]] = !{i32 2}

// sycl-post-link output: the wrapper kernel is ESIMD and only keeps the
// attribute. Stop matching at the attribute group so the kernel's metadata
// stays visible to --implicit-check-not.
// CHECK-ESIMD: define {{.*}}spir_kernel void @{{.*}}WrapperKernel({{.*}}) {{.*}}#[[ATTRS:[0-9]+]]
// CHECK-ESIMD: attributes #[[ATTRS]] = { {{.*}}"sycl-grf-size"="256"

// CHECK-PROP: isEsimdImage=1|1
// CHECK-PROP: sycl-grf-size=1|256
