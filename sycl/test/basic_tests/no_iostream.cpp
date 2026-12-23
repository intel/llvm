// RUN: %clangxx -fsycl --no-offload-new-driver %s -S -emit-llvm -o- | FileCheck %s --check-prefix=OLD
// RUN: %clangxx -fsycl --offload-new-driver %s -S -emit-llvm -o- | FileCheck %s --check-prefix=NEW
// The old offloading model emits no global ctors. The new one only emits the
// one referencing __sycl_registerlib_<id>.

// clang-format off
// OLD-NOT: {{^@llvm.global_ctors}}
// NEW: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @__sycl_registerlib_ctor, ptr null }]
// clang-format on

// Tests if inclusion <sycl/sycl.hpp> causes execution of global ctors
// and related performance hit.

#include <sycl/sycl.hpp>
