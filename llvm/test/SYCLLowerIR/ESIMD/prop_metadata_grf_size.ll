; Check that RegisterAllocMode metadata is dropped from a kernel when the ESIMD
; attribute is propagated to it, while the sycl-grf-size attribute is kept.

; RUN: opt -passes=lower-esimd-kernel-attrs -S < %s | FileCheck %s

target triple = "spir64-unknown-unknown"

; CHECK: define spir_kernel void @esimd_wrapper() #[[ATTR:[0-9]+]] !sycl_explicit_simd ![[#]] {
define spir_kernel void @esimd_wrapper() #0 !RegisterAllocMode !0 {
  call spir_func void @esimd_func()
  ret void
}

; CHECK: define spir_kernel void @sycl_kernel() #[[ATTR]] !RegisterAllocMode
define spir_kernel void @sycl_kernel() #0 !RegisterAllocMode !0 {
  ret void
}

define spir_func void @esimd_func() !sycl_explicit_simd !1 {
  ret void
}

; CHECK: attributes #[[ATTR]] = { "sycl-grf-size"="256" }
attributes #0 = { "sycl-grf-size"="256" }

!0 = !{i32 2}
!1 = !{}
