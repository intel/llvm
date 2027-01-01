; RUN: opt < %s -passes=asan -asan-instrumentation-with-call-threshold=0 -asan-stack=0 -asan-globals=0 -asan-constructor-kind=none -asan-spir-locals=1 -S | FileCheck %s

; llvm-spirv rejects a Workgroup variable whose initializer is neither null
; nor undef. The redzone added to a static local memory variable must keep the
; new initializer null, undef, or poison as a whole.
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

@WGLocalMem = internal addrspace(3) global [64 x i8] poison, align 4
@undef_local = internal addrspace(3) global [4 x i32] undef, align 4
@zero_local = internal addrspace(3) global [4 x i32] zeroinitializer, align 4

; CHECK: @WGLocalMem = internal addrspace(3) global { [64 x i8], [32 x i8] } poison, align 32
; CHECK: @undef_local = internal addrspace(3) global { [4 x i32], [16 x i8] } undef, align 32
; CHECK: @zero_local = internal addrspace(3) global { [4 x i32], [16 x i8] } zeroinitializer, align 32

define spir_kernel void @kernel_static_local() sanitize_address {
; CHECK-LABEL: define spir_kernel void @kernel_static_local
; CHECK-DAG: call void @__asan_set_shadow_static_local(i64 ptrtoint (ptr addrspace(3) @WGLocalMem to i64), i64 64, i64 96)
; CHECK-DAG: call void @__asan_set_shadow_static_local(i64 ptrtoint (ptr addrspace(3) @undef_local to i64), i64 16, i64 32)
; CHECK-DAG: call void @__asan_set_shadow_static_local(i64 ptrtoint (ptr addrspace(3) @zero_local to i64), i64 16, i64 32)
entry:
  store i8 0, ptr addrspace(3) @WGLocalMem, align 4
  store i32 0, ptr addrspace(3) @undef_local, align 4
  store i32 0, ptr addrspace(3) @zero_local, align 4
  ret void
}
