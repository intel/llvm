; A call to a function declaration normally forces ContractionOff on the
; calling kernel, because the callee body is not visible. Some DPC++ device-library
; functions should be exempt from this rule since they have no FP code inside:
; - __devicelib_assert_fail
; - __devicelib_exit
; Calls to other device functions still force ContractionOff.

; RUN: llvm-as %s -o %t.bc
; RUN: llvm-spirv %t.bc -o %t.spv --spirv-fp-contract=on
; RUN: llvm-spirv %t.spv -to-text -o - | FileCheck %s
; RUN: spirv-val %t.spv

; Execution mode 31 means ContractionOFF
; CHECK-DAG: EntryPoint 6 [[#ASSERT:]] "kernel_assert"
; CHECK-DAG: EntryPoint 6 [[#EXIT:]] "kernel_exit"
; CHECK-DAG: EntryPoint 6 [[#OTHER:]] "kernel_other_decl"
; CHECK-NOT: ExecutionMode [[#ASSERT]] 31
; CHECK-NOT: ExecutionMode [[#EXIT]] 31
; CHECK: ExecutionMode [[#OTHER]] 31
; CHECK-NOT: ExecutionMode [[#ASSERT]] 31
; CHECK-NOT: ExecutionMode [[#EXIT]] 31

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

declare spir_func void @__devicelib_assert_fail(ptr addrspace(4), ptr addrspace(4), i32, ptr addrspace(4), i64, i64, i64, i64, i64, i64)
declare spir_func void @__devicelib_exit()
declare spir_func float @__devicelib_expf(float)

define spir_kernel void @kernel_assert() {
  call spir_func void @__devicelib_assert_fail(ptr addrspace(4) null, ptr addrspace(4) null, i32 0, ptr addrspace(4) null, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0)
  ret void
}

define spir_kernel void @kernel_exit() {
  call spir_func void @__devicelib_exit()
  ret void
}

define spir_kernel void @kernel_other_decl() {
  %e = call spir_func float @__devicelib_expf(float 0.0)
  ret void
}
