; The OpenCL environment forbids an Initializer on Workgroup variables, so a
; non-null one cannot be dropped.

; RUN: not llvm-spirv %s -o %t.spv 2>&1 | FileCheck %s

; CHECK: InvalidLlvmModule: Invalid LLVM module: Workgroup variable cannot have a non-null initializer
; CHECK-NEXT: @wg = internal addrspace(3) global i32 5, align 4

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024"
target triple = "spir64-unknown-unknown"

@wg = internal addrspace(3) global i32 5, align 4
