; Verify that sycl-post-link reports the functions and global variables which a
; device image uses but does not define, together with the entry points which
; use them. -undefined-symbols=error reports them as errors. Intrinsics,
; builtins, SPIR-V built-in variables and virtual functions are not reported.

; RUN: not sycl-post-link -split=auto -undefined-symbols=error -S < %s \
; RUN:   -o %t.auto.table 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR
; -symbols is only there because -split=none is not an action.
; RUN: not sycl-post-link -split=none -symbols -undefined-symbols=error -S < %s \
; RUN:   -o %t.none.table 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR

; Only the first device image with undefined symbols is reported.
; RUN: not sycl-post-link -split=kernel -undefined-symbols=error -S < %s \
; RUN:   -o %t.kernel.table 2>&1 | FileCheck %s --check-prefix=CHECK-KERNEL

; The warnings report the same symbols.
; RUN: sycl-post-link -split=auto -S < %s -o %t.warn.table 2>&1 \
; RUN:   | FileCheck %s --check-prefix=CHECK-WARN

; With dynamic linking of device images, undefined symbols are allowed.
; RUN: sycl-post-link -split=auto -undefined-symbols=error \
; RUN:   -allow-device-image-dependencies -S < %s -o %t.dependencies.table 2>&1 \
; RUN:   | FileCheck %s --allow-empty --check-prefix=CHECK-NONE

; CHECK-ERROR-NOT: warning:
; CHECK-ERROR: error: {{.*}}Undefined function undefined_user_func used by kernel1
; CHECK-ERROR-NEXT: Undefined global variable undefined_user_global used by kernel2{{$}}
; CHECK-ERROR-NOT: Undefined

; CHECK-KERNEL: error: {{.*}}Undefined global variable undefined_user_global used by kernel2{{$}}
; CHECK-KERNEL-NOT: Undefined

; CHECK-WARN: warning: Undefined function undefined_user_func used by kernel1.
; CHECK-WARN-NEXT: warning: Undefined global variable undefined_user_global used by kernel2.
; CHECK-WARN-NOT: Undefined

; CHECK-NONE-NOT: Undefined

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024"
target triple = "spir64-unknown-linux"

declare spir_func void @undefined_user_func()
declare spir_func i64 @_Z28__spirv_GlobalInvocationId_xv()
declare void @llvm.assume(i1)
; Virtual functions are defined in other device images.
declare spir_func void @virtual_func() #1

@undefined_user_global = external addrspace(1) global i32
@__spirv_BuiltInGlobalInvocationId = external addrspace(1) constant <3 x i64>
@vtable = linkonce_odr dso_local unnamed_addr addrspace(1) constant { [3 x ptr addrspace(4)] } { [3 x ptr addrspace(4)] [ptr addrspace(4) null, ptr addrspace(4) null, ptr addrspace(4) addrspacecast (ptr @virtual_func to ptr addrspace(4))] }, align 8

define internal spir_func void @helper() {
  call spir_func void @undefined_user_func()
  ret void
}

define weak_odr dso_local spir_kernel void @kernel1() #0 {
  call spir_func void @helper()
  %id = call spir_func i64 @_Z28__spirv_GlobalInvocationId_xv()
  call void @llvm.assume(i1 true)
  ret void
}

define weak_odr dso_local spir_kernel void @kernel2(ptr addrspace(1) %out) #0 {
  %val = load i32, ptr addrspace(1) @undefined_user_global
  %gid = load <3 x i64>, ptr addrspace(1) @__spirv_BuiltInGlobalInvocationId
  store ptr addrspace(1) getelementptr inbounds (i8, ptr addrspace(1) @vtable, i64 16), ptr addrspace(1) %out, align 8
  ret void
}

attributes #0 = { "sycl-module-id"="a.cpp" }
attributes #1 = { "indirectly-callable"="set-foo" "sycl-module-id"="a.cpp" }
