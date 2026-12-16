; RUN: opt -passes=globaloffset -S %s | FileCheck %s

target triple = "amdgcn-amd-amdhsa"

; CHECK: @callback_address = global ptr @callback

declare i64 @_Z27__spirv_BuiltInGlobalOffseti(i32)
declare void @take_callback(ptr)

define i64 @read_offset(ptr addrspace(4) %p) {
  %offset = call i64 @_Z27__spirv_BuiltInGlobalOffseti(i32 0)
  ret i64 %offset
}

; CHECK-LABEL: define i64 @read_offset_with_offset(
; CHECK-SAME:    ptr addrspace(4) %{{[^,]+}}, ptr addrspace(5) %{{[^)]+}})

; The direct call uses a different parameter type from the callee.
define i64 @call_with_generic_pointer(ptr %p) {
  %offset = call i64 @read_offset(ptr %p)
  ret i64 %offset
}

; CHECK-LABEL: define i64 @call_with_generic_pointer(ptr %p)
; CHECK-NEXT:    [[ORIG:%.*]] = call i64 @read_offset(ptr %p)
; CHECK-NEXT:    ret i64 [[ORIG]]
; CHECK-LABEL: define i64 @call_with_generic_pointer_with_offset(
; CHECK-SAME:    ptr [[P:%[^,]+]], ptr addrspace(5) [[OFFSET:%[^)]+]])
; CHECK-NEXT:    [[RESULT:%.*]] = call i64 @read_offset_with_offset(ptr [[P]], ptr addrspace(5) [[OFFSET]])
; CHECK-NEXT:    ret i64 [[RESULT]]

define i64 @callback() {
  %offset = call i64 @_Z27__spirv_BuiltInGlobalOffseti(i32 1)
  ret i64 %offset
}

define i64 @call_callback() {
  %offset = call i64 @callback()
  ret i64 %offset
}

; CHECK-LABEL: define i64 @call_callback_with_offset(
; CHECK-SAME:    ptr addrspace(5) [[CALLBACK_OFFSET:%[^)]+]])
; CHECK-NEXT:    [[CALLBACK_RESULT:%.*]] = call i64 @callback_with_offset(ptr addrspace(5) [[CALLBACK_OFFSET]])
; CHECK-NEXT:    ret i64 [[CALLBACK_RESULT]]

; Passing the function as an argument is not a direct call to it.
define void @forward_callback() {
  call void @take_callback(ptr @callback)
  ret void
}

; CHECK-LABEL: define void @forward_callback()
; CHECK-NEXT:    call void @take_callback(ptr @callback)
; CHECK-NEXT:    ret void
; CHECK-NOT: define void @forward_callback_with_offset(

; An address-taken use must not prevent later direct calls from being rewritten.
@callback_address = global ptr @callback

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"sycl-device", i32 1}
