; OpenCL mul_hi only covers 8, 16, 32 and 64-bit integers and vectors of 2,
; 3, 4, 8 or 16 elements, so other types use the high half of
; OpUMulExtended / OpSMulExtended.

; RUN: llvm-spirv %s --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers,+SPV_EXT_long_vector -o %t.spv
; RUN: llvm-spirv %t.spv -to-text -o - | FileCheck %s
; RUN: spirv-val %t.spv

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024"
target triple = "spir64-unknown-unknown"

; CHECK-DAG: TypeInt [[i24:[0-9]+]] 24 0
; CHECK-DAG: TypeStruct [[i24x2:[0-9]+]] [[i24]] [[i24]]
; CHECK-DAG: TypeInt [[i32:[0-9]+]] 32 0
; CHECK-DAG: TypeVector [[v5i32:[0-9]+]] [[i32]] 5
; CHECK-DAG: TypeStruct [[v5i32x2:[0-9]+]] [[v5i32]] [[v5i32]]

; CHECK: Function [[i24]] {{[0-9]+}}
; CHECK-NEXT: FunctionParameter [[i24]] [[a:[0-9]+]]
; CHECK-NEXT: FunctionParameter [[i24]] [[b:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: Label
; CHECK-NEXT: UMulExtended [[i24x2]] [[mul:[0-9]+]] [[a]] [[b]]
; CHECK-NEXT: CompositeExtract [[i24]] [[hi:[0-9]+]] [[mul]] 1
; CHECK-NEXT: ReturnValue [[hi]]

define spir_func i24 @test_umulh_i24(i24 %a, i24 %b) {
  %r = call i24 @llvm.umulh.i24(i24 %a, i24 %b)
  ret i24 %r
}

; CHECK: Function [[i24]] {{[0-9]+}}
; CHECK-NEXT: FunctionParameter [[i24]] [[a:[0-9]+]]
; CHECK-NEXT: FunctionParameter [[i24]] [[b:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: Label
; CHECK-NEXT: SMulExtended [[i24x2]] [[mul:[0-9]+]] [[a]] [[b]]
; CHECK-NEXT: CompositeExtract [[i24]] [[hi:[0-9]+]] [[mul]] 1
; CHECK-NEXT: ReturnValue [[hi]]

define spir_func i24 @test_smulh_i24(i24 %a, i24 %b) {
  %r = call i24 @llvm.smulh.i24(i24 %a, i24 %b)
  ret i24 %r
}

; CHECK: Function [[v5i32]] {{[0-9]+}}
; CHECK-NEXT: FunctionParameter [[v5i32]] [[a:[0-9]+]]
; CHECK-NEXT: FunctionParameter [[v5i32]] [[b:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: Label
; CHECK-NEXT: UMulExtended [[v5i32x2]] [[mul:[0-9]+]] [[a]] [[b]]
; CHECK-NEXT: CompositeExtract [[v5i32]] [[hi:[0-9]+]] [[mul]] 1
; CHECK-NEXT: ReturnValue [[hi]]

define spir_func <5 x i32> @test_umulh_v5i32(<5 x i32> %a, <5 x i32> %b) {
  %r = call <5 x i32> @llvm.umulh.v5i32(<5 x i32> %a, <5 x i32> %b)
  ret <5 x i32> %r
}

; Both halves come from the same OpSMulExtended.

; CHECK: Function [[i24]] {{[0-9]+}}
; CHECK-NEXT: FunctionParameter [[i24]] [[a:[0-9]+]]
; CHECK-NEXT: FunctionParameter [[i24]] [[b:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: Label
; CHECK-NEXT: SMulExtended [[i24x2]] [[mul:[0-9]+]] [[a]] [[b]]
; CHECK-NEXT: CompositeExtract [[i24]] [[hi:[0-9]+]] [[mul]] 1
; CHECK-NEXT: CompositeExtract [[i24]] [[lo:[0-9]+]] [[mul]] 0
; CHECK-NEXT: ShiftRightLogical [[i24]] [[lobits:[0-9]+]] [[lo]]
; CHECK-NEXT: ShiftLeftLogical [[i24]] [[hibits:[0-9]+]] [[hi]]
; CHECK-NEXT: BitwiseOr [[i24]] [[res:[0-9]+]] [[hibits]] [[lobits]]
; CHECK-NEXT: ReturnValue [[res]]

define spir_func i24 @test_smul_fix_i24(i24 %a, i24 %b) {
  %r = call i24 @llvm.smul.fix.i24(i24 %a, i24 %b, i32 8)
  ret i24 %r
}

; CHECK: Function {{[0-9]+}} {{[0-9]+}}
; CHECK-NEXT: FunctionParameter [[i24]] [[a:[0-9]+]]
; CHECK-NEXT: FunctionParameter [[i24]] [[b:[0-9]+]]
; CHECK-EMPTY:
; CHECK-NEXT: Label
; CHECK-NEXT: SMulExtended [[i24x2]] [[mul:[0-9]+]] [[a]] [[b]]
; CHECK-NEXT: CompositeExtract [[i24]] [[hi:[0-9]+]] [[mul]] 1
; CHECK-NEXT: CompositeExtract [[i24]] [[lo:[0-9]+]] [[mul]] 0
; CHECK-NEXT: ShiftRightArithmetic [[i24]] [[sign:[0-9]+]] [[lo]]
; CHECK-NEXT: INotEqual {{[0-9]+}} {{[0-9]+}} [[hi]] [[sign]]

define spir_func {i24, i1} @test_smul_with_overflow_i24(i24 %a, i24 %b) {
  %r = call {i24, i1} @llvm.smul.with.overflow.i24(i24 %a, i24 %b)
  ret {i24, i1} %r
}
