; RUN: opt -alt-math-library=svml -fpbuiltin-fn-selection -S < %s | FileCheck %s
; RUN: opt -alt-math-library=svml -passes=fpbuiltin-fn-selection -S < %s | FileCheck %s

; The SVML implementations of sincos return the sine and the cosine, but
; llvm.fpbuiltin.sincos writes them through its pointer arguments. Check that
; each result is stored through the corresponding pointer. The intrinsic does
; not guarantee an alignment for the pointers.

; CHECK-LABEL: @test_sincos_f32
; CHECK-NEXT: [[CALL:%.*]] = call { float, float } @__svml_sincosf1(float %x)
; CHECK-NEXT: [[SIN:%.*]] = extractvalue { float, float } [[CALL]], 0
; CHECK-NEXT: [[COS:%.*]] = extractvalue { float, float } [[CALL]], 1
; CHECK-NEXT: store float [[SIN]], ptr %sin, align 1{{$}}
; CHECK-NEXT: store float [[COS]], ptr addrspace(4) %cos, align 1{{$}}
; CHECK-NEXT: ret void
define void @test_sincos_f32(float %x, ptr %sin, ptr addrspace(4) %cos) {
  call void @llvm.fpbuiltin.sincos.f32.p0.p4(float %x, ptr %sin, ptr addrspace(4) %cos) #0
  ret void
}

; CHECK-LABEL: @test_sincos_v4f32
; CHECK-NEXT: [[CALL:%.*]] = call { <4 x float>, <4 x float> } @__svml_sincosf4(<4 x float> %x)
; CHECK-NEXT: [[SIN:%.*]] = extractvalue { <4 x float>, <4 x float> } [[CALL]], 0
; CHECK-NEXT: [[COS:%.*]] = extractvalue { <4 x float>, <4 x float> } [[CALL]], 1
; CHECK-NEXT: store <4 x float> [[SIN]], ptr addrspace(4) %sin, align 1{{$}}
; CHECK-NEXT: store <4 x float> [[COS]], ptr %cos, align 1{{$}}
; CHECK-NEXT: ret void
define void @test_sincos_v4f32(<4 x float> %x, ptr addrspace(4) %sin, ptr %cos) {
  call void @llvm.fpbuiltin.sincos.v4f32.p4.p0(<4 x float> %x, ptr addrspace(4) %sin, ptr %cos) #0
  ret void
}

; The scalar implementation is selected for <1 x T>. Its declaration is shared
; with scalar calls and does not depend on the types of the pointers.
; CHECK-LABEL: @test_sincos_v1f32
; CHECK-NEXT: [[ARG:%.*]] = extractelement <1 x float> %x, i64 0
; CHECK-NEXT: [[CALL:%.*]] = call { float, float } @__svml_sincosf1(float [[ARG]])
; CHECK-NEXT: [[SIN:%.*]] = extractvalue { float, float } [[CALL]], 0
; CHECK-NEXT: [[COS:%.*]] = extractvalue { float, float } [[CALL]], 1
; CHECK-NEXT: store float [[SIN]], ptr addrspace(4) %sin, align 1{{$}}
; CHECK-NEXT: store float [[COS]], ptr %cos, align 1{{$}}
; CHECK-NEXT: ret void
define void @test_sincos_v1f32(<1 x float> %x, ptr addrspace(4) %sin, ptr %cos) {
  call void @llvm.fpbuiltin.sincos.v1f32.p4.p0(<1 x float> %x, ptr addrspace(4) %sin, ptr %cos) #0
  ret void
}

; Operand bundles are preserved on the library call.
; CHECK-LABEL: @test_sincos_operand_bundle
; CHECK-NEXT: [[CALL:%.*]] = call { double, double } @__svml_sincos1(double %x) [ "test"(i32 1) ]
; CHECK-NEXT: [[SIN:%.*]] = extractvalue { double, double } [[CALL]], 0
; CHECK-NEXT: [[COS:%.*]] = extractvalue { double, double } [[CALL]], 1
; CHECK-NEXT: store double [[SIN]], ptr %sin, align 1{{$}}
; CHECK-NEXT: store double [[COS]], ptr %cos, align 1{{$}}
; CHECK-NEXT: ret void
define void @test_sincos_operand_bundle(double %x, ptr %sin, ptr %cos) {
  call void @llvm.fpbuiltin.sincos.f64.p0.p0(double %x, ptr %sin, ptr %cos) #0 [ "test"(i32 1) ]
  ret void
}

; CHECK-DAG: declare { float, float } @__svml_sincosf1(float)
; CHECK-DAG: declare { <4 x float>, <4 x float> } @__svml_sincosf4(<4 x float>)
; CHECK-DAG: declare { double, double } @__svml_sincos1(double)

declare void @llvm.fpbuiltin.sincos.f32.p0.p4(float, ptr, ptr addrspace(4))
declare void @llvm.fpbuiltin.sincos.v4f32.p4.p0(<4 x float>, ptr addrspace(4), ptr)
declare void @llvm.fpbuiltin.sincos.v1f32.p4.p0(<1 x float>, ptr addrspace(4), ptr)
declare void @llvm.fpbuiltin.sincos.f64.p0.p0(double, ptr, ptr)

attributes #0 = { "fpbuiltin-max-error"="4.0" }
