; RUN: opt -alt-math-library=svml -fpbuiltin-fn-selection -S < %s | FileCheck %s
; RUN: opt -alt-math-library=svml -passes=fpbuiltin-fn-selection -S < %s | FileCheck %s

; The scalar implementation is selected for <1 x T>. It must be declared and
; called with scalar types, also if the module uses it for a scalar call.

; CHECK-LABEL: @test_sin_v1f32
; CHECK-NEXT: [[ARG:%.*]] = extractelement <1 x float> %x, i64 0
; CHECK-NEXT: [[CALL:%.*]] = call nnan float @__svml_sinf1_ep(float [[ARG]])
; CHECK-NEXT: [[RES:%.*]] = insertelement <1 x float> poison, float [[CALL]], i64 0
; CHECK-NEXT: ret <1 x float> [[RES]]
define <1 x float> @test_sin_v1f32(<1 x float> %x) {
  %r = call nnan <1 x float> @llvm.fpbuiltin.sin.v1f32(<1 x float> %x) #0
  ret <1 x float> %r
}

; CHECK-LABEL: @test_sin_f32
; CHECK-NEXT: [[CALL:%.*]] = call float @__svml_sinf1_ep(float %x)
; CHECK-NEXT: ret float [[CALL]]
define float @test_sin_f32(float %x) {
  %r = call float @llvm.fpbuiltin.sin.f32(float %x) #0
  ret float %r
}

; CHECK-LABEL: @test_pow_f64
; CHECK-NEXT: [[CALL:%.*]] = call double @__svml_pow1_ep(double %x, double %y)
; CHECK-NEXT: ret double [[CALL]]
define double @test_pow_f64(double %x, double %y) {
  %r = call double @llvm.fpbuiltin.pow.f64(double %x, double %y) #1
  ret double %r
}

; CHECK-LABEL: @test_pow_v1f64
; CHECK-NEXT: [[ARG0:%.*]] = extractelement <1 x double> %x, i64 0
; CHECK-NEXT: [[ARG1:%.*]] = extractelement <1 x double> %y, i64 0
; CHECK-NEXT: [[CALL:%.*]] = call double @__svml_pow1_ep(double [[ARG0]], double [[ARG1]])
; CHECK-NEXT: [[RES:%.*]] = insertelement <1 x double> poison, double [[CALL]], i64 0
; CHECK-NEXT: ret <1 x double> [[RES]]
define <1 x double> @test_pow_v1f64(<1 x double> %x, <1 x double> %y) {
  %r = call <1 x double> @llvm.fpbuiltin.pow.v1f64(<1 x double> %x, <1 x double> %y) #1
  ret <1 x double> %r
}

; CHECK-LABEL: @test_ldexp_v1f32
; CHECK-NEXT: [[ARG0:%.*]] = extractelement <1 x float> %x, i64 0
; CHECK-NEXT: [[ARG1:%.*]] = extractelement <1 x i32> %e, i64 0
; CHECK-NEXT: [[CALL:%.*]] = call float @__svml_ldexpf1(float [[ARG0]], i32 [[ARG1]])
; CHECK-NEXT: [[RES:%.*]] = insertelement <1 x float> poison, float [[CALL]], i64 0
; CHECK-NEXT: ret <1 x float> [[RES]]
define <1 x float> @test_ldexp_v1f32(<1 x float> %x, <1 x i32> %e) {
  %r = call <1 x float> @llvm.fpbuiltin.ldexp.v1f32(<1 x float> %x, <1 x i32> %e) #0
  ret <1 x float> %r
}

; CHECK-DAG: declare float @__svml_sinf1_ep(float)
; CHECK-DAG: declare double @__svml_pow1_ep(double, double)
; CHECK-DAG: declare float @__svml_ldexpf1(float, i32)

declare <1 x float> @llvm.fpbuiltin.sin.v1f32(<1 x float>)
declare float @llvm.fpbuiltin.sin.f32(float)
declare double @llvm.fpbuiltin.pow.f64(double, double)
declare <1 x double> @llvm.fpbuiltin.pow.v1f64(<1 x double>, <1 x double>)
declare <1 x float> @llvm.fpbuiltin.ldexp.v1f32(<1 x float>, <1 x i32>)

attributes #0 = { "fpbuiltin-max-error"="4096.0" }
attributes #1 = { "fpbuiltin-max-error"="67108864.0" }
