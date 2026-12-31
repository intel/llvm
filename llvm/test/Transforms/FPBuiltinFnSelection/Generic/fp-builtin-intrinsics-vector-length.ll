; RUN: opt -alt-math-library=svml -fpbuiltin-fn-selection -S < %s | FileCheck %s

; An alternate math library function is selected only if it implements the
; requested vector length. SVML has four-lane but no two-lane float functions.

; CHECK-LABEL: @test_sqrt_v2f32
; CHECK: call <2 x float> @llvm.sqrt.v2f32(<2 x float> %x)
define <2 x float> @test_sqrt_v2f32(<2 x float> %x) {
  %r = call <2 x float> @llvm.fpbuiltin.sqrt.v2f32(<2 x float> %x) #0
  ret <2 x float> %r
}

; CHECK-LABEL: @test_sqrt_v4f32
; CHECK: call <4 x float> @__svml_sqrtf4_ep(<4 x float> %x)
define <4 x float> @test_sqrt_v4f32(<4 x float> %x) {
  %r = call <4 x float> @llvm.fpbuiltin.sqrt.v4f32(<4 x float> %x) #0
  ret <4 x float> %r
}

declare <2 x float> @llvm.fpbuiltin.sqrt.v2f32(<2 x float>)
declare <4 x float> @llvm.fpbuiltin.sqrt.v4f32(<4 x float>)

attributes #0 = { "fpbuiltin-max-error"="4096.0" }
