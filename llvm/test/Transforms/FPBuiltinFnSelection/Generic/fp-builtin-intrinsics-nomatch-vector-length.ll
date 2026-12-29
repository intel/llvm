; RUN: split-file %s %t
; RUN: not opt -alt-math-library=test -fpbuiltin-fn-selection -disable-output < %t/fixed.ll 2>&1 | FileCheck %t/fixed.ll
; RUN: not opt -alt-math-library=test -fpbuiltin-fn-selection -disable-output < %t/scalable.ll 2>&1 | FileCheck %t/scalable.ll

; The test library implements sin for <4 x float>. It must not be selected for
; a different fixed length or for a scalable vector with the same minimum length.

;--- fixed.ll
; CHECK: LLVM ERROR: llvm.fpbuiltin.sin.v2f32 was called with required accuracy = 1.00 but no suitable implementation was found.
define <2 x float> @test_fixed(<2 x float> %x) {
  %r = call <2 x float> @llvm.fpbuiltin.sin.v2f32(<2 x float> %x) #0
  ret <2 x float> %r
}

declare <2 x float> @llvm.fpbuiltin.sin.v2f32(<2 x float>)

attributes #0 = { "fpbuiltin-max-error"="1.0" }

;--- scalable.ll
; CHECK: LLVM ERROR: llvm.fpbuiltin.sin.nxv4f32 was called with required accuracy = 1.00 but no suitable implementation was found.
define <vscale x 4 x float> @test_scalable(<vscale x 4 x float> %x) {
  %r = call <vscale x 4 x float> @llvm.fpbuiltin.sin.nxv4f32(<vscale x 4 x float> %x) #0
  ret <vscale x 4 x float> %r
}

declare <vscale x 4 x float> @llvm.fpbuiltin.sin.nxv4f32(<vscale x 4 x float>)

attributes #0 = { "fpbuiltin-max-error"="1.0" }
