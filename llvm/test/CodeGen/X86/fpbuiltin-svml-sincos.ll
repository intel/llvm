; RUN: llc -mtriple=x86_64-unknown-linux-gnu -mattr=+avx -alt-math-library=svml < %s | FileCheck %s

; The SVML implementations of sincos return the sine in the first and the cosine
; in the second vector register. Check that each register is stored to the
; corresponding destination of llvm.fpbuiltin.sincos.

@sin = external dso_local global i8
@cos = external dso_local global i8

; CHECK-LABEL: sincos_f32:
; CHECK: callq __svml_sincosf1@PLT
; CHECK-DAG: vmovss %xmm0, sin(%rip)
; CHECK-DAG: vmovss %xmm1, cos(%rip)
; CHECK: retq
define void @sincos_f32(float %x) nounwind {
  call void @llvm.fpbuiltin.sincos.f32.p0.p0(float %x, ptr @sin, ptr @cos) #0
  ret void
}

; CHECK-LABEL: sincos_f64:
; CHECK: callq __svml_sincos1@PLT
; CHECK-DAG: vmovsd %xmm0, sin(%rip)
; CHECK-DAG: vmovsd %xmm1, cos(%rip)
; CHECK: retq
define void @sincos_f64(double %x) nounwind {
  call void @llvm.fpbuiltin.sincos.f64.p0.p0(double %x, ptr @sin, ptr @cos) #0
  ret void
}

; CHECK-LABEL: sincos_v4f32:
; CHECK: callq __svml_sincosf4@PLT
; CHECK-DAG: vmovups %xmm0, sin(%rip)
; CHECK-DAG: vmovups %xmm1, cos(%rip)
; CHECK: retq
define void @sincos_v4f32(<4 x float> %x) nounwind {
  call void @llvm.fpbuiltin.sincos.v4f32.p0.p0(<4 x float> %x, ptr @sin, ptr @cos) #0
  ret void
}

; CHECK-LABEL: sincos_v8f32:
; CHECK: callq __svml_sincosf8@PLT
; CHECK-DAG: vmovups %ymm0, sin(%rip)
; CHECK-DAG: vmovups %ymm1, cos(%rip)
; CHECK: retq
define void @sincos_v8f32(<8 x float> %x) nounwind {
  call void @llvm.fpbuiltin.sincos.v8f32.p0.p0(<8 x float> %x, ptr @sin, ptr @cos) #0
  ret void
}

attributes #0 = { "fpbuiltin-max-error"="4.0" }
