; This checks that sycl-post-link can accept multiple -o options, 
; with some of the -o options being composed of a (target, filename) pair,
; and that the output tables from inputs with target info have the modules
; that are not compatible with that target filtered out.

; RUN: split-file %s %t.dir
; RUN: sycl-post-link -properties %t.dir/original.ll -symbols -split=auto \
; RUN: -o %t.table \
; RUN: -o intel_gpu_pvc,%t-pvc.table \
; RUN: -o intel_gpu_tgllp,%t-tgllp.table \
; RUN: -o intel_gpu_cfl,%t-cfl.table \
; RUN: -o intel_gpu_lnl_m,%t-lnl.table \
; RUN: -o intel_gpu_bmg_g21,%t-bmg.table \
; RUN: -o unrecognized_target,%t-unrecognized.table

; RUN: FileCheck %s -input-file=%t_0.sym -check-prefix=CHECK-DOUBLE
; RUN: FileCheck %s -input-file=%t_1.sym -check-prefix=CHECK-SG8
; RUN: FileCheck %s -input-file=%t_2.sym -check-prefix=CHECK-SG64
; RUN: FileCheck %s -input-file=%t_3.sym -check-prefix=CHECK-SG32
; RUN: FileCheck %s -input-file=%t_4.sym -check-prefix=CHECK-FLOAT
; RUN: FileCheck %s -input-file=%t_5.sym -check-prefix=CHECK-SG16

; RUN: FileCheck %s -input-file=%t.table -check-prefix=CHECK-ALL
; RUN: FileCheck %s -input-file=%t-unrecognized.table -check-prefix=CHECK-ALL
; RUN: FileCheck %s -input-file=%t-pvc.table -check-prefix=CHECK-PVC
; RUN: FileCheck %s -input-file=%t-tgllp.table -check-prefix=CHECK-TGLLP
; RUN: FileCheck %s -input-file=%t-cfl.table -check-prefix=CHECK-CFL
; RUN: FileCheck %s -input-file=%t-lnl.table -check-prefix=CHECK-LNL
; RUN: FileCheck %s -input-file=%t-bmg.table -check-prefix=CHECK-BMG

; CHECK-DOUBLE: double_kernel
; CHECK-FLOAT: float_kernel
; CHECK-SG8: reqd_sub_group_size_kernel_8
; CHECK-SG16: reqd_sub_group_size_kernel_16
; CHECK-SG32: reqd_sub_group_size_kernel_32
; CHECK-SG64: reqd_sub_group_size_kernel_64

; An output without a target will have no filtering performed on the output table.
; Additionally, an unrecognized target will perform the same.
; CHECK-ALL:      _0.sym
; CHECK-ALL-NEXT: _1.sym
; CHECK-ALL-NEXT: _2.sym
; CHECK-ALL-NEXT: _3.sym
; CHECK-ALL-NEXT: _4.sym
; CHECK-ALL-NEXT: _5.sym
; CHECK-ALL-EMPTY:

; PVC does not support sg8 (=1) or sg64 (=2), so those modules
; are replaced by placeholders
; CHECK-PVC:      _0.bc|{{.*}}_0.intel_gpu_pvc.prop|{{.*}}_0.sym
; CHECK-PVC-NEXT: _1.intel_gpu_pvc.placeholder.bc|{{.*}}_1.intel_gpu_pvc.prop|{{.*}}_1.sym
; CHECK-PVC-NEXT: _2.intel_gpu_pvc.placeholder.bc|{{.*}}_2.intel_gpu_pvc.prop|{{.*}}_2.sym
; CHECK-PVC-NEXT: _3.bc|{{.*}}_3.intel_gpu_pvc.prop|{{.*}}_3.sym
; CHECK-PVC-NEXT: _4.bc|{{.*}}_4.intel_gpu_pvc.prop|{{.*}}_4.sym
; CHECK-PVC-NEXT: _5.bc|{{.*}}_5.intel_gpu_pvc.prop|{{.*}}_5.sym
; CHECK-PVC-EMPTY:

; RUN: FileCheck %s -input-file=%t_0.intel_gpu_pvc.prop -check-prefix=CHECK-PVC-PROP
; RUN: FileCheck %s -input-file=%t_3.intel_gpu_pvc.prop -check-prefix=CHECK-PVC-PROP
; RUN: FileCheck %s -input-file=%t_4.intel_gpu_pvc.prop -check-prefix=CHECK-PVC-PROP
; RUN: FileCheck %s -input-file=%t_5.intel_gpu_pvc.prop -check-prefix=CHECK-PVC-PROP
; CHECK-PVC-PROP: compile_target=2|oBAAAAAAAAQauRXZs91ZwV3XwZ3Y

; RUN: FileCheck %s -input-file=%t_1.intel_gpu_pvc.prop -check-prefix=CHECK-PLACEHOLDER-PROP
; RUN: FileCheck %s -input-file=%t_0.intel_gpu_pvc.prop -check-prefix=CHECK-NO-PLACEHOLDER-PROP
; CHECK-PLACEHOLDER-PROP: unsupported_by_compile_target=1|1
; CHECK-NO-PLACEHOLDER-PROP-NOT: unsupported_by_compile_target

; TGLLP does not support fp64 (=0) or sg64 (=2), so those modules
; are replaced by placeholders
; CHECK-TGLLP:      _0.intel_gpu_tgllp.placeholder.bc|{{.*}}_0.intel_gpu_tgllp.prop|{{.*}}_0.sym
; CHECK-TGLLP-NEXT: _1.bc|{{.*}}_1.intel_gpu_tgllp.prop|{{.*}}_1.sym
; CHECK-TGLLP-NEXT: _2.intel_gpu_tgllp.placeholder.bc|{{.*}}_2.intel_gpu_tgllp.prop|{{.*}}_2.sym
; CHECK-TGLLP-NEXT: _3.bc|{{.*}}_3.intel_gpu_tgllp.prop|{{.*}}_3.sym
; CHECK-TGLLP-NEXT: _4.bc|{{.*}}_4.intel_gpu_tgllp.prop|{{.*}}_4.sym
; CHECK-TGLLP-NEXT: _5.bc|{{.*}}_5.intel_gpu_tgllp.prop|{{.*}}_5.sym
; CHECK-TGLLP-EMPTY:

; RUN: FileCheck %s -input-file=%t_1.intel_gpu_tgllp.prop -check-prefix=CHECK-TGLLP-PROP
; RUN: FileCheck %s -input-file=%t_3.intel_gpu_tgllp.prop -check-prefix=CHECK-TGLLP-PROP
; RUN: FileCheck %s -input-file=%t_4.intel_gpu_tgllp.prop -check-prefix=CHECK-TGLLP-PROP
; RUN: FileCheck %s -input-file=%t_5.intel_gpu_tgllp.prop -check-prefix=CHECK-TGLLP-PROP
; CHECK-TGLLP-PROP: compile_target=2|4BAAAAAAAAQauRXZs91ZwV3X0dGbsBH

; CFL does not support sg64 (=2), so those modules
; are replaced by placeholders
; CHECK-CFL:      _0.bc|{{.*}}_0.intel_gpu_cfl.prop|{{.*}}_0.sym
; CHECK-CFL-NEXT: _1.bc|{{.*}}_1.intel_gpu_cfl.prop|{{.*}}_1.sym
; CHECK-CFL-NEXT: _2.intel_gpu_cfl.placeholder.bc|{{.*}}_2.intel_gpu_cfl.prop|{{.*}}_2.sym
; CHECK-CFL-NEXT: _3.bc|{{.*}}_3.intel_gpu_cfl.prop|{{.*}}_3.sym
; CHECK-CFL-NEXT: _4.bc|{{.*}}_4.intel_gpu_cfl.prop|{{.*}}_4.sym
; CHECK-CFL-NEXT: _5.bc|{{.*}}_5.intel_gpu_cfl.prop|{{.*}}_5.sym
; CHECK-CFL-EMPTY:

; RUN: FileCheck %s -input-file=%t_0.intel_gpu_cfl.prop -check-prefix=CHECK-CFL-PROP
; RUN: FileCheck %s -input-file=%t_1.intel_gpu_cfl.prop -check-prefix=CHECK-CFL-PROP
; RUN: FileCheck %s -input-file=%t_3.intel_gpu_cfl.prop -check-prefix=CHECK-CFL-PROP
; RUN: FileCheck %s -input-file=%t_4.intel_gpu_cfl.prop -check-prefix=CHECK-CFL-PROP
; RUN: FileCheck %s -input-file=%t_5.intel_gpu_cfl.prop -check-prefix=CHECK-CFL-PROP
; CHECK-CFL-PROP: compile_target=2|oBAAAAAAAAQauRXZs91ZwV3XjZGb

; LNL does not support sg8 (=1) or sg64 (=2), so those modules
; are replaced by placeholders
; CHECK-LNL:      _0.bc|{{.*}}_0.intel_gpu_lnl_m.prop|{{.*}}_0.sym
; CHECK-LNL-NEXT: _1.intel_gpu_lnl_m.placeholder.bc|{{.*}}_1.intel_gpu_lnl_m.prop|{{.*}}_1.sym
; CHECK-LNL-NEXT: _2.intel_gpu_lnl_m.placeholder.bc|{{.*}}_2.intel_gpu_lnl_m.prop|{{.*}}_2.sym
; CHECK-LNL-NEXT: _3.bc|{{.*}}_3.intel_gpu_lnl_m.prop|{{.*}}_3.sym
; CHECK-LNL-NEXT: _4.bc|{{.*}}_4.intel_gpu_lnl_m.prop|{{.*}}_4.sym
; CHECK-LNL-NEXT: _5.bc|{{.*}}_5.intel_gpu_lnl_m.prop|{{.*}}_5.sym
; CHECK-LNL-EMPTY:

; BMG does not support sg8 (=1) or sg64 (=2), so those modules
; are replaced by placeholders
; CHECK-BMG:      _0.bc|{{.*}}_0.intel_gpu_bmg_g21.prop|{{.*}}_0.sym
; CHECK-BMG-NEXT: _1.intel_gpu_bmg_g21.placeholder.bc|{{.*}}_1.intel_gpu_bmg_g21.prop|{{.*}}_1.sym
; CHECK-BMG-NEXT: _2.intel_gpu_bmg_g21.placeholder.bc|{{.*}}_2.intel_gpu_bmg_g21.prop|{{.*}}_2.sym
; CHECK-BMG-NEXT: _3.bc|{{.*}}_3.intel_gpu_bmg_g21.prop|{{.*}}_3.sym
; CHECK-BMG-NEXT: _4.bc|{{.*}}_4.intel_gpu_bmg_g21.prop|{{.*}}_4.sym
; CHECK-BMG-NEXT: _5.bc|{{.*}}_5.intel_gpu_bmg_g21.prop|{{.*}}_5.sym
; CHECK-BMG-EMPTY:

; RUN: sycl-post-link -properties %t.dir/atomic16.ll -symbols -split=auto \
; RUN: -o %t-atomic16.table \
; RUN: -o intel_gpu_pvc,%t-atomic16-pvc.table \
; RUN: -o intel_gpu_bmg_g31,%t-atomic16-bmg.table \
; RUN: -o intel_gpu_cri,%t-atomic16-cri.table
; RUN: FileCheck %s -input-file=%t-atomic16_0.sym -check-prefix=CHECK-ATOMIC16
; RUN: FileCheck %s -input-file=%t-atomic16_1.sym -check-prefix=CHECK-ORDINARY
; RUN: FileCheck %s -input-file=%t-atomic16.table -check-prefix=CHECK-ATOMIC16-ALL
; RUN: FileCheck %s -input-file=%t-atomic16-pvc.table -check-prefix=CHECK-NO-ATOMIC16
; RUN: FileCheck %s -input-file=%t-atomic16-bmg.table -check-prefix=CHECK-NO-ATOMIC16
; RUN: FileCheck %s -input-file=%t-atomic16-cri.table -check-prefix=CHECK-ATOMIC16-CRI

; CHECK-ATOMIC16: atomic16_kernel
; CHECK-ORDINARY: ordinary_kernel

; CHECK-ATOMIC16-ALL: [Code|Properties|Symbols]
; CHECK-ATOMIC16-ALL-NEXT: _0.sym
; CHECK-ATOMIC16-ALL-NEXT: _1.sym
; CHECK-ATOMIC16-ALL-EMPTY:
; CHECK-ATOMIC16-ALL-NOT: {{.}}

; Targets without atomic16 get a placeholder for the atomic16 module.
; CHECK-NO-ATOMIC16: [Code|Properties|Symbols]
; CHECK-NO-ATOMIC16-NEXT: _0.intel_gpu_{{[a-z0-9_]+}}.placeholder.bc|{{.*}}_0.sym
; CHECK-NO-ATOMIC16-NEXT: _1.bc|{{.*}}_1.sym
; CHECK-NO-ATOMIC16-EMPTY:
; CHECK-NO-ATOMIC16-NOT: {{.}}

; CHECK-ATOMIC16-CRI: [Code|Properties|Symbols]
; CHECK-ATOMIC16-CRI-NEXT: _0.intel_gpu_cri.prop|{{.*}}_0.sym
; CHECK-ATOMIC16-CRI-NEXT: _1.intel_gpu_cri.prop|{{.*}}_1.sym
; CHECK-ATOMIC16-CRI-EMPTY:
; CHECK-ATOMIC16-CRI-NOT: {{.}}

;--- original.ll
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

define spir_kernel void @double_kernel(ptr addrspace(1) noundef align 8 %_arg_out) #0 !sycl_used_aspects !67 {
entry:
  %0 = load double, ptr addrspace(1) %_arg_out, align 8
  %mul.i = fmul double %0, 2.000000e-01
  store double %mul.i, ptr addrspace(1) %_arg_out, align 8
  ret void
}

define spir_kernel void @float_kernel(ptr addrspace(1) noundef align 4 %_arg_out) #0 {
entry:
  %0 = load float, ptr addrspace(1) %_arg_out, align 4
  %mul.i = fmul float %0, 0x3FC99999A0000000
  store float %mul.i, ptr addrspace(1) %_arg_out, align 4
  ret void
}

define spir_kernel void @reqd_sub_group_size_kernel_8() #0 !intel_reqd_sub_group_size !78 {
entry:
  ret void
}

define spir_kernel void @reqd_sub_group_size_kernel_16() #0 !intel_reqd_sub_group_size !79 {
entry:
  ret void
}

define spir_kernel void @reqd_sub_group_size_kernel_32() #0 !intel_reqd_sub_group_size !80 {
entry:
  ret void
}

define spir_kernel void @reqd_sub_group_size_kernel_64() #0 !intel_reqd_sub_group_size !81 {
entry:
  ret void
}

attributes #0 = { mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "sycl-module-id"="double.cpp" "sycl-optlevel"="3" "uniform-work-group-size"="true" }

!llvm.module.flags = !{!0, !1}
!opencl.spir.version = !{!2}
!spirv.Source = !{!3}
!llvm.ident = !{!64}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 1, i32 2}
!3 = !{i32 4, i32 100000}
!9 = !{!"fp64", i32 6}
!64 = !{!"clang version 19.0.0git (/ws/llvm/clang a7f3a637bdd6299831f903bbed9e8d069fea5c86)"}
!67 = !{!9}
!78 = !{i32 8}
!79 = !{i32 16}
!80 = !{i32 32}
!81 = !{i32 64}

;--- atomic16.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @atomic16_kernel() #0 !sycl_used_aspects !0 {
entry:
  ret void
}

define spir_kernel void @ordinary_kernel() #0 {
entry:
  ret void
}

attributes #0 = { "sycl-module-id"="atomic16.cpp" }

!0 = !{!1}
!1 = !{!"ext_oneapi_atomic16", i32 73}
