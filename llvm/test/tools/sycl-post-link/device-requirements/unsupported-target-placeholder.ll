; A module whose requirements the target does not support is replaced by a
; placeholder for that target: the kernel keeps its name and signature but has
; an empty body, and its properties carry the original requirements plus a
; marker, so that the runtime can report the kernel as unsupported.

; RUN: sycl-post-link -properties -symbols -split=kernel -S \
; RUN:   -o %t.table -o spir64_x86_64,%t-cpu.table %s
; RUN: FileCheck %s -input-file=%t.table -check-prefix=CHECK-ALL
; RUN: FileCheck %s -input-file=%t-cpu.table -check-prefix=CHECK-CPU
; RUN: FileCheck %s -input-file=%t_0.spir64_x86_64.placeholder.ll \
; RUN:   -check-prefix=CHECK-PLACEHOLDER-IR
; RUN: FileCheck %s -input-file=%t_0.spir64_x86_64.prop \
; RUN:   -check-prefix=CHECK-PLACEHOLDER-PROP
; RUN: FileCheck %s -input-file=%t_1.spir64_x86_64.prop \
; RUN:   -check-prefix=CHECK-SUPPORTED-PROP
; RUN: FileCheck %s -input-file=%t_0.sym -check-prefix=CHECK-SYM

; Without a target, no placeholder is emitted.
; CHECK-ALL:      [Code|Properties|Symbols]
; CHECK-ALL-NEXT: {{.*}}_0.ll|{{.*}}_0.prop|{{.*}}_0.sym
; CHECK-ALL-NEXT: {{.*}}_1.ll|{{.*}}_1.prop|{{.*}}_1.sym
; CHECK-ALL-EMPTY:

; CHECK-CPU:      [Code|Properties|Symbols]
; CHECK-CPU-NEXT: {{.*}}_0.spir64_x86_64.placeholder.ll|{{.*}}_0.spir64_x86_64.prop|{{.*}}_0.sym
; CHECK-CPU-NEXT: {{.*}}_1.ll|{{.*}}_1.spir64_x86_64.prop|{{.*}}_1.sym
; CHECK-CPU-EMPTY:

; CHECK-PLACEHOLDER-IR:     target triple = "spir64-unknown-unknown"
; CHECK-PLACEHOLDER-IR-NOT: @helper
; CHECK-PLACEHOLDER-IR:     define spir_kernel void @sg2_kernel(ptr addrspace(1) %0) {
; CHECK-PLACEHOLDER-IR-NEXT: entry:
; CHECK-PLACEHOLDER-IR-NEXT:   ret void
; CHECK-PLACEHOLDER-IR-NEXT: }
; CHECK-PLACEHOLDER-IR-NOT: @helper
; CHECK-PLACEHOLDER-IR-NOT: define

; CHECK-PLACEHOLDER-PROP: [SYCL/device requirements]
; CHECK-PLACEHOLDER-PROP-DAG: compile_target=2|
; CHECK-PLACEHOLDER-PROP-DAG: reqd_sub_group_size=1|2
; CHECK-PLACEHOLDER-PROP-DAG: unsupported_by_compile_target=1|1

; CHECK-SUPPORTED-PROP:     [SYCL/device requirements]
; CHECK-SUPPORTED-PROP-NOT: unsupported_by_compile_target

; CHECK-SYM: sg2_kernel

target triple = "spir64-unknown-unknown"

define internal void @helper(ptr addrspace(1) %p) {
  store i32 1, ptr addrspace(1) %p
  ret void
}

define spir_kernel void @sg2_kernel(ptr addrspace(1) %p) #0 !intel_reqd_sub_group_size !0 {
entry:
  call void @helper(ptr addrspace(1) %p)
  ret void
}

define spir_kernel void @plain_kernel() #0 {
entry:
  ret void
}

attributes #0 = { "sycl-module-id"="a.cpp" }

!0 = !{i32 2}
