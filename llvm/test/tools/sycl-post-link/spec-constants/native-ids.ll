; Test that -spec-const-ids gives the numeric IDs of native specialization
; constants: a specialization constant takes consecutive IDs from the one in the
; file, and the metadata lists the specialization constants in the order of
; their IDs rather than of their uses.

; RUN: split-file %s %t
; RUN: sycl-post-link -properties -spec-const=native \
; RUN:   -spec-const-ids=%t/ids.txt -S %t/input.ll -o %t/out.table
; RUN: FileCheck %s < %t/out_0.ll

; B is used before A. A is a composite with two elements, so it takes the IDs 3
; and 4.
; CHECK: call spir_func i32 @_Z20__spirv_SpecConstantii(i32 7, i32 22)
; CHECK: call spir_func i32 @_Z20__spirv_SpecConstantii(i32 3, i32 11)
; CHECK: call spir_func float @_Z20__spirv_SpecConstantif(i32 4, float 1.200000e+01)
; CHECK: !sycl.specialization-constants = !{![[A:[0-9]+]], ![[B:[0-9]+]]}
; CHECK: !sycl.specialization-constants-default-values = !{![[A_DEF:[0-9]+]], ![[B_DEF:[0-9]+]]}
; CHECK-DAG: ![[A]] = !{!"A", i32 3, i32 0, i32 4, i32 4, i32 4, i32 4}
; CHECK-DAG: ![[B]] = !{!"B", i32 7, i32 0, i32 4}
; CHECK-DAG: ![[A_DEF]] = !{%struct.A { i32 11, float 1.200000e+01 }}
; CHECK-DAG: ![[B_DEF]] = !{i32 22}

; Every specialization constant of the input must have an ID.
; RUN: not --crash sycl-post-link -properties -spec-const=native \
; RUN:   -spec-const-ids=%t/partial.txt -S %t/input.ll -o %t/partial.table 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PARTIAL
; PARTIAL: no numeric ID is assigned to the specialization constant 'B'

; RUN: not sycl-post-link -properties -spec-const=native \
; RUN:   -spec-const-ids=%t/invalid.txt -S %t/input.ll -o %t/invalid.table 2>&1 \
; RUN:   | FileCheck %s --check-prefix=INVALID
; INVALID: error: invalid specialization constant ID 'A x' in '{{.*}}invalid.txt'

; RUN: not sycl-post-link -properties -spec-const=emulation \
; RUN:   -spec-const-ids=%t/ids.txt -S %t/input.ll -o %t/emulation.table 2>&1 \
; RUN:   | FileCheck %s --check-prefix=EMULATION
; EMULATION: error: -spec-const-ids requires -spec-const=native

;--- ids.txt
A 3
B 7
;--- partial.txt
A 3
;--- invalid.txt
A x
;--- input.ll
target triple = "spir64-unknown-unknown"

%struct.A = type { i32, float }
%class.specialization_id.A = type { %struct.A }
%class.specialization_id.int = type { i32 }

@id_a = dso_local addrspace(1) global %class.specialization_id.A { %struct.A { i32 11, float 1.200000e+01 } }, align 4
@id_b = dso_local addrspace(1) global %class.specialization_id.int { i32 22 }, align 4
@name_a = private unnamed_addr addrspace(1) constant [2 x i8] c"A\00", align 1
@name_b = private unnamed_addr addrspace(1) constant [2 x i8] c"B\00", align 1

define spir_kernel void @k() {
  %tmp = alloca %struct.A, align 4
  %b = call i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1) @name_b, ptr addrspace(1) @id_b, ptr null)
  call void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A) align 4 %tmp, ptr addrspace(1) @name_a, ptr addrspace(1) @id_a, ptr null)
  ret void
}

declare i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1), ptr addrspace(1), ptr)
declare void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A), ptr addrspace(1), ptr addrspace(1), ptr)
