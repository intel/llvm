; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20rc -o - | FileCheck %s --check-prefix=RC
; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20cra -o - | FileCheck %s --check-prefix=CRA
; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20rca -o - | FileCheck %s --check-prefix=CRA
; RUN: llvm-spirv %s --spirv-igca-target=igca_20rc -o %t.spv
; RUN: spirv-val %t.spv
; RUN: llvm-spirv -r %t.spv -o %t.rev.bc
; RUN: llvm-dis < %t.rev.bc | FileCheck %s --check-prefix=CHECK-LLVM

; "c" and "r" may both be present, in either order; the grammar allows it
; (Specifiers is a plain bitmask, so Compute|Render is a valid value).
; "a" ("exact") still only ever follows them.

; RC: ExtInstImport [[#Import:]] "NonSemantic.IGCA"
; RC: TypeInt [[#I32T:]] 32 0
; RC-DAG: Constant [[#I32T]] [[#Major:]] 1
; RC-DAG: Constant [[#I32T]] [[#Minor:]] 0
; RC-DAG: Constant [[#I32T]] [[#Arch:]] 20
; RC-DAG: Constant [[#I32T]] [[#Spec:]] 6
; RC: TypeVoid [[#VoidT:]]
; RC: ExtInst [[#VoidT]] [[#]] [[#Import]] NonSemanticIGCATargetArchitecture [[#Major]] [[#Minor]] [[#Arch]] [[#Spec]] {{$}}

; CRA: Constant {{[0-9]+}} [[#Spec:]] 7
; CRA: ExtInst {{.*}} NonSemanticIGCATargetArchitecture {{.*}} [[#Spec]] {{$}}

; CHECK-LLVM: !spirv.NonSemantic.IGCA.TargetArchitecture = !{![[#MD:]]}
; CHECK-LLVM: ![[#MD]] = !{i32 1, i32 0, i32 20, i32 6}

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
