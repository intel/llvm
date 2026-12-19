; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20rc -o - | FileCheck %s --check-prefix=RC
; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20cra -o - | FileCheck %s --check-prefix=CRA
; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20rca -o - | FileCheck %s --check-prefix=CRA
; RUN: llvm-spirv %s --spirv-igca-target=igca_20rc -o %t.spv
; RUN: spirv-val %t.spv

; "c" and "r" may both be present, in either order; no real target needs
; this yet, but the grammar allows it (Specifiers is a plain bitmask, so
; Compute|Render is a valid value regardless of whether any real device
; needs it). "a" ("exact") still only ever follows them.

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

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
