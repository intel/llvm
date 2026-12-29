; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_15ra -o - | FileCheck %s
; RUN: llvm-spirv %s --spirv-igca-target=igca_15ra -o %t.spv
; RUN: spirv-val %t.spv

; The "ra" suffix denotes the render variant restricted to the exact target
; architecture, i.e. Specifiers = Render (0x2) | Exact (0x1) = 0x3. igca_15ra
; (xe-acm/xe-dg2) is a real RenderExact target per IntelGPUTargetParser.def.

; CHECK: ExtInstImport [[#Import:]] "NonSemantic.IGCA"
; CHECK: TypeInt [[#I32T:]] 32 0
; CHECK-DAG: Constant [[#I32T]] [[#Major:]] 1
; CHECK-DAG: Constant [[#I32T]] [[#Minor:]] 0
; CHECK-DAG: Constant [[#I32T]] [[#Arch:]] 15
; CHECK-DAG: Constant [[#I32T]] [[#Spec:]] 3
; CHECK: TypeVoid [[#VoidT:]]
; CHECK: ExtInst [[#VoidT]] [[#]] [[#Import]] NonSemanticIGCATargetArchitecture [[#Major]] [[#Minor]] [[#Arch]] [[#Spec]] {{$}}

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
