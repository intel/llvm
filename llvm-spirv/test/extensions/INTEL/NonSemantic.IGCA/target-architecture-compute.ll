; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20c --spirv-max-version=1.5 -o - | FileCheck %s --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-EXT
; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_20c -o - | FileCheck %s --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-NOEXT
; RUN: llvm-spirv %s --spirv-igca-target=igca_20c -o %t.spv
; RUN: spirv-val %t.spv

; `--spirv-igca-target=igca_20c` (a real "Compute" target per
; IntelGPUTargetParser.def) must cause the translator to emit a
; single module-scope TargetArchitecture instruction from the
; NonSemantic.IGCA extended instruction set, with Architecture=20
; and Specifiers=0x4 (compute-only). The option also enables
; SPV_KHR_non_semantic_info, so no --spirv-ext is needed below
; SPIR-V 1.6.

; Check SPIR-V versions in a format magic number + version
; CHECK-SPIRV-EXT: 119734787 65536
; CHECK-SPIRV-EXT: Extension "SPV_KHR_non_semantic_info"
; CHECK-SPIRV-NOEXT: 119734787 67072

; CHECK-SPIRV: ExtInstImport [[#Import:]] "NonSemantic.IGCA"
; CHECK-SPIRV: TypeInt [[#I32T:]] 32 0
; CHECK-SPIRV-DAG: Constant [[#I32T]] [[#Major:]] 1
; CHECK-SPIRV-DAG: Constant [[#I32T]] [[#Minor:]] 0
; CHECK-SPIRV-DAG: Constant [[#I32T]] [[#Arch:]] 20
; CHECK-SPIRV-DAG: Constant [[#I32T]] [[#Spec:]] 4
; CHECK-SPIRV: TypeVoid [[#VoidT:]]
; CHECK-SPIRV: ExtInst [[#VoidT]] [[#]] [[#Import]] NonSemanticIGCATargetArchitecture [[#Major]] [[#Minor]] [[#Arch]] [[#Spec]] {{$}}

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
