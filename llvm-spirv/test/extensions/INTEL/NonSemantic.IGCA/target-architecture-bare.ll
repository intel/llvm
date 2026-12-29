; RUN: llvm-spirv %s -spirv-text --spirv-igca-target=igca_60 -o - | FileCheck %s
; RUN: llvm-spirv %s -spirv-text -o - | FileCheck %s --check-prefix=NO-OPT
; RUN: llvm-spirv %s --spirv-igca-target=igca_60 -o %t.spv
; RUN: spirv-val %t.spv
; RUN: llvm-spirv -r %t.spv -o %t.rev.bc
; RUN: llvm-dis < %t.rev.bc | FileCheck %s --check-prefix=CHECK-LLVM

; A bare IGCA level (no "c"/"r"/"a" suffix) has no additional specifiers,
; so the translator omits the optional Specifiers operand rather than
; emitting an explicit zero (the spec allows either).
; igca_60 (xe-cri) is a real "Core" (bare) target per IntelGPUTargetParser.def.
;
; The IGCA target comes only from the command line: without
; --spirv-igca-target nothing is emitted, even if the IR carries an IGCA
; "target-cpu" attribute.

; NO-OPT-NOT: NonSemantic.IGCA

; CHECK: ExtInstImport [[#Import:]] "NonSemantic.IGCA"
; CHECK: TypeInt [[#I32T:]] 32 0
; CHECK-DAG: Constant [[#I32T]] [[#Major:]] 1
; CHECK-DAG: Constant [[#I32T]] [[#Minor:]] 0
; CHECK-DAG: Constant [[#I32T]] [[#Arch:]] 60
; CHECK: TypeVoid [[#VoidT:]]
; CHECK: ExtInst [[#VoidT]] [[#]] [[#Import]] NonSemanticIGCATargetArchitecture [[#Major]] [[#Minor]] [[#Arch]] {{$}}

; The reader exposes the instruction as module metadata, always with all
; four fields - Specifiers is 0 here since the instruction itself omitted it.
; CHECK-LLVM: !spirv.NonSemantic.IGCA.TargetArchitecture = !{![[#MD:]]}
; CHECK-LLVM: ![[#MD]] = !{i32 1, i32 0, i32 60, i32 0}

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() "target-cpu"="igca_60" {
  ret void
}
