; RUN: not llvm-spirv %s --spirv-igca-target=igca_20x -o %t.spv 2>&1 | FileCheck %s
; RUN: not llvm-spirv %s --spirv-igca-target=100c -o %t.spv 2>&1 | FileCheck %s
; RUN: not llvm-spirv %s --spirv-igca-target=igca_20a -o %t.spv 2>&1 | FileCheck %s
; RUN: not llvm-spirv %s --spirv-igca-target=igca_20cc -o %t.spv 2>&1 | FileCheck %s
; RUN: not llvm-spirv %s --spirv-igca-target=igca_20rr -o %t.spv 2>&1 | FileCheck %s
; RUN: not llvm-spirv %s --spirv-igca-target=igca_20crc -o %t.spv 2>&1 | FileCheck %s

; --spirv-igca-target must name an IGCA target, igca_<N>[c|r][a].
; "a" ("exact") is only valid after "c" or "r" -- bare "a" alone is
; specifically undefined by the spec, and is not a real IGCA spelling
; either way. "c"/"r" may each appear at most once, so a repeat of
; either (including with the other specifier in between) is rejected.

; CHECK: InvalidIGCATarget: Expects igca_<N>[c|r][a] IGCA target:

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
