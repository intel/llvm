; RUN: not llvm-spirv %s --spirv-igca-target=igca_20c --spirv-igca-target=igca_60 -o %t.spv 2>&1 | FileCheck %s

; --spirv-igca-target may only be given once; otherwise which value wins
; depends silently on command-line order.

; CHECK: Error: --spirv-igca-target cannot be used more than once

target triple = "spir64-unknown-unknown"

define spir_kernel void @foo() {
  ret void
}
