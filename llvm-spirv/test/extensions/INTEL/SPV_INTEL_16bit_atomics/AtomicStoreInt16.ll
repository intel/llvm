; Check that OpAtomicStore alone is enough to declare the capability: the
; capability is determined by the type of the Value operand, since the
; instruction has no result type.

; RUN: llvm-spirv %s --spirv-ext=+SPV_INTEL_16bit_atomics -o %t.spv
; RUN: llvm-spirv -to-text %t.spv -o %t.spt
; RUN: FileCheck < %t.spt %s --check-prefix=CHECK-SPIRV

; RUN: llvm-spirv --spirv-target-env=SPV-IR -r %t.spv -o %t.rev.bc
; RUN: llvm-dis %t.rev.bc -o - | FileCheck %s --check-prefix=CHECK-LLVM-SPV

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

; CHECK-SPIRV: Capability Int16
; CHECK-SPIRV: Capability AtomicInt16CompareExchangeINTEL
; CHECK-SPIRV-NOT: Capability Int16AtomicsINTEL
; CHECK-SPIRV: Extension "SPV_INTEL_16bit_atomics"

define dso_local spir_func void @test_AtomicStore_i16(ptr addrspace(1) %Arg) {
entry:
  ; CHECK-SPIRV: AtomicStore
  ; CHECK-LLVM-SPV: call spir_func void @_Z19__spirv_AtomicStorePU3AS1siis(
  tail call spir_func void @_Z19__spirv_AtomicStorePU3AS1siis(ptr addrspace(1) %Arg, i32 1, i32 896, i16 42)
  ret void
}

declare dso_local spir_func void @_Z19__spirv_AtomicStorePU3AS1siis(ptr addrspace(1), i32, i32, i16)
