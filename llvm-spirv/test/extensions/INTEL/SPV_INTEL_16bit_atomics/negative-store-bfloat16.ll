; Check that bfloat16 atomic store requires both SPV_KHR_bfloat16 and
; SPV_INTEL_16bit_atomics.

; RUN: not llvm-spirv %s --spirv-ext=+SPV_INTEL_16bit_atomics -o %t.nobf.spv 2>&1 | FileCheck %s --check-prefix=CHECK-NO-BF
; RUN: not llvm-spirv %s --spirv-ext=+SPV_KHR_bfloat16 -o %t.noatom.spv 2>&1 | FileCheck %s --check-prefix=CHECK-NO-ATOM

; CHECK-NO-BF: RequiresExtension: Feature requires the following SPIR-V extension:
; CHECK-NO-BF-NEXT: SPV_KHR_bfloat16
; CHECK-NO-BF-NEXT: NOTE: LLVM module contains bfloat type, translation of which requires this extension

; CHECK-NO-ATOM: RequiresExtension: Feature requires the following SPIR-V extension:
; CHECK-NO-ATOM-NEXT: SPV_INTEL_16bit_atomics

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

define dso_local spir_func void @test_AtomicStore_bfloat(ptr addrspace(1) %Arg) {
entry:
  tail call spir_func void @_Z19__spirv_AtomicStorePU3AS1DF16biiDF16b(ptr addrspace(1) %Arg, i32 1, i32 896, bfloat 1.000000e+00)
  ret void
}

declare dso_local spir_func void @_Z19__spirv_AtomicStorePU3AS1DF16biiDF16b(ptr addrspace(1), i32, i32, bfloat)
