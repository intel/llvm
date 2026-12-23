;; The test serves a purpose to check if Memory Semantics mask of Atomic
;; instructions is correctly translated to ITT memory ordering by
;; SPIRITTAnnotations pass, both for constant and non-constant masks:
;;   __itt_mem_order_relaxed = 0,        // SPIR-V 0x0
;;   __itt_mem_order_acquire = 1,        // SPIR-V 0x2
;;   __itt_mem_order_release = 2,        // SPIR-V 0x4
;;   __itt_mem_order_acquire_release = 3 // SPIR-V 0x8

; RUN: opt < %s -passes=SPIRITTAnnotations -S | FileCheck %s

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

;; Memory Semantics is a function argument.
define spir_func i32 @non_const_load(ptr addrspace(1) %ptr, i32 %sem) {
; CHECK-LABEL: define spir_func i32 @non_const_load(
; CHECK-NEXT: entry:
; CHECK-NEXT: [[OFFSET:%[0-9a-zA-Z._]+]] = and i32 %sem, 14
; CHECK-NEXT: [[TABLE:%[0-9a-zA-Z._]+]] = lshr i32 26468, [[OFFSET]]
; CHECK-NEXT: [[ORDER:%[0-9a-zA-Z._]+]] = and i32 [[TABLE]], 3
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 [[ORDER]])
; CHECK-NEXT: %res = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iii(ptr addrspace(1) %ptr, i32 1, i32 %sem)
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 [[ORDER]])
; CHECK-NEXT: ret i32 %res
entry:
  %res = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iii(ptr addrspace(1) %ptr, i32 1, i32 %sem)
  ret i32 %res
}

;; AtomicCompareExchange has two Memory Semantics operands: Equal and Unequal.
;; The annotation uses Equal one.
define spir_func i32 @non_const_cmpxchg(ptr addrspace(1) %ptr, i32 %equal, i32 %unequal) {
; CHECK-LABEL: define spir_func i32 @non_const_cmpxchg(
; CHECK-NEXT: entry:
; CHECK-NEXT: [[OFFSET:%[0-9a-zA-Z._]+]] = and i32 %equal, 14
; CHECK-NEXT: [[TABLE:%[0-9a-zA-Z._]+]] = lshr i32 26468, [[OFFSET]]
; CHECK-NEXT: [[ORDER:%[0-9a-zA-Z._]+]] = and i32 [[TABLE]], 3
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) [[ARG_ASCAST]], i32 2, i32 [[ORDER]])
; CHECK-NEXT: %res = call spir_func i32 @_Z29__spirv_AtomicCompareExchangePU3AS1iiiiii(ptr addrspace(1) %ptr, i32 1, i32 %equal, i32 %unequal, i32 1, i32 0)
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) [[ARG_ASCAST]], i32 2, i32 [[ORDER]])
; CHECK-NEXT: ret i32 %res
entry:
  %res = call spir_func i32 @_Z29__spirv_AtomicCompareExchangePU3AS1iiiiii(ptr addrspace(1) %ptr, i32 1, i32 %equal, i32 %unequal, i32 1, i32 0)
  ret i32 %res
}

;; Memory Semantics is a constant: the ordering is computed at compile time, no
;; instructions are added to compute it. SYCL RT always sets SubgroupMemory,
;; WorkgroupMemory and CrossWorkgroupMemory bits (896).
define spir_func void @const_orders(ptr addrspace(1) %ptr) {
; CHECK-LABEL: define spir_func void @const_orders(
; CHECK-NEXT: entry:
; CHECK-NOT: and i32
; CHECK-NOT: lshr
;; Relaxed
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 0)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 896, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 0)
;; Acquire
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 1)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 898, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 1)
;; Release
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 2)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 900, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 2)
;; AcquireRelease
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 3)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 904, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 3)
;; SequentiallyConsistent has no ITT counterpart, it's reported as relaxed
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 0)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 912, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 0)
;; Acquire | Release: Acquire is checked first
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 1)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 902, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 1)
;; Release | AcquireRelease: Release is checked first
; CHECK: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) {{.*}}, i32 1, i32 2)
; CHECK-NEXT: {{.*}}__spirv_AtomicStore{{.*}}, i32 908, i32 0)
; CHECK: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) {{.*}}, i32 1, i32 2)
; CHECK-NOT: and i32
; CHECK-NOT: lshr
; CHECK: ret void
entry:
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 896, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 898, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 900, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 904, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 912, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 902, i32 0)
  call spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1) %ptr, i32 1, i32 908, i32 0)
  ret void
}

;; Memory Semantics of an integer type other than i32 is converted to i32, the
;; same way for constant and non-constant masks.
define spir_func void @i64_sem(ptr addrspace(1) %ptr, i64 %sem) {
; CHECK-LABEL: define spir_func void @i64_sem(
; CHECK-NEXT: entry:
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 1)
; CHECK-NEXT: %res1 = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iil(ptr addrspace(1) %ptr, i32 1, i64 898)
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 1)
; CHECK-NEXT: [[SEM:%[0-9a-zA-Z._]+]] = trunc i64 %sem to i32
; CHECK-NEXT: [[OFFSET:%[0-9a-zA-Z._]+]] = and i32 [[SEM]], 14
; CHECK-NEXT: [[TABLE:%[0-9a-zA-Z._]+]] = lshr i32 26468, [[OFFSET]]
; CHECK-NEXT: [[ORDER:%[0-9a-zA-Z._]+]] = and i32 [[TABLE]], 3
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 [[ORDER]])
; CHECK-NEXT: %res2 = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iil(ptr addrspace(1) %ptr, i32 1, i64 %sem)
; CHECK-NEXT: [[ARG_ASCAST:%[0-9a-zA-Z._]+]] = addrspacecast ptr addrspace(1) %ptr to ptr addrspace(4)
; CHECK-NEXT: call spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4) [[ARG_ASCAST]], i32 0, i32 [[ORDER]])
; CHECK-NEXT: ret void
entry:
  %res1 = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iil(ptr addrspace(1) %ptr, i32 1, i64 898)
  %res2 = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iil(ptr addrspace(1) %ptr, i32 1, i64 %sem)
  ret void
}

;; A call with Memory Semantics, which isn't an integer, is not annotated.
define spir_func i32 @non_integer_sem(ptr addrspace(1) %ptr, float %sem) {
; CHECK-LABEL: define spir_func i32 @non_integer_sem(
; CHECK-NEXT: entry:
; CHECK-NEXT: %res = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iif(ptr addrspace(1) %ptr, i32 1, float %sem)
; CHECK-NEXT: ret i32 %res
entry:
  %res = call spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iif(ptr addrspace(1) %ptr, i32 1, float %sem)
  ret i32 %res
}

declare spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iii(ptr addrspace(1), i32, i32)
declare spir_func void @_Z19__spirv_AtomicStorePU3AS1iiii(ptr addrspace(1), i32, i32, i32)
declare spir_func i32 @_Z29__spirv_AtomicCompareExchangePU3AS1iiiiii(ptr addrspace(1), i32, i32, i32, i32, i32)
declare spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iil(ptr addrspace(1), i32, i64)
declare spir_func i32 @_Z18__spirv_AtomicLoadPU3AS1iif(ptr addrspace(1), i32, float)

; CHECK: declare spir_func void @__itt_offload_atomic_op_start(ptr addrspace(4), i32, i32)
; CHECK: declare spir_func void @__itt_offload_atomic_op_finish(ptr addrspace(4), i32, i32)
