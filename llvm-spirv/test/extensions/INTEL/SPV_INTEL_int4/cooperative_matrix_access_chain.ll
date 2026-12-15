; Clang loads and stores _BitInt(N) as i(sizeof * 8), so the result of an access
; chain into a cooperative matrix of i4 can't be typed from its uses.

; RUN: llvm-spirv %s --spirv-ext=+SPV_KHR_cooperative_matrix,+SPV_INTEL_int4 -o %t.spv
; RUN: llvm-spirv %t.spv -to-text -o %t.spt
; RUN: FileCheck < %t.spt %s --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-TYPED-PTR
; RUN: %if spirv-tools %{ spirv-val %t.spv %}

; RUN: llvm-spirv -r %t.spv -o %t.rev.bc
; RUN: llvm-dis < %t.rev.bc | FileCheck %s --check-prefix=CHECK-LLVM

; RUN: llvm-spirv %s --spirv-ext=+SPV_KHR_cooperative_matrix,+SPV_INTEL_int4,+SPV_KHR_untyped_pointers -o %t.spv
; RUN: llvm-spirv %t.spv -to-text -o %t.spt
; RUN: FileCheck < %t.spt %s --check-prefixes=CHECK-SPIRV,CHECK-SPIRV-UNTYPED-PTR
; RUN: %if spirv-tools %{ spirv-val %t.spv %}

; CHECK-SPIRV-DAG: TypeInt [[#Int8:]] 8 0
; CHECK-SPIRV-DAG: TypeInt [[#Int4:]] 4 0
; CHECK-SPIRV-DAG: TypeBool [[#Bool:]]
; CHECK-SPIRV-DAG: TypeCooperativeMatrixKHR [[#Matrix:]] [[#Int4]]
; CHECK-SPIRV-TYPED-PTR-DAG: TypePointer [[#Int4Ptr:]] 8 [[#Int4]]
; CHECK-SPIRV-UNTYPED-PTR-DAG: TypeUntypedPointerKHR [[#Int4Ptr:]] 8

; CHECK-SPIRV-LABEL: {{^[0-9]+ Function }}
; CHECK-SPIRV-TYPED-PTR: AccessChain [[#Int4Ptr]] [[#Elem:]] [[#]] [[#]]
; CHECK-SPIRV-UNTYPED-PTR: UntypedAccessChainKHR [[#Int4Ptr]] [[#Elem:]] [[#Matrix]] [[#]] [[#]]
; CHECK-SPIRV: Load [[#Int4]] [[#Val:]] [[#Elem]]
; CHECK-SPIRV: UConvert [[#Int8]] [[#]] [[#Val]]
; CHECK-SPIRV: UConvert [[#Int4]] [[#New:]] [[#]]
; CHECK-SPIRV: Store [[#Elem]] [[#New]]

; CHECK-SPIRV-LABEL: {{^[0-9]+ Function }}
; CHECK-SPIRV-TYPED-PTR: AccessChain [[#Int4Ptr]] [[#Elem:]] [[#]] [[#]]
; CHECK-SPIRV-UNTYPED-PTR: UntypedAccessChainKHR [[#Int4Ptr]] [[#Elem:]] [[#Matrix]] [[#]] [[#]]
; CHECK-SPIRV: Load [[#Int4]] [[#Val:]] [[#Elem]]
; CHECK-SPIRV: UConvert [[#Int8]] [[#Byte:]] [[#Val]]
; CHECK-SPIRV: UConvert [[#Int4]] [[#]] [[#Byte]]
; CHECK-SPIRV: SConvert [[#Int8]] [[#Ext:]] [[#]]
; CHECK-SPIRV: UConvert [[#Int4]] [[#New:]] [[#Ext]]
; CHECK-SPIRV: Store [[#Elem]] [[#New]]

; An i1 is not held in a byte this way: the byte load stays a byte load.
; CHECK-SPIRV-LABEL: {{^[0-9]+ Function }}
; CHECK-SPIRV-NOT: Load [[#Bool]]
; CHECK-SPIRV: Load [[#Int8]]

; CHECK-LLVM-LABEL: define spir_func void @flip_o2
; CHECK-LLVM: [[ELEM:%[A-Za-z0-9.]+]] = call spir_func ptr addrspace(4) @_Z19__spirv_AccessChain
; CHECK-LLVM: [[VAL:%[A-Za-z0-9.]+]] = load i4, ptr addrspace(4) [[ELEM]]
; CHECK-LLVM: zext i4 [[VAL]] to i8
; CHECK-LLVM: [[NEW:%[A-Za-z0-9.]+]] = trunc i8 %{{.*}} to i4
; CHECK-LLVM: store i4 [[NEW]], ptr addrspace(4) [[ELEM]]

; CHECK-LLVM-LABEL: define spir_func void @copy_o0
; CHECK-LLVM: [[ELEM:%[A-Za-z0-9.]+]] = call spir_func ptr addrspace(4) @_Z19__spirv_AccessChain
; CHECK-LLVM: [[VAL:%[A-Za-z0-9.]+]] = load i4, ptr addrspace(4) [[ELEM]]
; CHECK-LLVM: [[EXT:%[A-Za-z0-9.]+]] = sext i4 %{{.*}} to i8
; CHECK-LLVM: [[NEW:%[A-Za-z0-9.]+]] = trunc i8 [[EXT]] to i4
; CHECK-LLVM: store i4 [[NEW]], ptr addrspace(4) [[ELEM]]

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64"
target triple = "spir64-unknown-unknown"

; Flip bit 0 of unsigned element I, with masked byte accesses and no trunc or
; zext.
define spir_func void @flip_o2(i64 %I) {
entry:
  %M = alloca target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0), align 8
  %G = addrspacecast ptr %M to ptr addrspace(4)
  %Obj = call spir_func target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0) @_Z26__spirv_CompositeConstruct(i4 0)
  store target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0) %Obj, ptr addrspace(4) %G, align 8
  %Elem = call spir_func ptr addrspace(4) @_Z19__spirv_AccessChainIDU4_EPT_Pvm(ptr addrspace(4) %G, i64 %I)
  %Byte = load i8, ptr addrspace(4) %Elem, align 1
  %Flipped = xor i8 %Byte, 1
  %New = and i8 %Flipped, 15
  store i8 %New, ptr addrspace(4) %Elem, align 1
  ret void
}

; Copy signed element I through i4, with the byte truncated after the load and
; extended before the store.
define spir_func void @copy_o0(i64 %I) {
entry:
  %M = alloca target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0), align 8
  %G = addrspacecast ptr %M to ptr addrspace(4)
  %Obj = call spir_func target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0) @_Z26__spirv_CompositeConstruct(i4 0)
  store target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0) %Obj, ptr addrspace(4) %G, align 8
  %Elem = call spir_func ptr addrspace(4) @_Z19__spirv_AccessChainIDB4_EPT_Pvm(ptr addrspace(4) %G, i64 %I)
  %Byte = load i8, ptr addrspace(4) %Elem, align 1
  %Val = trunc i8 %Byte to i4
  %New = sext i4 %Val to i8
  store i8 %New, ptr addrspace(4) %Elem, align 1
  ret void
}

define spir_func i8 @bool_byte() {
entry:
  %B = alloca i1, align 1
  store i1 true, ptr %B, align 1
  %Byte = load i8, ptr %B, align 1
  ret i8 %Byte
}

declare spir_func target("spirv.CooperativeMatrixKHR", i4, 3, 8, 64, 0) @_Z26__spirv_CompositeConstruct(i4)

declare spir_func ptr addrspace(4) @_Z19__spirv_AccessChainIDU4_EPT_Pvm(ptr addrspace(4), i64)

declare spir_func ptr addrspace(4) @_Z19__spirv_AccessChainIDB4_EPT_Pvm(ptr addrspace(4), i64)
