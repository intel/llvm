// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test that the specialization constants of the device images concatenated
// into IGCA uber-modules get the same numeric IDs for all IGCA targets and
// device images: the IDs follow the order of the symbolic IDs of all the
// specialization constants used by the linked modules, and the properties of
// the specialization constants list them in the order of their IDs.

// RUN: split-file %s %t
// RUN: llvm-as %t/a.ll -o %t/a.bc
// RUN: llvm-as %t/b.ll -o %t/b.bc
// RUN: llvm-as %t/b-scalar.ll -o %t/b-scalar.bc
// RUN: chmod +x %t/ocloc

// The kernel 'both' of igca_20ca uses B before A and the one of igca_30r uses
// A before B. A is a composite with two elements, so it takes the IDs 0 and 1,
// B takes 2 and C, used only by the kernel 'only_20ca' in another device image,
// takes 3.
// RUN: llvm-offload-binary -o %t/x.pack \
// RUN:   --image=file=%t/a.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/b.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/x.pack -o %t/x.syclfb
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -foffload-include-binary %t/x.syclfb -emit-llvm %t/host.cpp -o - \
// RUN:   | FileCheck %s
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --no-use-sycl-post-link-tool \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/x.pack -o %t/x-lib.syclfb
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -foffload-include-binary %t/x-lib.syclfb -emit-llvm %t/host.cpp -o - \
// RUN:   | FileCheck %s

// The properties of A and B: {ID, offset, size} per element.
// CHECK: c"A\00"
// CHECK-NEXT: c"\C0\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\04\00\00\00\01\00\00\00\04\00\00\00\04\00\00\00"
// CHECK-NEXT: c"B\00"
// CHECK-NEXT: c"`\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\04\00\00\00"
// CHECK: c"SYCL/specialization constants\00"
// The default values of A and B in the order of their IDs: 11, 12.0f, 22.
// CHECK: c"all\00"
// CHECK-NEXT: c"`\00\00\00\00\00\00\00\0B\00\00\00\00\00@A\16\00\00\00"
// CHECK: c"SYCL/specialization constants default values\00"
// CHECK-NOT: c"SYCL/igca_{{[0-9a-z]+}}/specialization constants
// CHECK: c"C\00"
// CHECK-NEXT: c"`\00\00\00\00\00\00\00\03\00\00\00\00\00\00\00\04\00\00\00"
// CHECK: c"SYCL/specialization constants\00"
// CHECK: c"all\00"
// CHECK-NEXT: c" \00\00\00\00\00\00\00!\00\00\00"
// CHECK: c"SYCL/specialization constants default values\00"
// CHECK-NOT: c"SYCL/igca_{{[0-9a-z]+}}/specialization constants

// A specialization constant must take the same number of IDs in all modules.
// RUN: llvm-offload-binary -o %t/mismatch.pack \
// RUN:   --image=file=%t/a.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/b-scalar.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: not clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mismatch.pack -o %t/mismatch.syclfb 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MISMATCH
// MISMATCH: error: the specialization constant 'A' takes {{[12]}} and {{[12]}} numeric IDs in different device images

//--- a.ll
target triple = "spir64-unknown-unknown"

%struct.A = type { i32, float }
%class.specialization_id.A = type { %struct.A }
%class.specialization_id.int = type { i32 }

@id_a = dso_local addrspace(1) global %class.specialization_id.A { %struct.A { i32 11, float 1.200000e+01 } }, align 4
@id_b = dso_local addrspace(1) global %class.specialization_id.int { i32 22 }, align 4
@id_c = dso_local addrspace(1) global %class.specialization_id.int { i32 33 }, align 4
@name_a = private unnamed_addr addrspace(1) constant [2 x i8] c"A\00", align 1
@name_b = private unnamed_addr addrspace(1) constant [2 x i8] c"B\00", align 1
@name_c = private unnamed_addr addrspace(1) constant [2 x i8] c"C\00", align 1

; Uses B before A.
define spir_kernel void @both() {
  %tmp = alloca %struct.A, align 4
  %b = call i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1) @name_b, ptr addrspace(1) @id_b, ptr null)
  call void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A) align 4 %tmp, ptr addrspace(1) @name_a, ptr addrspace(1) @id_a, ptr null)
  ret void
}

; Only igca_20ca defines this kernel, and only it uses C.
define spir_kernel void @only_20ca() {
  %c = call i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1) @name_c, ptr addrspace(1) @id_c, ptr null)
  ret void
}

declare i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1), ptr addrspace(1), ptr)
declare void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A), ptr addrspace(1), ptr addrspace(1), ptr)
//--- b.ll
target triple = "spir64-unknown-unknown"

%struct.A = type { i32, float }
%class.specialization_id.A = type { %struct.A }
%class.specialization_id.int = type { i32 }

@id_a = dso_local addrspace(1) global %class.specialization_id.A { %struct.A { i32 11, float 1.200000e+01 } }, align 4
@id_b = dso_local addrspace(1) global %class.specialization_id.int { i32 22 }, align 4
@name_a = private unnamed_addr addrspace(1) constant [2 x i8] c"A\00", align 1
@name_b = private unnamed_addr addrspace(1) constant [2 x i8] c"B\00", align 1

; Uses A before B.
define spir_kernel void @both() {
  %tmp = alloca %struct.A, align 4
  call void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A) align 4 %tmp, ptr addrspace(1) @name_a, ptr addrspace(1) @id_a, ptr null)
  %b = call i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1) @name_b, ptr addrspace(1) @id_b, ptr null)
  ret void
}

declare i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1), ptr addrspace(1), ptr)
declare void @_Z40__sycl_getComposite2020SpecConstantValueI1AET_PKcPvS3_(ptr sret(%struct.A), ptr addrspace(1), ptr addrspace(1), ptr)
//--- b-scalar.ll
target triple = "spir64-unknown-unknown"

%class.specialization_id.int = type { i32 }

@id_a = dso_local addrspace(1) global %class.specialization_id.int { i32 11 }, align 4
@name_a = private unnamed_addr addrspace(1) constant [2 x i8] c"A\00", align 1

; A is a scalar here.
define spir_kernel void @both() {
  %a = call i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1) @name_a, ptr addrspace(1) @id_a, ptr null)
  ret void
}

declare i32 @_Z37__sycl_getScalar2020SpecConstantValueIiET_PKcPvS3_(ptr addrspace(1), ptr addrspace(1), ptr)
//--- host.cpp
void f() {}
//--- ocloc
#!/bin/sh
if [ "$1" = concat ]; then
  shift
  inputs=""
  while [ "$1" != "-out" ]; do inputs="$inputs $1"; shift; done
  cat $inputs > "$2"
  exit 0
fi
while [ $# -gt 0 ]; do
  case "$1" in
    -output) output="$2"; shift ;;
    -file) input="$2"; shift ;;
  esac
  shift
done
cp "$input" "$output"
