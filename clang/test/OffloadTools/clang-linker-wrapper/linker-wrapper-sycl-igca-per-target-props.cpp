// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test that the properties which differ between the device images concatenated
// into an IGCA uber-module are recorded in the property sets of their IGCA
// target, such as [SYCL/igca_20ca/device requirements], and that the
// properties they have in common keep their property set.

// RUN: split-file %s %t
// RUN: llvm-as %t/fp64.ll -o %t/fp64.bc
// RUN: llvm-as %t/plain.ll -o %t/plain.bc
// RUN: chmod +x %t/ocloc

// The kernel of igca_20ca uses fp64 and the one of igca_30r does not, so the
// aspects differ while the required sub-group size is the same.
// RUN: llvm-offload-binary -o %t/diverge.pack \
// RUN:   --image=file=%t/fp64.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/diverge.pack %t/host.c -o %t/diverge.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/diverge.o -o %t/diverge.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DIVERGE
// DIVERGE: c"reqd_sub_group_size\00"
// DIVERGE: c"SYCL/device requirements\00"
// DIVERGE-NOT: c"reqd_sub_group_size\00"
// DIVERGE: c"aspects\00"
// DIVERGE: c"SYCL/igca_20ca/device requirements\00"
// DIVERGE-NOT: c"reqd_sub_group_size\00"
// DIVERGE: c"aspects\00"
// DIVERGE: c"SYCL/igca_30r/device requirements\00"

// IGCA targets with the same arch but different Intel GPUs share the property
// sets of their arch. Their properties are the same, so they keep their set.
// RUN: llvm-offload-binary -o %t/same-arch.pack \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/same-arch.pack %t/host.c -o %t/same-arch.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/same-arch.o -o %t/same-arch.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SAME-ARCH --implicit-check-not=compile_target \
// RUN:       --implicit-check-not='c"SYCL/igca_30r/device requirements\00"'
// SAME-ARCH: c"SYCL/device requirements\00"

// Any other difference between IGCA targets with the same arch is an error.
// RUN: llvm-offload-binary -o %t/same-arch-diverge.pack \
// RUN:   --image=file=%t/fp64.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: not clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only \
// RUN:   --ocloc-path=%t --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld %t/same-arch-diverge.pack \
// RUN:   -o %t/same-arch-diverge.syclfb 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SAME-ARCH-DIVERGE
// SAME-ARCH-DIVERGE: error: device images of IGCA target 'igca_30r' with different properties cannot be combined into an uber-module

//--- fp64.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() !intel_reqd_sub_group_size !0 {
  call spir_func void @uses_fp64()
  ret void
}

define internal spir_func void @uses_fp64() !sycl_used_aspects !1 {
  ret void
}

!0 = !{i32 16}
!1 = !{!2}
!2 = !{!"fp64", i32 6}

//--- plain.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() !intel_reqd_sub_group_size !0 {
  ret void
}

!0 = !{i32 16}

//--- host.c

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
