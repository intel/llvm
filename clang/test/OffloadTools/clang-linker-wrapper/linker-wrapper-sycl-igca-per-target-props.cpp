// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test that the properties of the device images concatenated into an IGCA
// uber-module are folded: the properties which are the same for all IGCA
// targets keep their property set, and the others go into a per-target set
// such as [SYCL/igca_20ca/device requirements].

// RUN: split-file %s %t
// RUN: llvm-as %t/fp64.ll -o %t/fp64.bc
// RUN: llvm-as %t/plain.ll -o %t/plain.bc
// RUN: chmod +x %t/ocloc

// The kernel of igca_20ca uses fp64 and the one of igca_30r does not, so the
// aspects differ while the required sub-group size is the same.
// RUN: llvm-offload-binary -o %t/diverge.pack \
// RUN:   --image=file=%t/fp64.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/diverge.pack -o %t/diverge.syclfb
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -foffload-include-binary %t/diverge.syclfb -emit-llvm %t/host.cpp -o - \
// RUN:   | FileCheck %s --check-prefix=DIVERGE
// DIVERGE: c"reqd_sub_group_size\00"
// DIVERGE: c"SYCL/device requirements\00"
// DIVERGE: c"aspects\00"
// DIVERGE: c"SYCL/igca_20ca/device requirements\00"
// DIVERGE: c"aspects\00"
// DIVERGE: c"SYCL/igca_30r/device requirements\00"
// DIVERGE: c"isIgcaModule\00"
// DIVERGE: c"SYCL/igca metadata\00"
// DIVERGE-NOT: c"SYCL/igca_{{[0-9a-z]+}}/igca metadata\00"

// IGCA targets with the same arch but different Intel GPUs share the
// per-target sets, so their properties must be the same.
// RUN: llvm-offload-binary -o %t/same-arch.pack \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/same-arch.pack -o %t/same-arch.syclfb
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -foffload-include-binary %t/same-arch.syclfb -emit-llvm %t/host.cpp -o - \
// RUN:   | FileCheck %s --check-prefix=SAME-ARCH
// SAME-ARCH: c"SYCL/device requirements\00"
// SAME-ARCH-NOT: c"SYCL/igca_
// SAME-ARCH: c"SYCL/igca metadata\00"
// SAME-ARCH-NOT: c"SYCL/igca_

// RUN: llvm-offload-binary -o %t/same-arch-diverge.pack \
// RUN:   --image=file=%t/fp64.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/plain.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: not clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only \
// RUN:   --ocloc-path=%t --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld %t/same-arch-diverge.pack \
// RUN:   -o %t/same-arch-diverge.syclfb 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SAME-ARCH-DIVERGE
// SAME-ARCH-DIVERGE: error: device images of IGCA targets with the arch 'igca_30r' have different properties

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

//--- host.cpp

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
