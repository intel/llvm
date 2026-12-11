// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test that the device code of an IGCA target is compiled ahead of time with
// ocloc for the Intel GPUs given in "code", and is kept as SPIR-V otherwise.

// RUN: split-file %s %t
// RUN: llvm-as %t/kernel.ll -o %t/kernel.bc
// RUN: chmod +x %t/ocloc

// The Intel GPUs are passed to ocloc in -device. ocloc does not accept the
// "xe-" prefix of the device names yet, so it is dropped. The compile-opts of
// the image are given in the format of spir64_gen and are passed on as given.
// Specialization constants are native, unlike for spir64_gen, because all
// IGCA targets support them.
// RUN: llvm-offload-binary -o %t/pvc.pack \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=PVC
// PVC: sycl-post-link"{{.*}} -spec-const=native
// PVC-NEXT: llvm-spirv"{{.*}} --spirv-igca-target=igca_20ca -o [[SPV:[^ ]*\.spv]]
// PVC-NEXT: ocloc" -output_no_suffix -spirv_input -device pvc -device_options pvc -ze-intel-enable-auto-large-GRF-mode -output [[BIN:[^ ]*]] -file [[SPV]]{{$}}
// PVC-NEXT: offload-wrapper: {{.*}} input: [[BIN]],

// All Intel GPUs of the image are passed to ocloc.
// RUN: llvm-offload-binary -o %t/mtl.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-h,code=xe-mtl-u
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mtl.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=MTL
// MTL: ocloc" {{.*}}-device mtl-h,mtl-u {{.*}}
// MTL-NOT: -exclude_ir

// With a single Intel GPU, sycl-post-link drops the kernels which the GPU does
// not support, as for spir64_gen. With several Intel GPUs no kernels are
// dropped.
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=FILTER-PVC
// FILTER-PVC: sycl-post-link"{{.*}} -o intel_gpu_pvc,{{.*}}.table
// RUN: llvm-offload-binary -o %t/mtl-u.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mtl-u.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=FILTER-MTL-U
// FILTER-MTL-U: sycl-post-link"{{.*}} -o intel_gpu_mtl_u,{{.*}}.table
// The IP version spelling of an Intel GPU is filtered for the GPU it names.
// RUN: llvm-offload-binary -o %t/ip.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe_12.60.7
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/ip.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=FILTER-IP
// FILTER-IP: sycl-post-link"{{.*}} -o intel_gpu_pvc,{{.*}}.table
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mtl.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=NO-FILTER
// NO-FILTER: sycl-post-link"
// NO-FILTER-NOT: intel_gpu_
// NO-FILTER-SAME: {{$}}

// --no-offload-embed-virtual-arch drops the SPIR-V from the native binary.
// RUN: llvm-offload-binary -o %t/no-embed.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u,embed-virtual-arch=0
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/no-embed.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=NO-EMBED
// NO-EMBED: ocloc" {{.*}}-device mtl-u -exclude_ir {{.*}}

// Without Intel GPUs, the device code is kept as SPIR-V and specialization
// constants are native.
// RUN: llvm-offload-binary -o %t/spirv.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/spirv.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=SPIRV
// SPIRV: sycl-post-link"{{.*}} -spec-const=native
// SPIRV-NOT: ocloc

// The native binary of an IGCA target compiled ahead of time is concatenated
// with the SPIR-V of an IGCA target kept as SPIR-V.
// RUN: llvm-offload-binary -o %t/mixed.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mixed.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MIXED --implicit-check-not=-spec-const=emulation
// MIXED-DAG: llvm-spirv"{{.*}} --spirv-igca-target=igca_20ca -o [[SPV0:[^ ]*\.spv]]
// MIXED-DAG: ocloc" {{.*}}-device pvc -output [[BIN:[^ ]*]] -file [[SPV0]]{{$}}
// MIXED-DAG: llvm-spirv"{{.*}} --spirv-igca-target=igca_30r -o [[SPV1:[^ ]*\.spv]]
// MIXED: ocloc" concat [[BIN]] [[SPV1]] -out {{.*}}.sycl.uber{{.*}}.bin

// Device images compiled ahead of time are registered for spir64_gen, which
// the SYCL runtime matches only to Intel GPUs, and so are the uber-modules of
// several IGCA targets. The SPIR-V of a single IGCA target is registered for
// spir64.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/pvc.pack %t/host.c -o %t/pvc.o
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/spirv.pack %t/host.c -o %t/spirv.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/pvc.o -o %t/pvc.r.o 2>&1 | FileCheck %s --check-prefix=WRAPPED-AOT
// WRAPPED-AOT: @.sycl_offloading.target.0 = internal unnamed_addr constant [11 x i8] c"spir64_gen\00"
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/spirv.o -o %t/spirv.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-SPIRV
// WRAPPED-SPIRV: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/mixed.pack %t/host.c -o %t/mixed.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/mixed.o -o %t/mixed.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-MIXED
// WRAPPED-MIXED: @.sycl_offloading.target.0 = internal unnamed_addr constant [11 x i8] c"spir64_gen\00"

//--- kernel.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() {
  ret void
}

//--- host.c

//--- ocloc
#!/bin/sh
echo "ocloc-stub: $*" >&2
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
