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
// IGCA targets support them. The linker wrapper lowers them after
// sycl-post-link to give them the same numeric IDs for all IGCA targets.
// RUN: llvm-offload-binary -o %t/pvc.pack \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC --implicit-check-not=-spec-const
// PVC: sycl-post-link"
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

// sycl-post-link drops no kernels of an IGCA target compiled ahead of time,
// also for a single Intel GPU, because the device image keeps its SPIR-V for
// the other GPUs. Nor does it with --no-offload-embed-virtual-arch, see
// NO-EMBED-FILTER.
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=NO-FILTER
// RUN: llvm-offload-binary -o %t/ip.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe_12.60.7
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/ip.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=NO-FILTER
// NO-FILTER: sycl-post-link"
// NO-FILTER-NOT: intel_gpu_
// NO-FILTER-SAME: {{$}}

// The default GRF mode of xe-pvc is given per device in the compile-opts, so
// ocloc applies it only to xe-pvc, also when the image is compiled for other
// Intel GPUs too or for the IP version of xe-pvc.
// RUN: llvm-offload-binary -o %t/pvc-group.pack \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,code=xe-pvc-vg,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc-group.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=GRF-GROUP
// GRF-GROUP: ocloc" -output_no_suffix -spirv_input -device pvc,pvc-vg -device_options pvc -ze-intel-enable-auto-large-GRF-mode -output
// GRF-GROUP: offload-wrapper: {{.*}} compile-opts: , link-opts: {{$}}
// The same for the IP version of xe-pvc.
// RUN: llvm-offload-binary -o %t/pvc-ip.pack \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe_12.60.7,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc-ip.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=GRF-IP
// GRF-IP: ocloc" -output_no_suffix -spirv_input -device 12.60.7 -device_options pvc -ze-intel-enable-auto-large-GRF-mode -output
// The compile-opts of an IGCA target kept as SPIR-V give the default GRF mode
// of xe-pvc in the JIT spelling, which the SYCL runtime applies only on xe-pvc.
// RUN: llvm-offload-binary -o %t/pvc-spirv.pack \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/pvc-spirv.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=GRF-SPIRV
// GRF-SPIRV-NOT: ocloc"
// GRF-SPIRV: offload-wrapper: {{.*}}.spv, compile-opts: -ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode, link-opts: {{$}}

// --no-offload-embed-virtual-arch drops the SPIR-V from the native binary.
// RUN: llvm-offload-binary -o %t/no-embed.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u,embed-virtual-arch=0
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/no-embed.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=NO-EMBED
// NO-EMBED: ocloc" {{.*}}-device mtl-u -exclude_ir {{.*}}
// sycl-post-link drops no kernels without the SPIR-V either.
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/no-embed.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-EMBED-FILTER
// NO-EMBED-FILTER: sycl-post-link"
// NO-EMBED-FILTER-NOT: intel_gpu_
// NO-EMBED-FILTER-SAME: {{$}}

// Without Intel GPUs, the device code is kept as SPIR-V and specialization
// constants are native.
// RUN: llvm-offload-binary -o %t/spirv.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/spirv.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPIRV --implicit-check-not=-spec-const
// SPIRV: sycl-post-link"
// SPIRV-NOT: ocloc

// The native binary of an IGCA target compiled ahead of time is concatenated
// with the SPIR-V of an IGCA target kept as SPIR-V.
// RUN: llvm-offload-binary -o %t/mixed.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mixed.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MIXED --implicit-check-not=-spec-const
// MIXED-DAG: llvm-spirv"{{.*}} --spirv-igca-target=igca_20ca -o [[SPV0:[^ ]*\.spv]]
// MIXED-DAG: ocloc" {{.*}}-device pvc -output [[BIN:[^ ]*]] -file [[SPV0]]{{$}}
// MIXED-DAG: llvm-spirv"{{.*}} --spirv-igca-target=igca_30r -o [[SPV1:[^ ]*\.spv]]
// MIXED: ocloc" concat [[BIN]] [[SPV1]] -out {{.*}}.sycl.uber{{.*}}.bin

// The uber-module has no compile-opts or link-opts of its own, and the
// properties that the sub-modules have in common keep their property set.
// Level Zero selects the sub-module for the device, so the uber-module requires
// no compile_target.
// RUN: llvm-offload-binary -o %t/mixed-opts.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_10r,kind=sycl,code=xe-tgl \
// RUN:   "--image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20,kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode"
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mixed-opts.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=MIXED-OPTS
// MIXED-OPTS: ocloc" concat {{.*}}.out {{.*}}.spv -out [[UBER:[^ ]*\.sycl\.uber[^ ]*\.bin]]
// MIXED-OPTS-NEXT: offload-wrapper: {{.*}} input: [[UBER]], compile-opts: , link-opts: {{$}}
// The wrapped uber-module has empty compile and link options, and the device
// requirements which both sub-modules share stay in [SYCL/device requirements]
// instead of a set per IGCA target.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/mixed-opts.pack %t/host.c -o %t/mixed-opts.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/mixed-opts.o -o %t/mixed-opts.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-MIXED-OPTS \
// RUN:       --implicit-check-not=compile_target \
// RUN:       --implicit-check-not=compile-opts \
// RUN:       --implicit-check-not=ftarget-register-alloc-mode \
// RUN:       --implicit-check-not='c"SYCL/igca_10r/device requirements\00"' \
// RUN:       --implicit-check-not='c"SYCL/igca_20/device requirements\00"'
// WRAPPED-MIXED-OPTS: @.sycl_offloading.opts.compile.0 = internal unnamed_addr constant [1 x i8] zeroinitializer
// WRAPPED-MIXED-OPTS: @.sycl_offloading.opts.link.0 = internal unnamed_addr constant [1 x i8] zeroinitializer
// WRAPPED-MIXED-OPTS: c"aspects\00"
// WRAPPED-MIXED-OPTS: c"SYCL/device requirements\00"

// The device images of IGCA targets keep the runtime target of their triple,
// whether they are compiled ahead of time, kept as SPIR-V, or combined into an
// uber-module. The SYCL runtime finds them by [SYCL/igca metadata], and Level
// Zero selects the sub-module of an uber-module for the device.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/pvc.pack %t/host.c -o %t/pvc.o
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/spirv.pack %t/host.c -o %t/spirv.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/pvc.o -o %t/pvc.r.o 2>&1 | FileCheck %s --check-prefix=WRAPPED-AOT
// WRAPPED-AOT: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"
// An IGCA target kept as SPIR-V.
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/spirv.o -o %t/spirv.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-SPIRV
// WRAPPED-SPIRV: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"
// An uber-module of both.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/mixed.pack %t/host.c -o %t/mixed.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/mixed.o -o %t/mixed.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-MIXED
// WRAPPED-MIXED: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"

// Every host object with device code calls __sycl_registerlib_<id>, where <id>
// is its -fsycl-unique-prefix, and the wrapper of its device images defines the
// function. The wrapper of an uber-module defines the functions of the host
// objects of every IGCA target in it: here the host object of the igca_20ca
// image (pvc) and the one of the igca_30r image (mtl).
// RUN: llvm-offload-binary -o %t/mtl-u.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   --offload-new-driver -fsycl-unique-prefix=pvc -emit-obj \
// RUN:   -fembed-offload-object=%t/pvc.pack %t/host.cpp -o %t/pvc-registerlib.o
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   --offload-new-driver -fsycl-unique-prefix=mtl -emit-obj \
// RUN:   -fembed-offload-object=%t/mtl-u.pack %t/host.cpp -o %t/mtl-registerlib.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/pvc-registerlib.o %t/mtl-registerlib.o -o %t/registerlib.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REGISTERLIB
// REGISTERLIB: ocloc-stub: concat
// REGISTERLIB-DAG: define weak void @__sycl_registerlib_pvc()
// REGISTERLIB-DAG: define weak void @__sycl_registerlib_mtl()

//--- kernel.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() {
  ret void
}

//--- host.c

//--- host.cpp

//--- ocloc
#!/bin/sh
echo "ocloc-stub: $*" >&2
if [ "$1" = concat ]; then
  shift
  while [ "$1" != -out ]; do
    inputs="$inputs $1"
    shift
  done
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
