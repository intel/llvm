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

// IGCA targets compiled ahead of time cannot be combined with IGCA targets kept
// as SPIR-V.
// RUN: llvm-offload-binary -o %t/mixed.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: not clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/mixed.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=MIXED
// MIXED: error: IGCA targets compiled ahead of time for Intel GPUs cannot be combined with IGCA targets kept as SPIR-V

// The device images of IGCA targets keep the runtime target of their triple,
// whether they are compiled ahead of time or kept as SPIR-V. The SYCL runtime
// finds them by [SYCL/igca metadata].
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/pvc.pack %t/host.c -o %t/pvc.o
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t/spirv.pack %t/host.c -o %t/spirv.o
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/pvc.o -o %t/pvc.r.o 2>&1 | FileCheck %s --check-prefix=WRAPPED-AOT
// WRAPPED-AOT: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"
// RUN: clang-linker-wrapper --print-wrapped-module --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   -r %t/spirv.o -o %t/spirv.r.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPED-SPIRV
// WRAPPED-SPIRV: @.sycl_offloading.target.0 = internal unnamed_addr constant [7 x i8] c"spir64\00"

// The uber-module wrapper defines the __sycl_registerlib_<id> functions of the
// host objects of every IGCA target, not only those of the first one.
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
