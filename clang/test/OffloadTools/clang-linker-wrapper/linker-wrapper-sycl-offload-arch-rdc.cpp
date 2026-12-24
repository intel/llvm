// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test the "rdc" linking flow for device code compiled with --offload-arch
// for IGCA targets.

// RUN: split-file %s %t
// RUN: llvm-as %t/kernel.ll -o %t/kernel.bc
// RUN: llvm-as %t/func.ll -o %t/func.bc
// RUN: llvm-as %t/other-kernel.ll -o %t/other-kernel.bc
// RUN: chmod +x %t/ocloc

// The device code of all translation units is linked separately for every
// IGCA target, then the images which define the same kernels are concatenated
// into an uber-module. Undefined symbols are errors because the device code is
// fully linked.
// RUN: llvm-offload-binary -o %t/kernel.pack \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc
// RUN: llvm-offload-binary -o %t/func.pack \
// RUN:   --image=file=%t/func.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/func.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc
// RUN: clang-linker-wrapper --dry-run --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack %t/func.pack -o %t/a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAP
// WRAP-DAG: spirv-to-ir-wrapper{{.*}} {{.*}}kernel{{.*}}igca_20ca{{.*}}.bc -o [[KERNEL0:[^ ]*\.bc]]
// WRAP-DAG: spirv-to-ir-wrapper{{.*}} {{.*}}func{{.*}}igca_20ca{{.*}}.bc -o [[FUNC0:[^ ]*\.bc]]
// WRAP-DAG: spirv-to-ir-wrapper{{.*}} {{.*}}kernel{{.*}}igca_30r{{.*}}.bc -o [[KERNEL1:[^ ]*\.bc]]
// WRAP-DAG: spirv-to-ir-wrapper{{.*}} {{.*}}func{{.*}}igca_30r{{.*}}.bc -o [[FUNC1:[^ ]*\.bc]]
// WRAP-DAG: llvm-link{{.*}} [[KERNEL0]] [[FUNC0]] -o [[LINKED0:[^ ]*\.bc]]
// WRAP-DAG: llvm-link{{.*}} [[KERNEL1]] [[FUNC1]] -o [[LINKED1:[^ ]*\.bc]]
// WRAP-DAG: sycl-post-link{{.*}} -undefined-symbols=error {{.*}}[[LINKED0]]
// WRAP-DAG: sycl-post-link{{.*}} -undefined-symbols=error {{.*}}[[LINKED1]]
// WRAP-DAG: llvm-spirv{{.*}} --spirv-igca-target=igca_20ca -o [[SPV0:[^ ]*\.spv]]
// WRAP-DAG: ocloc" {{.*}}-device pvc -output [[BIN0:[^ ]*]] -file [[SPV0]]
// WRAP-DAG: llvm-spirv{{.*}} --spirv-igca-target=igca_30r -o [[SPV1:[^ ]*\.spv]]
// WRAP-DAG: ocloc" {{.*}}-device mtl-u -output [[BIN1:[^ ]*]] -file [[SPV1]]
// WRAP: "{{.*}}ocloc" concat [[BIN0]] [[BIN1]] -out [[UBER:.*\.sycl\.uber.*\.bin]]
// WRAP-NOT: ocloc
// WRAP-NEXT: offload-wrapper: output: [[WRAPPER:.*\.bc]], input: [[UBER]]
// WRAP-NEXT: clang"{{.*}} -c -o [[OBJ:.*\.o]] [[WRAPPER]]
// WRAP-NEXT: "/usr/bin/ld" {{.*}}[[OBJ]]

// With --emit-fatbin-only the uber-modules are stored in the output container.
// Symbols defined in another translation unit are resolved.
// RUN: clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/kernel.pack %t/func.pack \
// RUN:   -o %t/a.fatbin 2>&1 | FileCheck %s --allow-empty --check-prefix=RESOLVED
// RESOLVED-NOT: Undefined function
// RESOLVED-NOT: error
// The container holds one SYCL image, the uber-module.
// RUN: llvm-objdump --offloading %t/a.fatbin | FileCheck %s --check-prefix=CONTAINER
// CONTAINER: OFFLOADING IMAGE [0]:
// CONTAINER: kind elf
// CONTAINER: producer sycl
// CONTAINER-NOT: OFFLOADING IMAGE

// Symbols which no translation unit defines are diagnosed by the SYCL
// post-link step.
// RUN: not clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/kernel.pack -o %t/unresolved.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNRESOLVED
// RUN: not clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --no-use-sycl-post-link-tool --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack -o %t/unresolved.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNRESOLVED
// UNRESOLVED-NOT: warning: Undefined function
// UNRESOLVED: error: Undefined function _Z3foov used by kernel

// The undefined symbols stay errors with -Wno-sycl-undefined-func-in-image,
// which the driver passes as -undefined-symbols=ignore. sycl-post-link takes
// -undefined-symbols= once, so only -undefined-symbols=error is passed.
// RUN: clang-linker-wrapper --dry-run --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-post-link-options=-undefined-symbols=ignore \
// RUN:   --sycl-undefined-symbols=ignore --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack -o %t/ignore.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=IGNORE
// IGNORE: sycl-post-link"
// IGNORE-SAME: -undefined-symbols=error
// IGNORE-NOT: -undefined-symbols=ignore
// RUN: clang-linker-wrapper --dry-run --emit-fatbin-only --ocloc-path=%t \
// RUN:   --no-use-sycl-post-link-tool --sycl-undefined-symbols=ignore \
// RUN:   --linker-path=/usr/bin/ld %t/kernel.pack -o %t/ignore.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=IGNORE-LIBRARY
// IGNORE-LIBRARY: sycl-post-link-library:{{.*}} UndefinedSymbols: error,

// Undefined symbols are allowed with dynamic linking of device images.
// RUN: clang-linker-wrapper --dry-run --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-allow-device-image-dependencies --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack -o %t/deps.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-ERRORS
// NO-ERRORS-NOT: -undefined-symbols=error

// With per-kernel split, the kernels of different translation units are put
// into separate uber-modules. The stub ocloc copies its input when it
// compiles and concatenates its inputs for `ocloc concat`.
// RUN: llvm-offload-binary -o %t/other-kernel.pack \
// RUN:   --image=file=%t/other-kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/other-kernel.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc
// RUN: clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-post-link-options=-split=kernel --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack %t/func.pack %t/other-kernel.pack -o %t/split.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPLIT
// SPLIT-COUNT-2: ocloc-stub: concat {{.*}}.out {{.*}}.out -out {{.*}}.bin
// SPLIT-NOT: ocloc-stub
// The container holds the two uber-modules.
// RUN: llvm-objdump --offloading %t/split.fatbin | FileCheck %s --check-prefix=SPLIT-CONTAINER
// SPLIT-CONTAINER-COUNT-2: producer sycl
// SPLIT-CONTAINER-NOT: OFFLOADING IMAGE

// When the IGCA targets do not define the same kernels, the kernels are
// grouped by the IGCA targets which define them (slices) before the SYCL
// post-link step: the kernels which both targets define are concatenated into
// an uber-module, while the kernel which only igca_30r defines is kept in its
// own image. The result is the same without splitting.
// RUN: llvm-offload-binary -o %t/slices.pack \
// RUN:   --image=file=%t/other-kernel.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/kernel.pack %t/func.pack %t/slices.pack \
// RUN:   -o %t/slices.fatbin 2>&1 | FileCheck %s --check-prefix=SLICES
// RUN: clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-post-link-options=-split=none --linker-path=/usr/bin/ld \
// RUN:   %t/kernel.pack %t/func.pack %t/slices.pack \
// RUN:   -o %t/slices.fatbin 2>&1 | FileCheck %s --check-prefix=SLICES
// SLICES: ocloc-stub: concat {{.*}}.out {{.*}}.out -out {{.*}}.bin
// SLICES-NOT: ocloc-stub
// The container holds the uber-module and the image of igca_30r.
// RUN: llvm-objdump --offloading %t/slices.fatbin \
// RUN:   | FileCheck %s --check-prefix=SLICES-CONTAINER
// SLICES-CONTAINER: OFFLOADING IMAGE [0]:
// SLICES-CONTAINER: arch igca_30r
// SLICES-CONTAINER: OFFLOADING IMAGE [1]:
// SLICES-CONTAINER: arch igca_20ca,igca_30r
// SLICES-CONTAINER-NOT: OFFLOADING IMAGE
// kernel is in both sub-modules of the uber-module, other_kernel in the image
// of igca_30r only.
// RUN: llvm-strings %t/slices.fatbin | FileCheck %s --check-prefix=SLICES-CODE
// SLICES-CODE: {{^}}NonSemantic.IGCA{{$}}
// SLICES-CODE-NOT: {{^}}kernel{{$}}
// SLICES-CODE: {{^}}other_kernel{{$}}
// SLICES-CODE-COUNT-2: {{^}}kernel{{$}}
// SLICES-CODE-NOT: {{^}}kernel{{$}}

// IGCA targets which split a slice into different device images are
// diagnosed.
// RUN: llvm-as %t/same-module.ll -o %t/same-module.bc
// RUN: llvm-as %t/diff-module.ll -o %t/diff-module.bc
// RUN: llvm-offload-binary -o %t/mismatch.pack \
// RUN:   --image=file=%t/same-module.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/diff-module.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: not clang-linker-wrapper --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-post-link-options=-split=source --linker-path=/usr/bin/ld \
// RUN:   %t/mismatch.pack -o %t/mismatch.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MISMATCH
// MISMATCH: error: device images of IGCA targets do not define the same kernels

//--- kernel.ll
target triple = "spir64-unknown-unknown"

declare spir_func void @_Z3foov()

define spir_kernel void @kernel() #0 {
  call spir_func void @_Z3foov()
  ret void
}

attributes #0 = { "sycl-module-id"="kernel.cpp" }

//--- func.ll
target triple = "spir64-unknown-unknown"

define spir_func void @_Z3foov() {
  ret void
}

//--- other-kernel.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @other_kernel() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="other-kernel.cpp" }

//--- same-module.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel1() #0 {
  ret void
}

define spir_kernel void @kernel2() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="a.cpp" }

//--- diff-module.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel1() #0 {
  ret void
}

define spir_kernel void @kernel2() #1 {
  ret void
}

attributes #0 = { "sycl-module-id"="a.cpp" }
attributes #1 = { "sycl-module-id"="b.cpp" }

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
