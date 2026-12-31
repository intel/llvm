// REQUIRES: system-linux, x86-registered-target, sycl-post-link, llvm-spirv

// Test the "no-rdc" linking flow for device code compiled with --offload-arch
// for IGCA targets.

// RUN: split-file %s %t
// RUN: llvm-as %t/resolved.ll -o %t/resolved.bc
// RUN: llvm-as %t/unresolved.ll -o %t/unresolved.bc
// RUN: llvm-as %t/two-kernels.ll -o %t/two-kernels.bc
// RUN: llvm-as %t/one-of-two-kernels.ll -o %t/one-of-two-kernels.bc
// RUN: llvm-as %t/bf16.ll -o %t/bf16.bc
// RUN: llvm-as %t/features.ll -o %t/features.bc
// RUN: mkdir -p %t/lib
// RUN: llvm-as %t/bf16-lib.ll -o %t/lib/libsycl-fallback-bfloat16.bc
// RUN: llvm-as %t/bf16-lib.ll -o %t/lib/libsycl-native-bfloat16.bc
// RUN: chmod +x %t/ocloc

// The device images of every IGCA target are processed separately and the
// images which define the same kernels are concatenated into an uber-module.
// Undefined symbols are errors because the device code is fully linked.
// RUN: llvm-offload-binary -o %t/multi.pack \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --ocloc-path=%t \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   %t/multi.pack -o %t/a.out 2>&1 | FileCheck %s --check-prefix=WRAP
// WRAP-DAG: sycl-post-link{{.*}} -undefined-symbols=error {{.*}}igca_20ca{{.*}}.bc
// WRAP-DAG: sycl-post-link{{.*}} -undefined-symbols=error {{.*}}igca_30r{{.*}}.bc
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
// The arch of an uber-module lists its IGCA targets in sorted order, whatever
// the order of the input images.
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --ocloc-path=%t --linker-path=/usr/bin/ld \
// RUN:   %t/multi.pack -o %t/multi.fatbin 2>&1 | FileCheck %s --check-prefix=FATBIN
// FATBIN: "{{.*}}ocloc" concat {{.*}}.out {{.*}}.out -out {{.*}}.sycl.uber{{.*}}.bin
// FATBIN-NOT: offload-wrapper
// FATBIN-NOT: "/usr/bin/ld"
// The container holds one SYCL image, the uber-module.
// RUN: llvm-objdump --offloading %t/multi.fatbin | FileCheck %s --check-prefix=CONTAINER
// CONTAINER: OFFLOADING IMAGE [0]:
// CONTAINER: kind elf
// CONTAINER-NEXT: arch igca_20ca,igca_30r
// CONTAINER-NEXT: triple spir64-unknown-unknown
// CONTAINER-NEXT: producer sycl
// CONTAINER-NOT: OFFLOADING IMAGE

// A single IGCA target does not require ocloc.
// RUN: llvm-offload-binary -o %t/single.pack \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --linker-path=/usr/bin/ld %t/single.pack -o %t/single.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SINGLE
// SINGLE: llvm-spirv
// SINGLE-NOT: ocloc

// Undefined symbols are diagnosed by the SYCL post-link step.
// RUN: llvm-offload-binary -o %t/unresolved.pack \
// RUN:   --image=file=%t/unresolved.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl
// RUN: not clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only \
// RUN:   --linker-path=/usr/bin/ld %t/unresolved.pack -o %t/unresolved.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNRESOLVED
// RUN: not clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only \
// RUN:   --no-use-sycl-post-link-tool --linker-path=/usr/bin/ld \
// RUN:   %t/unresolved.pack -o %t/unresolved.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNRESOLVED
// UNRESOLVED-NOT: warning: Undefined function
// UNRESOLVED: error: Undefined function _Z3foov used by kernel
// UNRESOLVED-NEXT: Undefined global variable _Z3bar used by kernel

// Undefined symbols are allowed with dynamic linking of device images.
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only \
// RUN:   --sycl-allow-device-image-dependencies \
// RUN:   --sycl-post-link-options=-allow-device-image-dependencies \
// RUN:   --linker-path=/usr/bin/ld %t/unresolved.pack -o %t/deps.fatbin
// RUN: llvm-objdump --offloading %t/deps.fatbin | FileCheck %s --check-prefix=DEPS
// DEPS: arch igca_20ca
// DEPS-NEXT: triple spir64-unknown-unknown
// sycl-post-link does not treat undefined symbols as errors.
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --sycl-allow-device-image-dependencies --linker-path=/usr/bin/ld \
// RUN:   %t/unresolved.pack -o %t/deps.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-ERRORS
// NO-ERRORS-NOT: -undefined-symbols=error

// With per-kernel split, every uber-module holds the images of one kernel.
// The stub ocloc copies its input when it compiles
// and concatenates its inputs for `ocloc concat`.
// RUN: llvm-offload-binary -o %t/split.pack \
// RUN:   --image=file=%t/two-kernels.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/two-kernels.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-post-link-options=-split=kernel --linker-path=/usr/bin/ld \
// RUN:   %t/split.pack -o %t/split.fatbin 2>&1 | FileCheck %s --check-prefix=SPLIT
// SPLIT-COUNT-2: ocloc-stub: concat {{.*}}.out {{.*}}.out -out {{.*}}.bin
// SPLIT-NOT: ocloc-stub
// The container holds the two uber-modules.
// RUN: llvm-objdump --offloading %t/split.fatbin | FileCheck %s --check-prefix=SPLIT-CONTAINER
// SPLIT-CONTAINER-COUNT-2: arch igca_20ca,igca_30r
// SPLIT-CONTAINER-NOT: OFFLOADING IMAGE

// When the IGCA targets do not define the same kernels, the kernels are
// grouped by the IGCA targets which define them (slices): the kernels defined
// by both targets are concatenated into an uber-module, while the kernels
// defined only by igca_30r are kept in their own image.
// RUN: llvm-offload-binary -o %t/slices.pack \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u \
// RUN:   --image=file=%t/two-kernels.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/slices.pack -o %t/slices.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SLICES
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

// When a module defines the kernels of several slices, sycl-post-link puts
// them into different device images: kernel1, defined by both targets, is
// concatenated into an uber-module, while kernel2, defined only by igca_20ca,
// is kept in its own image.
// RUN: llvm-offload-binary -o %t/split-slices.pack \
// RUN:   --image=file=%t/two-kernels.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/one-of-two-kernels.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --wrapper-verbose --linker-path=/usr/bin/ld %t/split-slices.pack \
// RUN:   -o %t/split-slices.fatbin 2>&1 | FileCheck %s --check-prefix=SPLIT-SLICES
// SPLIT-SLICES-COUNT-2: sycl-post-link{{.*}} -igca-slices={{.*}}.txt
// SPLIT-SLICES: ocloc-stub: concat {{.*}}.out {{.*}}.out -out {{.*}}.bin
// SPLIT-SLICES-NOT: ocloc-stub
// The container holds the uber-module of kernel1 and the image of kernel2.
// RUN: llvm-objdump --offloading %t/split-slices.fatbin \
// RUN:   | FileCheck %s --check-prefix=SPLIT-SLICES-CONTAINER
// SPLIT-SLICES-CONTAINER: OFFLOADING IMAGE [0]:
// SPLIT-SLICES-CONTAINER: arch igca_20ca,igca_30r
// SPLIT-SLICES-CONTAINER: OFFLOADING IMAGE [1]:
// SPLIT-SLICES-CONTAINER: arch igca_20ca
// SPLIT-SLICES-CONTAINER-NOT: OFFLOADING IMAGE
// The same images are created when sycl-post-link runs in process.
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --no-use-sycl-post-link-tool --linker-path=/usr/bin/ld \
// RUN:   %t/split-slices.pack -o %t/split-slices-library.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SLICES
// RUN: llvm-objdump --offloading %t/split-slices-library.fatbin \
// RUN:   | FileCheck %s --check-prefix=SPLIT-SLICES-CONTAINER

// The fallback and native bfloat16 device libraries are separate images which
// define no kernels. They are kept next to the image with the kernel.
// RUN: llvm-offload-binary -o %t/bf16.pack \
// RUN:   --image=file=%t/bf16.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-device-library-location=%t/lib --linker-path=/usr/bin/ld \
// RUN:   %t/bf16.pack -o %t/bf16.fatbin 2>&1 | FileCheck %s --allow-empty --check-prefix=BF16
// BF16-NOT: ocloc-stub
// The container holds the image with the kernel and the two library images.
// RUN: llvm-objdump --offloading %t/bf16.fatbin \
// RUN:   | FileCheck %s --check-prefix=BF16-CONTAINER
// BF16-CONTAINER-COUNT-3: producer sycl
// BF16-CONTAINER-NOT: OFFLOADING IMAGE

// No kernels are dropped from an IGCA target compiled ahead of time for a
// single Intel GPU, even those which the GPU does not support, because the
// device images keep their SPIR-V for the other GPUs: the kernel requiring
// sub-group size 8 is not supported by xe-pvc, the kernel calling a function
// which uses fp64 not by xe-dg2, and the kernel requiring sub-group size 64 by
// neither. Both targets define every kernel, so every kernel goes into an
// uber-module.
// RUN: llvm-offload-binary -o %t/features.pack \
// RUN:   --image=file=%t/features.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/features.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-dg2
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/features.pack -o %t/features.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FEATURES
// FEATURES-COUNT-3: ocloc-stub: concat {{.*}}.out {{.*}}.out -out {{.*}}.bin
// FEATURES-NOT: ocloc-stub: concat
// The container holds the three uber-modules.
// RUN: llvm-objdump --offloading %t/features.fatbin \
// RUN:   | FileCheck %s --check-prefix=FEATURES-CONTAINER
// FEATURES-CONTAINER-COUNT-3: producer sycl
// FEATURES-CONTAINER-NOT: OFFLOADING IMAGE
// Every kernel is in the output.
// RUN: llvm-strings %t/features.fatbin \
// RUN:   | FileCheck %s --check-prefix=FEATURES-KERNELS
// FEATURES-KERNELS-DAG: kernel_common
// FEATURES-KERNELS-DAG: kernel_sg8
// FEATURES-KERNELS-DAG: kernel_fp64
// FEATURES-KERNELS-DAG: kernel_sg64

// The same holds for --no-offload-embed-virtual-arch.
// RUN: llvm-offload-binary -o %t/features-no-embed.pack \
// RUN:   --image=file=%t/features.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-dg2,embed-virtual-arch=0
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/features-no-embed.pack \
// RUN:   -o %t/features-no-embed.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FEATURES-NO-EMBED
// FEATURES-NO-EMBED-COUNT-3: ocloc-stub: {{.*}}-device dg2 -exclude_ir
// Every kernel is in the output.
// RUN: llvm-strings %t/features-no-embed.fatbin \
// RUN:   | FileCheck %s --check-prefix=FEATURES-KERNELS

// IGCA targets compiled ahead of time are combined with IGCA targets kept as
// SPIR-V: `ocloc concat` combines the native binary with the SPIR-V for every
// kernel, also for those which the Intel GPU does not support. Level Zero
// selects the sub-module of an uber-module for the device, so the uber-modules
// keep the runtime target of the IGCA targets and are not restricted to the
// Intel GPU of their first sub-module.
// RUN: llvm-offload-binary -o %t/mixed.pack \
// RUN:   --image=file=%t/features.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/features.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/mixed.pack -o %t/mixed.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MIXED
// MIXED-COUNT-3: ocloc-stub: {{.*}}-device pvc
// MIXED-COUNT-3: ocloc-stub: concat {{.*}}.out {{.*}}.spv -out {{.*}}.bin
// MIXED-NOT: ocloc-stub
// Every uber-module records the archs of both IGCA targets.
// RUN: llvm-objdump --offloading %t/mixed.fatbin \
// RUN:   | FileCheck %s --check-prefix=MIXED-CONTAINER
// MIXED-CONTAINER-COUNT-3: arch igca_20ca,igca_30r
// MIXED-CONTAINER-NOT: OFFLOADING IMAGE
// Every kernel is in the output. The images have no compile_target and keep
// the spir64 runtime target, not spir64_gen.
// RUN: llvm-strings %t/mixed.fatbin | FileCheck %s --check-prefix=FEATURES-KERNELS
// RUN: llvm-strings %t/mixed.fatbin | FileCheck %s --check-prefix=MIXED-STRINGS \
// RUN:   --implicit-check-not=compile_target
// MIXED-STRINGS-NOT: spir64_gen

// The device images of several IGCA targets kept as SPIR-V are concatenated
// too.
// RUN: llvm-offload-binary -o %t/spirv.pack \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/resolved.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --linker-path=/usr/bin/ld %t/spirv.pack -o %t/spirv.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPIRV
// SPIRV: ocloc-stub: concat {{.*}}.spv {{.*}}.spv -out {{.*}}.bin
// SPIRV-NOT: ocloc-stub
// The uber-module keeps the spir64 runtime target.
// RUN: llvm-strings %t/spirv.fatbin | FileCheck %s --check-prefix=SPIRV-TARGET
// SPIRV-TARGET-NOT: spir64_gen

// When several IGCA targets are combined, the bfloat16 device library is
// linked into the device code of every target, so that all the sub-modules of
// an uber-module define the same kernels. A target kept as SPIR-V uses the
// fallback library.
// RUN: llvm-offload-binary -o %t/bf16-mixed.pack \
// RUN:   --image=file=%t/bf16.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc \
// RUN:   --image=file=%t/bf16.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --ocloc-path=%t --sycl-device-library-location=%t/lib \
// RUN:   --linker-path=/usr/bin/ld %t/bf16-mixed.pack -o %t/bf16-mixed.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-MIXED --implicit-check-not=--device-lib-dir
// BF16-MIXED-DAG: llvm-link"{{.*}}igca_20ca{{.*}}.bc {{.*}}libsycl-native-bfloat16.bc
// BF16-MIXED-DAG: llvm-link"{{.*}}igca_30r{{.*}}.bc {{.*}}libsycl-fallback-bfloat16.bc
// The uber-module records the archs of both IGCA targets, and the container
// holds no separate library images.
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-device-library-location=%t/lib --linker-path=/usr/bin/ld \
// RUN:   %t/bf16-mixed.pack -o %t/bf16-mixed.fatbin
// RUN: llvm-objdump --offloading %t/bf16-mixed.fatbin \
// RUN:   | FileCheck %s --check-prefix=BF16-MIXED-CONTAINER
// BF16-MIXED-CONTAINER: arch igca_20ca,igca_30r
// BF16-MIXED-CONTAINER-NOT: OFFLOADING IMAGE

// With several IGCA targets kept as SPIR-V, every target uses the fallback
// library and the native library is not passed to sycl-post-link.
// RUN: llvm-offload-binary -o %t/bf16-spirv.pack \
// RUN:   --image=file=%t/bf16.bc,triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl \
// RUN:   --image=file=%t/bf16.bc,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --sycl-device-library-location=%t/lib --linker-path=/usr/bin/ld \
// RUN:   %t/bf16-spirv.pack -o %t/bf16-spirv.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-SPIRV \
// RUN:       --implicit-check-not=--device-lib-dir \
// RUN:       --implicit-check-not=libsycl-native-bfloat16.bc
// BF16-SPIRV-DAG: llvm-link"{{.*}}igca_20ca{{.*}}.bc {{.*}}libsycl-fallback-bfloat16.bc
// BF16-SPIRV-DAG: llvm-link"{{.*}}igca_30r{{.*}}.bc {{.*}}libsycl-fallback-bfloat16.bc
// The images of both targets are concatenated into one uber-module.
// RUN: clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only --ocloc-path=%t \
// RUN:   --sycl-device-library-location=%t/lib --linker-path=/usr/bin/ld \
// RUN:   %t/bf16-spirv.pack -o %t/bf16-spirv.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-SPIRV-CONCAT
// BF16-SPIRV-CONCAT-COUNT-1: ocloc-stub: concat {{.*}}.spv {{.*}}.spv -out {{.*}}.bin
// BF16-SPIRV-CONCAT-NOT: ocloc-stub
// The container holds only the uber-module, and no separate library images.
// RUN: llvm-objdump --offloading %t/bf16-spirv.fatbin \
// RUN:   | FileCheck %s --check-prefix=BF16-SPIRV-CONTAINER
// BF16-SPIRV-CONTAINER-COUNT-1: producer sycl
// BF16-SPIRV-CONTAINER-NOT: OFFLOADING IMAGE

// With --sycl-no-offloadlib, no bfloat16 device library is linked into the
// device code of any target, neither for the target compiled ahead of time nor
// for the target kept as SPIR-V, and none is passed to sycl-post-link.
// RUN: clang-linker-wrapper --dry-run --no-sycl-rdc --emit-fatbin-only \
// RUN:   --ocloc-path=%t --sycl-device-library-location=%t/lib \
// RUN:   --sycl-no-offloadlib --linker-path=/usr/bin/ld %t/bf16-mixed.pack \
// RUN:   -o %t/bf16-no-offloadlib.fatbin 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-NO-OFFLOADLIB \
// RUN:       --implicit-check-not=bfloat16.bc \
// RUN:       --implicit-check-not=--device-lib-dir
// BF16-NO-OFFLOADLIB-DAG: sycl-post-link{{.*}}igca_20ca{{.*}}.bc
// BF16-NO-OFFLOADLIB-DAG: sycl-post-link{{.*}}igca_30r{{.*}}.bc

//--- resolved.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() {
  ret void
}

//--- unresolved.ll
target triple = "spir64-unknown-unknown"

declare spir_func void @_Z3foov()
declare spir_func i64 @_Z28__spirv_GlobalInvocationId_xv()
declare void @llvm.assume(i1)

@_Z3bar = external addrspace(1) global i32
@__spirv_BuiltInGlobalInvocationId = external addrspace(1) constant <3 x i64>

define spir_kernel void @kernel() {
  call spir_func void @_Z3foov()
  %id = call spir_func i64 @_Z28__spirv_GlobalInvocationId_xv()
  call void @llvm.assume(i1 true)
  %val = load i32, ptr addrspace(1) @_Z3bar
  %gid = load <3 x i64>, ptr addrspace(1) @__spirv_BuiltInGlobalInvocationId
  ret void
}

//--- two-kernels.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel1() #0 {
  ret void
}

define spir_kernel void @kernel2() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="two-kernels.cpp" }

//--- one-of-two-kernels.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel1() #0 {
  ret void
}

attributes #0 = { "sycl-module-id"="two-kernels.cpp" }

//--- bf16.ll
target triple = "spir64-unknown-unknown"

declare spir_func zeroext i16 @__devicelib_ConvertFToBF16INTEL(ptr addrspace(4))

define spir_kernel void @kernel(ptr addrspace(4) %p) {
  %bf = call spir_func zeroext i16 @__devicelib_ConvertFToBF16INTEL(ptr addrspace(4) %p)
  ret void
}

//--- bf16-lib.ll
target triple = "spir64-unknown-unknown"

define spir_func zeroext i16 @__devicelib_ConvertFToBF16INTEL(ptr addrspace(4) %p) {
  ret i16 0
}

//--- features.ll
target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel_common() {
  ret void
}

define spir_kernel void @kernel_sg8() !intel_reqd_sub_group_size !0 {
  ret void
}

define spir_kernel void @kernel_fp64() {
  call spir_func void @uses_fp64()
  ret void
}

define spir_kernel void @kernel_sg64() !intel_reqd_sub_group_size !1 {
  ret void
}

define internal spir_func void @uses_fp64() !sycl_used_aspects !2 {
  ret void
}

!0 = !{i32 8}
!1 = !{i32 64}
!2 = !{!3}
!3 = !{!"fp64", i32 6}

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
