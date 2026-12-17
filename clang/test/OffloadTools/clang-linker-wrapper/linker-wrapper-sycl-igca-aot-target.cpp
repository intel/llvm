/// SYCL device code for an IGCA target, e.g. igca_30r, is compiled ahead of
/// time for the Intel GPUs in its code list, or kept as SPIR-V without them.
/// Both device images keep the runtime target spirv64; the SYCL runtime finds
/// IGCA images by [SYCL/igca metadata].

// REQUIRES: x86-registered-target, spirv-to-ir-wrapper, sycl-post-link
// REQUIRES: llvm-spirv
// UNSUPPORTED: system-windows

// RUN: mkdir -p %t-ocloc
// RUN: cp %S/Inputs/fake-ocloc/ocloc %t-ocloc/ocloc
// RUN: chmod +x %t-ocloc/ocloc

// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe-mtl-u --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-aot.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --ocloc-path=%t-ocloc --emit-fatbin-only --linker-path=/usr/bin/ld \
// RUN:   -o %t-aot.fatbin %t-aot.o
// RUN: llvm-strings %t-aot.fatbin | FileCheck %s --check-prefix=AOT
// RUN: llvm-strings %t-aot.fatbin | FileCheck %s --check-prefix=AOT-OCLOC
// AOT-NOT: {{^spir64(_gen)?$}}
// AOT: {{^spirv64$}}
// AOT-NOT: {{^spir64(_gen)?$}}
/// The device image is the output of ocloc.
// AOT-OCLOC: FAKE-OCLOC-OUTPUT

/// ocloc gets both --ocloc-options= and the JIT spelling used for options
/// that the driver passes for the whole spirv64 triple.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   --device-linker=sycl:spirv64-unknown-unknown=--ocloc-options=-from-ocloc \
// RUN:   --device-linker=sycl:spirv64-unknown-unknown=--jit-linker-options=-from-jit-link \
// RUN:   --device-compiler=sycl:spirv64-unknown-unknown=--jit-compiler-options=-from-jit-compile \
// RUN:   --device-linker=sycl:spirv64-unknown-unknown=--opencl-aot-options=-wrong-tool \
// RUN:   2>&1 | FileCheck %s --check-prefix=OPTS --implicit-check-not=-wrong-tool
// OPTS: ocloc{{.*}} -device mtl-u{{ }}
// OPTS-SAME: -from-jit-compile
// OPTS-SAME: -from-ocloc
// OPTS-SAME: -from-jit-link

/// ocloc gets the Intel GPUs from --code, so a -device in the options is an
/// error.
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   "--device-compiler=sycl:spirv64-unknown-unknown=--ocloc-options=-device bmg" \
// RUN:   2>&1 | FileCheck %s --check-prefix=USER-DEVICE --implicit-check-not=ocloc
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   "--device-compiler=sycl:spirv64-unknown-unknown=--ocloc-options=-device=bmg" \
// RUN:   2>&1 | FileCheck %s --check-prefix=USER-DEVICE --implicit-check-not=ocloc
// USER-DEVICE: error: '-device' is not supported with '--offload-arch=xe-mtl-u'

/// With --no-embed-virtual-arch, ocloc drops the SPIR-V.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   --no-embed-virtual-arch 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-EMBED
// NO-EMBED: ocloc{{.*}} -device mtl-u -exclude_ir
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EMBED --implicit-check-not=-exclude_ir
// EMBED: ocloc{{.*}} -device mtl-u{{ }}

/// Specialization constants stay native for an IGCA target, even when it is
/// also compiled ahead of time, so no image with default values is made.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   -sycl-add-default-spec-consts-image 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPEC-CONSTS \
// RUN:       --implicit-check-not=-generate-device-image-default-spec-consts
// SPEC-CONSTS: sycl-post-link{{.*}} -spec-const=native
// SPEC-CONSTS: ocloc

/// A static library compiled without --offload-arch has arch=generic and
/// records the options for JIT, e.g. the PVC large register file default.
/// Linked with an IGCA target with Intel GPUs, the options of the IGCA target
/// apply, so ocloc does not get the JIT options.
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-generic.o
// RUN: rm -f %t-generic.a
// RUN: llvm-ar rcs %t-generic.a %t-generic.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o %t-generic.a --dry-run \
// RUN:   2>&1 | FileCheck %s --check-prefix=GENERIC-LIB \
// RUN:       --implicit-check-not=error: --implicit-check-not=auto-large-GRF
// GENERIC-LIB: llvm-link" --suppress-warnings {{[^ ]+}}.bc {{[^ ]+}}.bc -o
// GENERIC-LIB: ocloc{{.*}} -device mtl-u{{ }}

/// Without an Intel GPU, the IGCA target is kept as SPIR-V, also with the
/// runtime target spirv64. SPIR-V compiled without --offload-arch keeps spir64.
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=igca_30r --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-jit.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --ocloc-path=%t-ocloc --emit-fatbin-only --linker-path=/usr/bin/ld \
// RUN:   -o %t-jit.fatbin %t-jit.o
// RUN: llvm-strings %t-jit.fatbin | FileCheck %s --check-prefix=JIT \
// RUN:     --implicit-check-not=FAKE-OCLOC-OUTPUT
// JIT-NOT: {{^spir64(_gen)?$}}
// JIT: {{^spirv64$}}
// JIT-NOT: {{^spir64(_gen)?$}}
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --emit-fatbin-only --linker-path=/usr/bin/ld \
// RUN:   -o %t-generic.fatbin %t-generic.o
// RUN: llvm-strings %t-generic.fatbin | FileCheck %s --check-prefix=GENERIC
// GENERIC-NOT: {{^spirv64$}}
// GENERIC: {{^spir64$}}
// GENERIC-NOT: {{^spirv64$}}

/// --ocloc-options= for the whole spirv64 triple do not reach a JIT image.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-jit.o --dry-run \
// RUN:   --device-linker=sycl:spirv64-unknown-unknown=--ocloc-options=-library-compilation \
// RUN:   --device-linker=sycl:spirv64-unknown-unknown=--jit-linker-options=-from-jit-link \
// RUN:   2>&1 | FileCheck %s --check-prefix=JIT-OPTS
// JIT-OPTS-NOT: library-compilation
// JIT-OPTS: link-opts: -from-jit-link
// JIT-OPTS-NOT: library-compilation

/// ocloc needs the bfloat16 conversions linked in: the native library if every
/// Intel GPU supports them, otherwise the fallback. For SPIR-V, the SYCL
/// runtime picks one, so --device-lib-dir is passed instead.
// RUN: rm -rf %t-libs && mkdir -p %t-libs
// RUN: touch %t-libs/libsycl-native-bfloat16.bc %t-libs/libsycl-fallback-bfloat16.bc
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe-pvc --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-pvc.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-pvc.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-NATIVE
// BF16-NATIVE: llvm-link" --only-needed {{.*}}libsycl-native-bfloat16.bc
// BF16-NATIVE: ocloc{{.*}} -device pvc{{ }}
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-pvc.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs --sycl-no-offloadlib 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-NO-OFFLOADLIB \
// RUN:       --implicit-check-not=bfloat16.bc
// BF16-NO-OFFLOADLIB: ocloc{{.*}} -device pvc{{ }}
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe_12.60.7 --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-pvc-numeric.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-pvc-numeric.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-NATIVE-NUMERIC
// BF16-NATIVE-NUMERIC: llvm-link" --only-needed {{.*}}libsycl-native-bfloat16.bc
// BF16-NATIVE-NUMERIC: ocloc{{.*}} -device 12.60.7{{ }}

/// llvm-spirv enables the bfloat16 extensions only if every Intel GPU for the
/// IGCA target supports them, also for a numeric device name.
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe-cri --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-cri.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-cri.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPV-BF16
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe_35.11.0 --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code -c -o %t-cri-numeric.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-cri-numeric.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPV-BF16
// SPV-BF16: llvm-spirv{{.*}},+SPV_KHR_bfloat16,+SPV_INTEL_16bit_atomics
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-pvc.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SPV-NO-BF16
// SPV-NO-BF16: llvm-spirv
// SPV-NO-BF16-NOT: SPV_KHR_bfloat16
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-aot.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-FALLBACK
// BF16-FALLBACK: llvm-link" --only-needed {{.*}}libsycl-fallback-bfloat16.bc
// BF16-FALLBACK: ocloc{{.*}} -device mtl-u{{ }}

/// Both rules look at every Intel GPU in the code list. xe-cri supports the
/// bfloat16 extensions and native bfloat16, but xe-mtl-u supports neither, so
/// the image gets the fallback library and no extensions.
// RUN: %clang %s --target=x86_64-unknown-linux-gnu -fno-sycl-use-header \
// RUN:   -fsycl --offload-new-driver \
// RUN:   --offload-arch=xe-cri --no-offloadlib -fsycl-device-only \
// RUN:   -fno-sycl-instrument-device-code -o %t-cri-dev.bc
// RUN: llvm-offload-binary -o %t-mixed.out \
// RUN:   --image=file=%t-cri-dev.bc,triple=spirv64-unknown-unknown,arch=igca_60,kind=sycl,code=xe-cri,code=xe-mtl-u
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t-mixed.o \
// RUN:   -fembed-offload-object=%t-mixed.out -x c /dev/null
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-mixed.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-MIXED \
// RUN:       --implicit-check-not=SPV_KHR_bfloat16 \
// RUN:       --implicit-check-not=libsycl-native-bfloat16.bc
// BF16-MIXED: llvm-link" --only-needed {{.*}}libsycl-fallback-bfloat16.bc
// BF16-MIXED: llvm-spirv
// BF16-MIXED: ocloc{{.*}} -device cri,mtl-u{{ }}
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-jit.o --dry-run \
// RUN:   --sycl-device-library-location=%t-libs 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BF16-JIT --implicit-check-not=bfloat16.bc
// BF16-JIT: sycl-post-link" --device-lib-dir=

template <typename KernelName, typename KernelType>
__attribute__((sycl_kernel)) void kernel(const KernelType &F) {
  F();
}

void f() {
  kernel<class TestKernel>([]() {});
}

/// An Intel GPU given twice in the code list is passed to ocloc and named in
/// the -device error once.
// RUN: llvm-offload-binary -o %t-twice.out \
// RUN:   --image=file=%t-cri-dev.bc,triple=spirv64-unknown-unknown,arch=igca_60,kind=sycl,code=xe-cri,code=xe-cri
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t-twice.o \
// RUN:   -fembed-offload-object=%t-twice.out -x c /dev/null
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-twice.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TWICE
// TWICE: ocloc{{.*}} -device cri{{ }}
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-twice.o --dry-run \
// RUN:   --device-compiler=sycl:spirv64-unknown-unknown=--ocloc-options=-device=pvc \
// RUN:   2>&1 | FileCheck %s --check-prefix=TWICE-DEVICE
// TWICE-DEVICE: error: '-device' is not supported with '--offload-arch=xe-cri'{{$}}

/// PVC given by its name and by its device version number is passed to ocloc
/// once, by the first name.
// RUN: llvm-offload-binary -o %t-pvc-both.out \
// RUN:   --image=file=%t-cri-dev.bc,triple=spirv64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,code=xe_12.60.7
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t-pvc-both.o \
// RUN:   -fembed-offload-object=%t-pvc-both.out -x c /dev/null
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-pvc-both.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC-BOTH
// PVC-BOTH: ocloc{{.*}} -device pvc{{ }}

/// An Intel GPU that this build does not know is an error.
// RUN: llvm-offload-binary -o %t-unknown.out \
// RUN:   --image=file=%t-cri-dev.bc,triple=spirv64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u,code=xe-foo
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t-unknown.o \
// RUN:   -fembed-offload-object=%t-unknown.out -x c /dev/null
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-unknown.o --dry-run 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNKNOWN --implicit-check-not=ocloc
// UNKNOWN: error: unknown Intel GPU 'xe-foo' in '--code'{{$}}

/// The code list is only for an IGCA target. A spir64_gen image is compiled for
/// its arch, e.g. pvc, and keeps the SPIR-V also with --no-embed-virtual-arch.
// RUN: llvm-offload-binary -o %t-gen.out \
// RUN:   --image=file=%t-cri-dev.bc,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,code=xe-bmg-g21
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t-gen.o \
// RUN:   -fembed-offload-object=%t-gen.out -x c /dev/null
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t-gen.o --dry-run \
// RUN:   --no-embed-virtual-arch 2>&1 \
// RUN:   | FileCheck %s --check-prefix=GEN --implicit-check-not=-exclude_ir
// GEN: ocloc{{.*}} -device pvc{{ }}
