/// Check for list of commands for standalone clang-linker-wrapper run for sycl
// REQUIRES: system-linux, x86-registered-target
// REQUIRES: spirv-to-ir-wrapper, sycl-post-link
// -------
// Generate .o file as linker wrapper input.
// These objects are built in RDC mode on purpose: they carry the packaged
// device code that the clang-linker-wrapper runs below consume.
//
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64-unknown-unknown -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code -o %t.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=intel_gpu_pvc -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code -o %t_aot_gpu.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=intel_gpu_pvc,intel_gpu_dg2 -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code -o %t_aot_gpu_multi.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64_x86_64 -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code  -o %t_aot_cpu.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_50 -nocudalib -fno-sycl-libspirv -c --offload-new-driver -o %t_nvptx.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=amdgcn-amd-amdhsa -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx803 -fgpu-rdc -nogpulib -fno-sycl-libspirv -c --offload-new-driver -o %t_amdgcn.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=native_cpu -fno-sycl-libspirv -c --offload-new-driver -o %t_native_cpu.o
//
// Objects compiled with the old offloading model. Their SPIR device code is
// not linked with the default device libraries at compile time.
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64-unknown-unknown -c --no-offload-new-driver -o %t_jit_old.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spirv64-unknown-unknown -c --no-offload-new-driver -o %t_spirv_old.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=intel_gpu_pvc -c --no-offload-new-driver -o %t_pvc_old.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=intel_gpu_acm_g10 -c --no-offload-new-driver -o %t_acm_old.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64_x86_64 -c --no-offload-new-driver -o %t_cpu_old.o
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64_gen-unknown-unknown -c --no-offload-new-driver -o %t_gen_old.o
//
// Generate .bc file as SYCL device library file.
//
// RUN: touch %t.devicelib.bc

// A mixed target group (same triple and arch) needs separate kind-scoped
// arguments for SYCL post-link and the OpenMP clang backend. OpenMP drops the
// virtual architecture code by default and SYCL keeps it, which is no reason
// to warn.
// RUN: %clang -cc1 %s -triple x86_64-unknown-linux-gnu -emit-obj -o %t.openmp.o
// RUN: llvm-offload-binary -o %t.mixed.bin --image=file=%t.openmp.o,kind=openmp,triple=nvptx64-nvidia-cuda,arch=sm_50
// RUN: %clang -cc1 %s -triple x86_64-unknown-linux-gnu -emit-obj -o %t.mixed.o -fembed-offload-object=%t.mixed.bin
// RUN: clang-linker-wrapper --dry-run --linker-path=/usr/bin/ld -o /dev/null %t_nvptx.o %t.mixed.o --device-compiler=sycl:nvptx64=-gSYCL --device-compiler=openmp:nvptx64-nvidia-cuda=-gOMP 2>&1 | FileCheck -check-prefix=CHK-MIXED-KIND --implicit-check-not=warning: %s
// CHK-MIXED-KIND: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_50{{.*}} -gSYCL
// CHK-MIXED-KIND-NOT: -gOMP
// CHK-MIXED-KIND: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_50{{.*}} -gOMP
// CHK-MIXED-KIND-NOT: -gSYCL

// JIT image options must be explicitly mapped. Generic clang options,
// including -flto, must not be stored as runtime compiler/linker options.
// RUN: clang-linker-wrapper --device-compiler=spir64-unknown-unknown=-flto=full --device-linker=sycl:spir64-unknown-unknown=-clang-link-opt --device-compiler=sycl:spir64-unknown-unknown=--jit-compiler-options=-jit-compile1 --device-compiler=sycl:spir64-unknown-unknown=--jit-compiler-options=-jit-compile2 --device-linker=sycl:spir64-unknown-unknown=--jit-linker-options=-jit-link --device-compiler=sycl:spir64-unknown-unknown=--jit-linker-options=-wrong-kind --device-linker=sycl:spir64-unknown-unknown=--jit-compiler-options=-wrong-kind --device-compiler=sycl:spir64_gen-unknown-unknown=--jit-compiler-options=-wrong-triple --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | grep 'offload-wrapper:' | FileCheck -check-prefix=CHK-MAPPED-JIT %s
// CHK-MAPPED-JIT-NOT: -flto
// CHK-MAPPED-JIT-NOT: -clang-link-opt
// CHK-MAPPED-JIT-NOT: -wrong-kind
// CHK-MAPPED-JIT-NOT: -wrong-triple
// CHK-MAPPED-JIT: offload-wrapper: output: {{.*}}, input: {{.*}}, compile-opts: {{.*}}-jit-compile1 -jit-compile2, link-opts: -jit-link{{ *$}}
// CHK-MAPPED-JIT-NOT: -flto
// CHK-MAPPED-JIT-NOT: -clang-link-opt
// CHK-MAPPED-JIT-NOT: -wrong-kind
// CHK-MAPPED-JIT-NOT: -wrong-triple

// Colons in unscoped option values must not be parsed as offload kinds.
// RUN: clang-linker-wrapper --device-compiler=spir64=--jit-compiler-options=-foo:bar --device-compiler=spir64=-plain:x --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-COLON-JIT %s
// CHK-COLON-JIT: offload-wrapper: {{.*}}compile-opts: {{.*}}-foo:bar, link-opts:

// Unscoped CUDA/ROCm paths reach SYCL SPIR targets too. They are ignored
// and do not become JIT options.
// RUN: clang-linker-wrapper --device-compiler=--cuda-path=/tmp/cuda --device-compiler=--rocm-path=/tmp/rocm --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-OTHER-TOOLCHAIN %s
// CHK-OTHER-TOOLCHAIN: offload-wrapper: output:
// CHK-OTHER-TOOLCHAIN-NOT: --cuda-path=
// CHK-OTHER-TOOLCHAIN-NOT: --rocm-path=

// Explicitly scoped sycl-post-link options reach sycl-post-link.
// RUN: clang-linker-wrapper --sycl-post-link-options=sycl:spir64-unknown-unknown=-split=kernel --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-POST-LINK-SPLIT %s
// CHK-POST-LINK-SPLIT: sycl-post-link{{.*}} -split=kernel


// Basic SYCL test.
//
// RUN: clang-linker-wrapper --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS %s
// CHK-CMDS: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-CMDS-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-CMDS-NEXT: llvm-spirv{{.*}} LLVM_SPIRV_OPTIONS -o {{.*}}
// CHK-CMDS-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: {{.*}}
// CHK-CMDS-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]] [[WRAPPEROUT]].bc
// CHK-CMDS-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT]] HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

// Check sycl-module-split-mode command line option.
// This option uses SYCLPostLink library instead of sycl-post-link tool.
// RUN: clang-linker-wrapper -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPLIT-CMDS %s
// CHK-SPLIT-CMDS: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-SPLIT-CMDS-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-SPLIT-CMDS-NEXT: sycl-post-link-library: input: [[FIRSTLLVMLINKOUT]].bc, output: [[SYCLMODULESPLITOUT:.*]].bc, {{.*}} SplitMode: auto
// CHK-SPLIT-CMDS-NEXT: llvm-spirv{{.*}} -o [[SPIRVOUT:.*]].spv [[SYCLMODULESPLITOUT]].bc
// LLVM-SPIRV is not called in dry-run
// CHK-SPLIT-CMDS-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: [[SPIRVOUT]].spv
// CHK-SPLIT-CMDS-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]] [[WRAPPEROUT]].bc
// CHK-SPLIT-CMDS-NEXT: "{{.*}}/ld" -o /dev/null [[LLCOUT]] {{.*}}.o

// Check errors with -[no-]use-sycl-post-link-tool.
// RUN: not clang-linker-wrapper -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-TOOL-ERROR %s
// CHK-SYCL-POST-LINK-TOOL-ERROR: error: -sycl-module-split-mode should be used with the -no-use-sycl-post-link-tool command line option.

// RUN: not clang-linker-wrapper -use-sycl-post-link-tool -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-TOOL-ERROR2 %s
// CHK-SYCL-POST-LINK-TOOL-ERROR2: error: -use-sycl-post-link-tool and -no-use-sycl-post-link-tool options can't be used together.

// Check sycl_add_default_spec_consts_image command line option.
// RUN: clang-linker-wrapper %t_aot_gpu.o -sycl-add-default-spec-consts-image -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-TRUE %s

// RUN: clang-linker-wrapper %t_aot_cpu.o -sycl-add-default-spec-consts-image -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-TRUE %s

// RUN: clang-linker-wrapper %t_nvptx.o -sycl-add-default-spec-consts-image -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-TRUE %s

// CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-TRUE: sycl-post-link-library:{{.*}} GenerateModuleWithDefaultSpecConstValues: true

// Check cases when generation of module with default spec constants is not enabled.
// Target spir64-unknown-unknown doesn't enable generating of module with default spec constant values
// because this is JIT case for which there is no sense to generate module.
// RUN: clang-linker-wrapper -sycl-add-default-spec-consts-image -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-FALSE %s
// RUN: clang-linker-wrapper -no-sycl-add-default-spec-consts-image -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-FALSE %s

// CHK-SYCL-ADD-DEFAULT-SPEC-CONSTS-IMAGE-FALSE: sycl-post-link-library:{{.*}} GenerateModuleWithDefaultSpecConstValues: false

// Check specialization constants mode enabling depending on the target.
// RUN: clang-linker-wrapper %t_aot_gpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-EMULATION %s
// RUN: clang-linker-wrapper %t_aot_cpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-EMULATION %s
// RUN: clang-linker-wrapper %t_nvptx.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-EMULATION %s
// RUN: clang-linker-wrapper %t_amdgcn.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-EMULATION %s
// RUN: clang-linker-wrapper %t_native_cpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-EMULATION %s

// CHK-SPEC-CONST-MODE-EMULATION: sycl-post-link-library:{{.*}} SpecializationConstantMode: emulation

// Check how --sycl-suppress-undefined-func-warnings maps to
// PostLinkSettings.SuppressUndefinedFuncWarnings for the in-process library
// path.
// RUN: clang-linker-wrapper --sycl-suppress-undefined-func-warnings -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SUPPRESS-UNDEF-TRUE %s
// RUN: clang-linker-wrapper -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SUPPRESS-UNDEF-FALSE %s

// CHK-SUPPRESS-UNDEF-TRUE: sycl-post-link-library:{{.*}} SuppressUndefinedFuncWarnings: true
// CHK-SUPPRESS-UNDEF-TRUE-SAME: esimd.SuppressUndefinedFuncWarnings: true
// CHK-SUPPRESS-UNDEF-FALSE: sycl-post-link-library:{{.*}} SuppressUndefinedFuncWarnings: false
// CHK-SUPPRESS-UNDEF-FALSE-SAME: esimd.SuppressUndefinedFuncWarnings: false

// Check how clang-linker-wrapper constructs the settings for SYCLPostLink step for
// the following fsycl-targets: intel_gpu_pvc, spir64_x86_64, nvptx64-nvidia-cuda, amdgcn-amd-amdhsa, native_cpu.

// RUN: clang-linker-wrapper %t_aot_gpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-SETTINGS-INTEL-GPU %s
// CHK-SYCL-POST-LINK-SETTINGS-INTEL-GPU: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: emulation, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: true, EmitParamInfo: true, EmitProgramMetadata: false, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: true, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

// RUN: clang-linker-wrapper %t_aot_cpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-SETTINGS-INTEL-CPU %s
// CHK-SYCL-POST-LINK-SETTINGS-INTEL-CPU: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: emulation, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: true, EmitParamInfo: true, EmitProgramMetadata: false, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: true, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

// RUN: clang-linker-wrapper %t_nvptx.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-SETTINGS-NVPTX %s
// CHK-SYCL-POST-LINK-SETTINGS-NVPTX: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: emulation, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: false, EmitParamInfo: true, EmitProgramMetadata: true, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: false, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

// RUN: clang-linker-wrapper %t_amdgcn.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-SETTINGS-AMDGCN %s
// CHK-SYCL-POST-LINK-SETTINGS-AMDGCN: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: emulation, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: false, EmitParamInfo: false, EmitProgramMetadata: true, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: false, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

// RUN: clang-linker-wrapper %t_native_cpu.o -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null --dry-run 2>&1 | FileCheck -check-prefix=CHK-SYCL-POST-LINK-SETTINGS-NATIVE-CPU %s
// CHK-SYCL-POST-LINK-SETTINGS-NATIVE-CPU: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: emulation, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: true, EmitParamInfo: true, EmitProgramMetadata: true, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: false, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

// RUN: clang-linker-wrapper -no-use-sycl-post-link-tool -sycl-module-split-mode=auto --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SPEC-CONST-MODE-NATIVE %s
// CHK-SPEC-CONST-MODE-NATIVE: sycl-post-link-library:{{.*}} SplitMode: auto, SpecializationConstantMode: native, GenerateModuleWithDefaultSpecConstValues: false, EmitOnlyKernelsAsEntryPoints: true, EmitParamInfo: true, EmitProgramMetadata: false, EmitKernelNames: false, EmitExportedSymbols: true, EmitImportedSymbols: true, SuppressUndefinedFuncWarnings: false, esimd.split_mode: auto, esimd.EmitOnlyKernelsAsEntryPoints: false, esimd.AllowDeviceImageDependencies: false, esimd.SuppressUndefinedFuncWarnings: false, esimd.LowerESIMD: true, esimd.SplitESIMD: true, esimd.OptLevel: 0, esimd.ForceDisableESIMDOpt: false

/// check for PIC for device wrap compilation when using -shared
// RUN: clang-linker-wrapper --linker-path=/usr/bin/ld -shared -o /dev/null %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-SHARED %s
// CHK-SHARED: clang{{.*}} -fPIC

/// Check for list of commands for standalone clang-linker-wrapper run for sycl (AOT for Intel GPU)
//
// Run clang-linker-wrapper test (with and without -sycl-embed-ir). -sycl-embed-ir should have no effect for Intel targets.
//
// RUN: clang-linker-wrapper --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-GEN %s
// RUN: clang-linker-wrapper -sycl-embed-ir --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-GEN %s
// CHK-CMDS-AOT-GEN: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-GEN-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-GEN-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// Check that target specified by -fsycl-targets is passed to sycl-post-link for filtering.
// CHK-CMDS-AOT-GEN-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o intel_gpu_pvc,[[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-CMDS-AOT-GEN-NEXT: llvm-spirv{{.*}} LLVM_SPIRV_OPTIONS -o {{.*}}
// CHK-CMDS-AOT-GEN-NEXT: ocloc{{.*}} -output_no_suffix -spirv_input -device pvc{{.*}} -output {{.*}} -file {{.*}}
// CHK-CMDS-AOT-GEN-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: {{.*}}, compile-opts: , link-opts:
// CHK-CMDS-AOT-GEN-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]].o [[WRAPPEROUT]].bc
// CHK-CMDS-AOT-GEN-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT]].o HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

// Check that mapped "-device pvc" tokens in separate --device-linker=
// occurrences are detected and forwarded to ocloc.
// RUN: clang-linker-wrapper --device-linker=spir64_gen-unknown-unknown=--ocloc-options=-device --device-linker=spir64_gen-unknown-unknown=--ocloc-options=pvc --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-NO-CMDS-AOT-GEN-LINKERARG %s
// Check that the device supplied via '--device-linker=' is correctly detected.
// This prevents the target from being redundantly passed to sycl-post-link
// for filtering, which would add an 'intel_gpu_pvc,' prefix to the -o argument.
// CHK-NO-CMDS-AOT-GEN-LINKERARG: sycl-post-link"{{.*}} -o {{[^,]*}}.table {{.*}}.bc
// CHK-NO-CMDS-AOT-GEN-LINKERARG: ocloc{{.*}} -device pvc -output

// Both wrapper options accept explicitly mapped AOT tokens, though the
// driver emits --device-linker= for both backend and linker options.
// RUN: clang-linker-wrapper --device-compiler=sycl:spir64_gen-unknown-unknown=--ocloc-options=-from-compiler --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-from-linker --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-AOT-BOTH %s
// CHK-AOT-BOTH: ocloc{{.*}} -from-compiler -from-linker -output

// Only mapped options reach ocloc. Unmapped clang flags (including LTO),
// options for the other AOT tool, and options for another triple are ignored.
// Each mapped value remains a distinct argv entry, even with embedded spaces.
// RUN: clang-linker-wrapper --device-compiler=spir64_gen-unknown-unknown=-flto=full --device-linker=spir64_gen-unknown-unknown=-bad-link-opt --device-linker=spir64_gen-unknown-unknown=--opencl-aot-options=-wrong-tool --device-linker=spir64_x86_64-unknown-unknown=--ocloc-options=-wrong-triple --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-first --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-second --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options='-options=two words' --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o --dry-run 2>&1 | grep ' -output_no_suffix ' | FileCheck -check-prefix=CHK-MAPPED-GPU %s
// CHK-MAPPED-GPU-NOT: -flto
// CHK-MAPPED-GPU-NOT: -bad-link-opt
// CHK-MAPPED-GPU-NOT: -wrong-tool
// CHK-MAPPED-GPU-NOT: -wrong-triple
// CHK-MAPPED-GPU: ocloc{{.*}} -first -second -options=two words -output
// CHK-MAPPED-GPU-NOT: -flto
// CHK-MAPPED-GPU-NOT: -bad-link-opt
// CHK-MAPPED-GPU-NOT: -wrong-tool
// CHK-MAPPED-GPU-NOT: -wrong-triple

// RUN: clang-linker-wrapper --device-compiler=spir64_x86_64-unknown-unknown=-flto=thin --device-linker=spir64_x86_64-unknown-unknown=--ocloc-options=-wrong-tool --device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=--bo=-g --device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=-cpu-opt --linker-path=/usr/bin/ld -o /dev/null %t_aot_cpu.o --dry-run 2>&1 | grep ' --device=cpu ' | FileCheck -check-prefix=CHK-MAPPED-CPU %s
// CHK-MAPPED-CPU-NOT: -flto
// CHK-MAPPED-CPU-NOT: -wrong-tool
// CHK-MAPPED-CPU: opencl-aot{{.*}} --device=cpu --bo=-cl-uniform-work-group-size --bo=-g -cpu-opt -o
// CHK-MAPPED-CPU-NOT: -flto
// CHK-MAPPED-CPU-NOT: -wrong-tool

// Check that --ocloc-path= provides the location of the ocloc tool.
// RUN: clang-linker-wrapper --ocloc-path=/my/ocloc/dir --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-OCLOC-PATH %s
// CHK-OCLOC-PATH: "/my/ocloc/dir{{[/\\]+}}ocloc" -output_no_suffix
// Check that --ocloc-path= is not forwarded on to the host linker.
// CHK-OCLOC-PATH-NOT: ld{{.*}} --ocloc-path=

// Check the diagnostic emitted when ocloc cannot be found in the given
// directory.
// RUN: not clang-linker-wrapper --ocloc-path=%t.no-ocloc-here --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o 2>&1 | FileCheck -check-prefix=CHK-OCLOC-PATH-ERR %s
// CHK-OCLOC-PATH-ERR: unable to find 'ocloc' in '{{.*}}no-ocloc-here'

// Check that an empty --ocloc-path= is rejected.
// RUN: not clang-linker-wrapper --ocloc-path= --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-OCLOC-PATH-NOARG %s
// CHK-OCLOC-PATH-NOARG: no directory given for '--ocloc-path='

// /<arch> qualifier routes each value to that arch's ocloc call.
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=intel_gpu_skl -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code -o %t_aot_skl.o
// RUN: clang-linker-wrapper \
// RUN:   --device-compiler=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-extraopt_pvc \
// RUN:   --device-compiler=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-extraopt_skl \
// RUN:   --linker-path=/usr/bin/ld -o /dev/null %t_aot_gpu.o %t_aot_skl.o --dry-run 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-PER-ARCH-DC %s
// CHK-PER-ARCH-DC-DAG: sycl-post-link{{.*}} -o intel_gpu_pvc,{{.*}}.table
// CHK-PER-ARCH-DC-DAG: ocloc{{.*}} -device pvc{{.*}}-extraopt_pvc -output
// CHK-PER-ARCH-DC-DAG: sycl-post-link{{.*}} -o intel_gpu_skl,{{.*}}.table
// CHK-PER-ARCH-DC-DAG: ocloc{{.*}} -device skl{{.*}}-extraopt_skl -output

/// Check for list of commands for standalone clang-linker-wrapper run for sycl (AOT for Intel CPU)
//
// Run clang-linker-wrapper test
//
// RUN: clang-linker-wrapper --bitcode-library=spir64_x86_64-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_aot_cpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-CPU %s
// CHK-CMDS-AOT-CPU: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-CPU-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-CPU-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-CPU-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-CMDS-AOT-CPU-NEXT: llvm-spirv{{.*}} LLVM_SPIRV_OPTIONS -o {{.*}}
// CHK-CMDS-AOT-CPU-NEXT: opencl-aot{{.*}} --device=cpu --bo=-cl-uniform-work-group-size -o {{.*}}
// CHK-CMDS-AOT-CPU-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: {{.*}}
// CHK-CMDS-AOT-CPU-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]].o [[WRAPPEROUT]].bc
// CHK-CMDS-AOT-CPU-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT]].o HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

/// Check for list of commands for standalone clang-linker-wrapper run for sycl (AOT for NVPTX)
//
// Run clang-linker-wrapper test
//
// RUN: clang-linker-wrapper --bitcode-library=nvptx64-nvidia-cuda=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_nvptx.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-NV %s
// CHK-CMDS-AOT-NV: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-NV-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-NV-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-NV-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-CMDS-AOT-NV-NEXT: clang{{.*}} -o [[CLANGOUT:.*]] -dumpdir /dev/null.nvptx64.sm_50.img. --target=nvptx64-nvidia-cuda -march={{.*}}
// CHK-CMDS-AOT-NV-NEXT: ptxas{{.*}} --output-file [[PTXASOUT:.*]] [[CLANGOUT]]
// CHK-CMDS-AOT-NV-NEXT: fatbinary{{.*}} --create [[FATBINOUT:.*]] --image3=kind=ptx,sm=50,file=[[CLANGOUT]] --image3=kind=elf,sm=50,file=[[PTXASOUT]]
// CHK-CMDS-AOT-NV-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: [[FATBINOUT]]
// CHK-CMDS-AOT-NV-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]] [[WRAPPEROUT]]
// CHK-CMDS-AOT-NV-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT]] HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

/// Check for list of commands for standalone clang-linker-wrapper run for sycl (AOT for AMD)
//
// Run clang-linker-wrapper test
//
// RUN: clang-linker-wrapper -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_amdgcn.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-AMD %s
// CHK-CMDS-AOT-AMD: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-AMD-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-AMD-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[FIRSTLLVMLINKOUT]].bc
// CHK-CMDS-AOT-AMD-NEXT: clang{{.*}} -o [[CLANGOUT:.*]] -dumpdir /dev/null.amdgpu8.03.gfx803.img. --target=amdgpu8.03-amd-amdhsa -mcpu={{.*}}
// CHK-CMDS-AOT-AMD-NEXT: clang-offload-bundler{{.*}} -input=[[CLANGOUT]] -output=[[BUNDLEROUT:.*]]
// CHK-CMDS-AOT-AMD-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: [[BUNDLEROUT]]
// CHK-CMDS-AOT-AMD-NEXT: clang{{.*}} -c -o [[LLCOUT:.*]] [[WRAPPEROUT]]
// CHK-CMDS-AOT-AMD-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT]] HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

/// Check for -sycl-embed-ir for standalone clang-linker-wrapper run for sycl (NVPTX)
// -------
//
// Run clang-linker-wrapper test
//
// RUN: clang-linker-wrapper --bitcode-library=nvptx64-nvidia-cuda=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS -sycl-embed-ir --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_nvptx.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-NV-EMBED-IR %s
// CHK-CMDS-AOT-NV-EMBED-IR: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: offload-wrapper: output: [[WRAPPEROUT1:.*]].bc, input: {{.*}}.bc
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: clang{{.*}} -c -o [[LLCOUT1:.*]] [[WRAPPEROUT1]]
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: clang{{.*}} -o [[CLANGOUT:.*]] -dumpdir /dev/null.nvptx64.sm_50.img. --target=nvptx64-nvidia-cuda -march={{.*}}
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: ptxas{{.*}} --output-file [[PTXASOUT:.*]] [[CLANGOUT]]
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: fatbinary{{.*}} --create [[FATBINOUT:.*]] --image3=kind=ptx,sm=50,file=[[CLANGOUT]] --image3=kind=elf,sm=50,file=[[PTXASOUT]]
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: [[FATBINOUT]]
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: clang{{.*}} -c -o [[LLCOUT2:.*]] [[WRAPPEROUT]]
// CHK-CMDS-AOT-NV-EMBED-IR-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT1]] [[LLCOUT2]] HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

/// Check for -sycl-embed-ir for standalone clang-linker-wrapper run for sycl (AMD)
// -------
//
// Run clang-linker-wrapper test
//
// RUN: clang-linker-wrapper -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS -sycl-embed-ir --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t_amdgcn.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-AOT-AMD-EMBED-IR %s
// CHK-CMDS-AOT-AMD-EMBED-IR: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[FIRSTLLVMLINKOUT]].bc
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: offload-wrapper: output: [[WRAPPEROUT1:.*]].bc, input: {{.*}}.bc
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: clang{{.*}} -c -o [[LLCOUT1:.*]] [[WRAPPEROUT1]]
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: clang{{.*}} -o [[CLANGOUT:.*]] -dumpdir /dev/null.amdgpu8.03.gfx803.img. --target=amdgpu8.03-amd-amdhsa -mcpu={{.*}}
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: clang-offload-bundler{{.*}} -input=[[CLANGOUT]] -output=[[BUNDLEROUT:.*]]
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: offload-wrapper: output: [[WRAPPEROUT2:.*]].bc, input: [[BUNDLEROUT]]
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: clang{{.*}} -c -o [[LLCOUT2:.*]] [[WRAPPEROUT2]]
// CHK-CMDS-AOT-AMD-EMBED-IR-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[LLCOUT1]] [[LLCOUT2]] HOST_LIB_PATH HOST_STAT_LIB {{.*}}.o

/// Check for --device-lib-dir options for sycl-post-link.
//
// RUN: clang-linker-wrapper -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t.o --bitcode-library=spir64-unknown-unknown=%S/Inputs/SYCL/lib/libsycl-crt.bc -sycl-device-library-location=%S/Inputs/SYCL/lib --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-DEVICE-LIB-DIR %s
// CHK-CMDS-DEVICE-LIB-DIR: spirv-to-ir-wrapper{{.*}} --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-DEVICE-LIB-DIR-NEXT: llvm-link{{.*}} --suppress-warnings
// CHK-CMDS-DEVICE-LIB-DIR-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings
// CHK-CMDS-DEVICE-LIB-DIR-NEXT: sycl-post-link"{{.*}} --device-lib-dir={{.*}}/Inputs/SYCL/lib {{.*}} SYCL_POST_LINK_OPTIONS {{.*}}

/// SPIR device code compiled with the old offloading model is linked with the
/// default SYCL device libraries by clang-linker-wrapper, which selects them
/// like the driver does with the new offloading model.
// RUN: rm -rf %t.libdir %t.libcdir %t.rtdir %t.emptydir
// RUN: mkdir -p %t.libdir %t.libcdir %t.rtdir %t.emptydir
// RUN: touch %t.libdir/libsycl-crt.bc %t.libdir/libsycl-cmath.bc %t.libdir/libsycl-msvc-math.bc %t.libdir/libsycl-imf.bc
// RUN: touch %t.libdir/libsycl-itt-user-wrappers.bc %t.libdir/libsycl-itt-compiler-wrappers.bc %t.libdir/libsycl-itt-stubs.bc
// RUN: touch %t.libdir/libsycl-native-bfloat16.bc %t.libdir/libsycl-fallback-bfloat16.bc
// RUN: touch %t.libdir/libsycl-asan.bc %t.libdir/libsycl-asan-cpu.bc %t.libdir/libsycl-asan-dg2.bc %t.libdir/libsycl-asan-pvc.bc
// RUN: touch %t.libcdir/libc.bc %t.rtdir/libclang_rt.builtins.bc
// DEFINE: %{old-model-link} = clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o /dev/null --dry-run -sycl-device-library-location=%t.libdir -sycl-libc-dir=%t.libcdir -sycl-compiler-rt-dir=%t.rtdir

/// JIT: the bfloat16 library is selected at runtime.
// RUN: %{old-model-link} %t_jit_old.o 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-JIT
// CHK-OLD-JIT: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_jit_old.o --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-JIT-ASAN
// CHK-OLD-JIT-ASAN: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-asan.bc [[C]]/libc.bc -o

/// The compiler-rt builtins are linked for spirv64 only.
// RUN: %{old-model-link} %t_spirv_old.o 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-SPIRV
// CHK-OLD-SPIRV: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[C]]/libc.bc [[RT]]/libclang_rt.builtins.bc -o

/// --sycl-no-offloadlib keeps the ITT and sanitizer libraries only.
// RUN: %{old-model-link} %t_jit_old.o --sycl-no-offloadlib --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-NO-OFFLOADLIB
// CHK-OLD-NO-OFFLOADLIB: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-asan.bc -o
// RUN: %{old-model-link} %t_jit_old.o --sycl-no-instrument-device-code 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-NO-ITT
// CHK-OLD-NO-ITT: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_jit_old.o --sycl-no-offloadlib --sycl-no-instrument-device-code 2>&1 | FileCheck %s --check-prefix=CHK-OLD-NONE
// CHK-OLD-NONE-NOT: --only-needed

/// Device sanitizer libraries are not provided on Windows.
// RUN: %{old-model-link} %t_jit_old.o --sycl-is-windows-msvc-env --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-MSVC
// CHK-OLD-MSVC: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-msvc-math.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[C]]/libc.bc -o

/// AOT for a device named by -fsycl-targets=intel_gpu_*.
// RUN: %{old-model-link} %t_pvc_old.o --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-PVC
// CHK-OLD-PVC: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[L]]/libsycl-asan-pvc.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_acm_old.o --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-ACM
// CHK-OLD-ACM: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[L]]/libsycl-asan-dg2.bc [[C]]/libc.bc -o

/// AOT for CPU.
// RUN: %{old-model-link} %t_cpu_old.o --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-CPU
// CHK-OLD-CPU: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-fallback-bfloat16.bc [[L]]/libsycl-asan-cpu.bc [[C]]/libc.bc -o

/// AOT for spir64_gen: the devices come from the ocloc -device option, if any.
/// A device list needs native bfloat16 support in every device and selects the
/// generic sanitizer library.
// RUN: %{old-model-link} %t_gen_old.o --sycl-device-sanitizer=address 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-GEN
// CHK-OLD-GEN: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-fallback-bfloat16.bc [[L]]/libsycl-asan.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_gen_old.o --sycl-device-sanitizer=address --device-linker=spir64_gen-unknown-unknown=--ocloc-options=-device --device-linker=spir64_gen-unknown-unknown=--ocloc-options=pvc 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-GEN-PVC
// CHK-OLD-GEN-PVC: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[L]]/libsycl-asan-pvc.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_gen_old.o --sycl-device-sanitizer=address --device-linker=spir64_gen-unknown-unknown=--ocloc-options=-device --device-linker=spir64_gen-unknown-unknown=--ocloc-options=dg2 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-GEN-DG2
// CHK-OLD-GEN-DG2: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[L]]/libsycl-asan-dg2.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_gen_old.o --sycl-device-sanitizer=address --device-linker=spir64_gen-unknown-unknown=--ocloc-options=-device --device-linker=spir64_gen-unknown-unknown=--ocloc-options=pvc,bmg_g21 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-GEN-LIST
// CHK-OLD-GEN-LIST: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[L]]/libsycl-asan.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_gen_old.o --sycl-device-sanitizer=address --device-linker=spir64_gen-unknown-unknown=--ocloc-options=-device --device-linker=spir64_gen-unknown-unknown=--ocloc-options=pvc,skl 2>&1 | FileCheck %s -DL=%t.libdir -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-GEN-MIXED
// CHK-OLD-GEN-MIXED: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-fallback-bfloat16.bc [[L]]/libsycl-asan.bc [[C]]/libc.bc -o

/// Old and new offloading model objects for the same target link together.
/// Their device code is linked separately, and only the old model one with the
/// default libraries.
// RUN: %{old-model-link} %t.o %t_jit_old.o > %t.old-new-jit.txt 2>&1
// RUN: FileCheck %s -DL=%t.libdir -DC=%t.libcdir --check-prefix=CHK-OLD-AND-NEW-JIT --input-file=%t.old-new-jit.txt
// RUN: grep -e "--only-needed" %t.old-new-jit.txt | count 1
// RUN: grep "offload-wrapper:" %t.old-new-jit.txt | count 2
// CHK-OLD-AND-NEW-JIT-NOT: error:
// CHK-OLD-AND-NEW-JIT: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[C]]/libc.bc -o
// RUN: %{old-model-link} %t_aot_gpu.o %t_pvc_old.o > %t.old-new-pvc.txt 2>&1
// RUN: FileCheck %s -DL=%t.libdir -DC=%t.libcdir --check-prefix=CHK-OLD-AND-NEW-PVC --input-file=%t.old-new-pvc.txt
// RUN: grep -e "--only-needed" %t.old-new-pvc.txt | count 1
// RUN: grep "offload-wrapper:" %t.old-new-pvc.txt | count 2
// CHK-OLD-AND-NEW-PVC-NOT: error:
// CHK-OLD-AND-NEW-PVC: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[L]]/libsycl-crt.bc [[L]]/libsycl-cmath.bc [[L]]/libsycl-imf.bc [[L]]/libsycl-itt-user-wrappers.bc [[L]]/libsycl-itt-compiler-wrappers.bc [[L]]/libsycl-itt-stubs.bc [[L]]/libsycl-native-bfloat16.bc [[C]]/libc.bc -o

/// Libraries that are not found are reported once, also with --no-sycl-rdc.
// RUN: %{old-model-link} %t_jit_old.o -sycl-device-library-location=%t.emptydir 2>&1 | FileCheck %s -DC=%t.libcdir -DRT=%t.rtdir --check-prefix=CHK-OLD-MISSING
// CHK-OLD-MISSING: warning: SYCL device libraries not found for spir64-unknown-unknown: libsycl-crt.bc, libsycl-cmath.bc, libsycl-imf.bc, libsycl-itt-user-wrappers.bc, libsycl-itt-compiler-wrappers.bc, libsycl-itt-stubs.bc; device code may have undefined functions
// CHK-OLD-MISSING: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} [[C]]/libc.bc -o
// RUN: cp %t_jit_old.o %t_jit_old2.o
// RUN: %{old-model-link} --no-sycl-rdc %t_jit_old.o %t_jit_old2.o -sycl-device-library-location=%t.emptydir 2>&1 | grep "SYCL device libraries not found" | count 1

/// Check for libsycl-nativecpu_utils.bc getting linked in for Native CPU.
//
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu -sycl-device-library-location=%S/Inputs/native_cpu --sycl-post-link-options=SYCL_POST_LINK_OPTIONS --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null %t_native_cpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-CMDS-NATIVE-CPU %s
// CHK-CMDS-NATIVE-CPU: spirv-to-ir-wrapper{{.*}} --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-CMDS-NATIVE-CPU-NEXT: llvm-link{{.*}} --suppress-warnings
// CHK-CMDS-NATIVE-CPU-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS
// CHK-CMDS-NATIVE-CPU-NEXT: clang{{.*}} --no-default-config -o [[OUT1:.*\.img]] -dumpdir /dev/null.native_cpu..img. --target=x86_64-unknown-linux-gnu -Wno-override-module -mllvm -sycl-native-cpu-backend -c {{.*}} -Xclang -mlink-bitcode-file -Xclang {{.*}}libsycl-nativecpu_utils.bc
// CHK-CMDS-NATIVE-CPU-NEXT:  offload-wrapper: output: [[OUT2:.*\.bc]], input: [[OUT1]]
// CHK-CMDS-NATIVE-CPU-NEXT: clang{{.*}} --target=x86_64-unknown-linux-gnu -c -o [[OUT3:.*\.o]] [[OUT2]]
// CHK-CMDS-NATIVE-CPU-NEXT: "{{.*}}/ld" -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null [[OUT1]] [[OUT3]] {{.*\.o}}

// Verify that host linker is not called when --sycl-device-link is passed to clang-linker-wrapper
// RUN: clang-linker-wrapper --sycl-device-link --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- HOST_LINKER_FLAGS -dynamic-linker HOST_DYN_LIB -o /dev/null HOST_LIB_PATH HOST_STAT_LIB %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-DEVLINK-CMDS %s
// CHK-DEVLINK-CMDS: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-DEVLINK-CMDS-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-DEVLINK-CMDS-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-DEVLINK-CMDS-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-DEVLINK-CMDS-NEXT: llvm-spirv{{.*}} LLVM_SPIRV_OPTIONS -o {{.*}}
// CHK-DEVLINK-CMDS-NEXT: offload-wrapper: output: [[WRAPPEROUT:.*]].bc, input: {{.*}}
// CHK-DEVLINK-CMDS-NEXT: clang{{.*}} -c -o [[CLANGOUT:.*]] [[WRAPPEROUT]].bc
// CHK-DEVLINK-CMDS-NEXT: "{{.*cp|copy}}" [[CLANGOUT]] /dev/null
// CHK-DEVLINK-CMDS-NOT: "{{.*}}/ld"

// Verify that --emit-fatbin-only writes a raw fatbin without generating
// wrapper bitcode, compiling it, or host linking.
// RUN: clang-linker-wrapper --emit-fatbin-only --no-sycl-rdc --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS -llvm-spirv-options=LLVM_SPIRV_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o %t.syclfb %t.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-FATBIN-ONLY %s
// CHK-FATBIN-ONLY-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-NOT: "{{.*}}clang"{{.*}} -c
// CHK-FATBIN-ONLY-NOT: "{{.*cp|copy}}"
// CHK-FATBIN-ONLY: llvm-spirv{{.*}} LLVM_SPIRV_OPTIONS -o {{.*}}
// CHK-FATBIN-ONLY-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-NOT: "{{.*}}clang"{{.*}} -c
// CHK-FATBIN-ONLY-NOT: "{{.*cp|copy}}"
// CHK-FATBIN-ONLY-NOT: "{{.*}}/ld"

// With several GPU architectures, all their images are packaged into a single
// fatbin without wrapping or host linking.
// RUN: clang-linker-wrapper --emit-fatbin-only --no-sycl-rdc --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o %t.multi.syclfb %t_aot_gpu_multi.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-FATBIN-ONLY-MULTI %s
// CHK-FATBIN-ONLY-MULTI-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-MULTI-DAG: ocloc{{.*}} -device pvc
// CHK-FATBIN-ONLY-MULTI-DAG: ocloc{{.*}} -device dg2
// CHK-FATBIN-ONLY-MULTI-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-MULTI-NOT: "{{.*cp|copy}}"
// CHK-FATBIN-ONLY-MULTI-NOT: "{{.*}}/ld"
// A fatbin can contain images for different SYCL target triples.
// RUN: clang-linker-wrapper --emit-fatbin-only --no-sycl-rdc --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o %t.mixed.syclfb %t_aot_gpu.o %t_aot_cpu.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-FATBIN-ONLY-MIXED %s
// CHK-FATBIN-ONLY-MIXED-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-MIXED-DAG: ocloc
// CHK-FATBIN-ONLY-MIXED-DAG: opencl-aot
// CHK-FATBIN-ONLY-MIXED-NOT: offload-wrapper:
// CHK-FATBIN-ONLY-MIXED-NOT: "{{.*}}/ld"
// A SYCL input without a target triple is diagnosed.
// RUN: %clang -cc1 -triple spir64-unknown-unknown -emit-llvm-bc -x c /dev/null -o %t_notriple.bc
// RUN: llvm-offload-binary -o %t_notriple.fat --image=file=%t_notriple.bc,kind=sycl,triple=
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj -x c /dev/null -o %t_notriple.o -fembed-offload-object=%t_notriple.fat
// RUN: not clang-linker-wrapper --emit-fatbin-only --no-sycl-rdc --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o %t.notriple.syclfb %t_notriple.o --dry-run 2>&1 | FileCheck -check-prefix=CHK-FATBIN-ONLY-NOTRIPLE %s
// CHK-FATBIN-ONLY-NOTRIPLE: error: can't compile a SYCL device code. target is unknown

// Verify list of commands when syclbin is used
// RUN: clang-linker-wrapper --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc -sycl-post-link-options=SYCL_POST_LINK_OPTIONS --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -o /dev/null %t.o --dry-run -syclbin=executable 2>&1 | FileCheck --check-prefix CHK-SYCLBIN-CMDS %s
// CHK-SYCLBIN-CMDS:      spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHK-SYCLBIN-CMDS-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc -o [[FIRSTLLVMLINKOUT:.*]].bc
// CHK-SYCLBIN-CMDS-NEXT: llvm-link{{.*}} --only-needed --suppress-warnings [[FIRSTLLVMLINKOUT]].bc {{.*}}.bc -o [[SECONDLLVMLINKOUT:.*]].bc
// CHK-SYCLBIN-CMDS-NEXT: sycl-post-link"{{.*}} SYCL_POST_LINK_OPTIONS -o [[SYCLPOSTLINKOUT:.*]].table [[SECONDLLVMLINKOUT]].bc
// CHK-SYCLBIN-CMDS-NEXT: llvm-spirv{{.*}} -o {{.*}}
// CHK-SYCLBIN-CMDS-NOT:  offload-wrapper: output
// CHK-SYCLBIN-CMDS-NOT:  clang
// CHK-SYCLBIN-CMDS-NEXT: "{{.*cp|copy}}" {{.*}}.syclbin /dev/null
// CHK-SYCLBIN-CMDS-NOT: "{{.*}}/ld"

// Check that clang-linker-wrapper errors out in case when it observes different compilation options encoded in images with the same triple and arch.
// This case tests the case of multi-step compilation.
// RUN: llvm-offload-binary -o %t.packaged_1.fat --image=file=%t.o,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=aaa,link-opts=bbb
// RUN: llvm-offload-binary -o %t.packaged_2.fat --image=file=%t.o,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=ccc,link-opts=ddd
//
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.embeded.o -fembed-offload-object=%t.packaged_1.fat -fembed-offload-object=%t.packaged_2.fat
//
// RUN: not clang-linker-wrapper -host-triple=x86_64-unknown-linux-gnu --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.embeded.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=COMPILE-LINK-OPTIONS-DO-NOT-MATCH

// COMPILE-LINK-OPTIONS-DO-NOT-MATCH: error: compile and link options passed to the backend of the target device compiler must be identical for device images of the same target. Mismatched options:
// COMPILE-LINK-OPTIONS-DO-NOT-MATCH-NEXT: Input[0]: compile_options: aaa, link_options: bbb
// COMPILE-LINK-OPTIONS-DO-NOT-MATCH-NEXT: Input[1]: compile_options: ccc, link_options: ddd

// Check that clang-linker-wrapper recognizes compile/link options and passes them
// over into offload wrapper and ocloc.
// RUN: llvm-offload-binary -o %t.packaged_jit.fat "--image=file=%t.o,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=aaa aaa,link-opts=bbb bbb"
// RUN: llvm-offload-binary -o %t.packaged_aot.fat "--image=file=%t.o,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=ccc ccc,link-opts=ddd ddd"
//
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.jit.o -fembed-offload-object=%t.packaged_jit.fat
// RUN: clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.jit.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-COMPILE-LINK-OPTS-JIT-WITH-ARGS
//
// CHECK-COMPILE-LINK-OPTS-JIT-WITH-ARGS: offload-wrapper: {{.*}} compile-opts: aaa aaa, link-opts: bbb bbb

// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.aot.o -fembed-offload-object=%t.packaged_aot.fat
// RUN: clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.aot.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-COMPILE-LINK-OPTS-AOT
//
// Check that in AOT case backend and linker options are passed to ocloc and
// are not passed to offload wrapper because SYCL runtime can't make any use of
// it in AOT case.
// CHECK-COMPILE-LINK-OPTS-AOT: ocloc{{.*}} -device pvc ccc ccc ddd ddd -output
// CHECK-COMPILE-LINK-OPTS-AOT: offload-wrapper: {{.*}} compile-opts: , link-opts:

// Check that several "-options" groups for ocloc (e.g. one from
// -Xsycl-target-backend and one implied by the driver) are merged into a
// single -options argument, and that top-level ocloc arguments from
// compile-opts and link-opts are not absorbed into the -options value.
// RUN: llvm-offload-binary -o %t.packaged_aot_ocloc_opts.fat "--image=file=%t.o,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-revision_id 3 -options -cl-fast-relaxed-math -options -cl-uniform-work-group-size,link-opts=-link-top-opt -options -link-opt"
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.aot_ocloc_opts.o -fembed-offload-object=%t.packaged_aot_ocloc_opts.fat
// RUN: clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.aot_ocloc_opts.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-OCLOC-MERGE-OPTS
// CHECK-OCLOC-MERGE-OPTS: ocloc{{.*}} -device pvc -revision_id 3 -link-top-opt -options -cl-fast-relaxed-math -cl-uniform-work-group-size -link-opt -output
//
// "-options" pairs passed as mapped CLI tokens are merged as well.
// RUN: clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-options \
// RUN:                      --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-cli-opt \
// RUN:                      --device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-cli-top-opt \
// RUN:                      %t.aot_ocloc_opts.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-OCLOC-MERGE-CLI-OPTS
// CHECK-OCLOC-MERGE-CLI-OPTS: ocloc{{.*}} -device pvc -revision_id 3 -link-top-opt -options -cl-fast-relaxed-math -cl-uniform-work-group-size -link-opt -cli-opt -cli-top-opt -output

// TODO: The following check is turned off because clang-linker-wrapper doesn't support
//       processing of different targets at the moment.
// rUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.jit_and_aot.o -fembed-offload-object=%t.packaged_jit.fat -fembed-offload-object=%t.packaged_aot.fat
// Check that clang-linker-wrapper processes compilation and linking options independently for each input target.
// rUN: clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// rUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// rUN:                      %t.jit_and_aot.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-COMPILE-LINK-OPTS-JIT-AND-AOT

// cHECK-COMPILE-LINK-OPTS-JIT-AND-AOT: offload-wrapper: {{.*}} compile-opts: aaa aaa, link-opts: bbb bbb
// cHECK-COMPILE-LINK-OPTS-JIT-AND-AOT: ocloc{{.*}} -device pvc ccc ccc ddd ddd
// cHECK-COMPILE-LINK-OPTS-JIT-AND-AOT: offload-wrapper: {{.*}} compile-opts: , link-opts:

// Check that missed triple in image causes an error.
// RUN: llvm-offload-binary -o %t.without_triple.fat --image=file=%t.o,triple=,arch=pvc,kind=sycl
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.without_triple.o -fembed-offload-object=%t.without_triple.fat
// RUN: not clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.without_triple.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-ERROR-WITH-NO-TRIPLE

// CHECK-ERROR-WITH-NO-TRIPLE: can't compile a SYCL device code. target is unknown

// Check that unsupported triple in image causes an error.
// RUN: llvm-offload-binary -o %t.wrong_triple.fat --image=file=%t.o,triple=x86_64,arch=pvc,kind=sycl
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.wrong_triple.o -fembed-offload-object=%t.wrong_triple.fat
// RUN: not clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.wrong_triple.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-ERROR-WITH-WRONG-TRIPLE

// CHECK-ERROR-WITH-WRONG-TRIPLE: SYCL compilation for x86_64 is not supported

// Check that unsupported spirv subarch in image causes an error.
// RUN: llvm-offload-binary -o %t.wrong_spirv_subarch.fat --image=file=%t.o,triple=spirv64v1.0,kind=sycl
// RUN: %clang -cc1 %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.wrong_spirv_subarch.o -fembed-offload-object=%t.wrong_spirv_subarch.fat
// RUN: not clang-linker-wrapper --verbose --dry-run -host-triple=x86_64-unknown-linux-gnu \
// RUN:                      --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:                      %t.wrong_spirv_subarch.o -o %t.out 2>&1 --linker-path=/usr/bin/ld | FileCheck %s --check-prefix=CHECK-ERROR-WITH-WRONG-SPIRV-SUBARCH

// CHECK-ERROR-WITH-WRONG-SPIRV-SUBARCH: SYCL device compilation is not supported for the target: spirv64v1.0

// Check -no-sycl-rdc
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=spir64-unknown-unknown -c --offload-new-driver --no-offloadlib -fno-sycl-instrument-device-code -o %t_rdc.o
//
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- -o /dev/null %t.o %t_rdc.o --dry-run 2>&1 | FileCheck -check-prefix=CHECK-RDC %s
// CHECK-RDC: spirv-to-ir-wrapper{{.*}} -o [[FIRSTLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHECK-RDC-NEXT: spirv-to-ir-wrapper{{.*}} -o [[SECONDLLVMLINKIN:.*]].bc --llvm-spirv-opts --spirv-preserve-auxdata --spirv-target-env=SPV-IR --spirv-builtin-format=global
// CHECK-RDC-NEXT: llvm-link{{.*}} --suppress-warnings [[FIRSTLLVMLINKIN]].bc [[SECONDLLVMLINKIN]].bc -o [[LLVMLINKOUT:.*]].bc
// CHECK-RDC-NEXT: sycl-post-link"{{.*}} -o [[SYCLPOSTLINKOUT:.*]].table [[LLVMLINKOUT]].bc

// RUN: clang-linker-wrapper -no-sycl-rdc --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld -- -o /dev/null %t.o %t_rdc.o --dry-run 2>&1 | FileCheck -check-prefix=CHECK-NO-RDC %s
// CHECK-NO-RDC-NOT: llvm-link
// CHECK-NO-RDC: llvm-spirv{{.*}} -o [[FIRST_SPIRV_OUTPUT:.*]].spv
// CHECK-NO-RDC: llvm-spirv{{.*}} -o [[SECOND_SPIRV_OUTPUT:.*]].spv
// CHECK-NO-RDC: offload-wrapper:{{.*}} input: [[FIRST_SPIRV_OUTPUT]].spv, {{.*}} input: [[SECOND_SPIRV_OUTPUT]].spv

// Check sycl-post-link defaults and forwarded options for JIT and SYCLBIN.
// RUN: clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   --sycl-post-link-options="-O2 -device-globals -O0" \
// RUN:   --linker-path=/usr/bin/ld %t.o -o /dev/null 2>&1 | FileCheck --check-prefix OPTIONS_POSTLINK_JIT_NEW %s
// OPTIONS_POSTLINK_JIT_NEW: sycl-post-link{{.*}} -spec-const=native -properties -emit-only-kernels-as-entry-points -emit-param-info -symbols -emit-exported-symbols -emit-imported-symbols -split-esimd -lower-esimd -O2 -device-globals -O0

// RUN: clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu \
// RUN:   -syclbin=executable --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   --sycl-post-link-options="-O2 -device-globals -O0" \
// RUN:   --linker-path=/usr/bin/ld %t.o -o /dev/null 2>&1 | FileCheck --check-prefix OPTIONS_POSTLINK_JIT_NEW_SYCLBIN %s
// OPTIONS_POSTLINK_JIT_NEW_SYCLBIN: sycl-post-link{{.*}} -spec-const=native -properties -emit-only-kernels-as-entry-points -emit-param-info -symbols -emit-kernel-names -emit-exported-symbols -emit-imported-symbols -split-esimd -lower-esimd -O2 -device-globals -O0

// Check that disabling these options omits the corresponding post-link flags.
// RUN: clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   -no-sycl-remove-unused-external-funcs \
// RUN:   --linker-path=/usr/bin/ld %t.o -o /dev/null 2>&1 | FileCheck --check-prefix OPTIONS_NO_EMIT_ONLY_KERNELS %s
// OPTIONS_NO_EMIT_ONLY_KERNELS: sycl-post-link{{.*}} -spec-const=native -properties -emit-param-info -symbols -emit-exported-symbols -emit-imported-symbols -split-esimd -lower-esimd

// RUN: clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   -no-sycl-device-code-split-esimd \
// RUN:   --linker-path=/usr/bin/ld %t.o -o /dev/null 2>&1 | FileCheck --check-prefix OPTIONS_NO_SPLIT_ESIMD %s
// OPTIONS_NO_SPLIT_ESIMD: sycl-post-link{{.*}} -spec-const=native -properties -emit-only-kernels-as-entry-points -emit-param-info -symbols -emit-exported-symbols -emit-imported-symbols -lower-esimd

// Check default specialization constants image generation for AOT.
// RUN: clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64_gen-unknown-unknown=%t.devicelib.bc \
// RUN:   -sycl-add-default-spec-consts-image \
// RUN:   --linker-path=/usr/bin/ld %t_aot_gpu.o -o /dev/null 2>&1 | FileCheck --check-prefix OPTIONS_DEFAULT_SPEC_CONSTS %s
// OPTIONS_DEFAULT_SPEC_CONSTS: sycl-post-link{{.*}} -spec-const=emulation -properties -emit-only-kernels-as-entry-points -emit-param-info -symbols -emit-exported-symbols -emit-imported-symbols -split-esimd -lower-esimd -generate-device-image-default-spec-consts

// Check that bitcode libraries for NVPTX and AMD are linked for the matching target.
// RUN: %clang -cc1 %s -triple nvptx64-nvidia-cuda -emit-llvm-bc -o %t.nvptx.devicelib.bc
// RUN: %clang -cc1 %s -triple nvptx64-nvidia-cuda -emit-llvm-bc -o %t.nvptx.libdummy.bc
// RUN: %clang -cc1 %s -triple amdgcn-amd-amdhsa -emit-llvm-bc -o %t.amd.devicelib.bc
// RUN: clang-linker-wrapper --bitcode-library=nvptx64-nvidia-cuda=%t.nvptx.devicelib.bc \
// RUN:   --bitcode-library=nvptx64-nvidia-cuda=%t.nvptx.libdummy.bc \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t_nvptx.o -o /dev/null 2>&1 | FileCheck -check-prefix=CHECK-WRAPPER-NVPTX %s
// CHECK-WRAPPER-NVPTX: llvm-link{{.*}} {{.*}}.nvptx.devicelib.bc {{.*}}.nvptx.libdummy.bc

// RUN: clang-linker-wrapper --bitcode-library=amdgcn-amd-amdhsa=%t.amd.devicelib.bc \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t_amdgcn.o -o /dev/null 2>&1 | FileCheck -check-prefix=CHECK-WRAPPER-AMD %s
// CHECK-WRAPPER-AMD: llvm-link{{.*}} {{.*}}.amd.devicelib.bc

// Check that each target uses only its own libraries with multi-target input.
// RUN: %clang %s -fno-sycl-use-header -fsycl -fsycl-targets=amdgcn-amd-amdhsa,nvptx64-nvidia-cuda \
// RUN:   -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx803 \
// RUN:   -fno-sycl-libspirv -Wno-unsafe-libspirv-not-linked \
// RUN:   --offload-new-driver -c -o %t_multi.o -nocudalib -nogpulib -fgpu-rdc
// RUN: clang-linker-wrapper --bitcode-library=amdgcn-amd-amdhsa=%t.amd.devicelib.bc \
// RUN:   --bitcode-library=nvptx64-nvidia-cuda=%t.nvptx.devicelib.bc \
// RUN:   --bitcode-library=nvptx64-nvidia-cuda=%t.nvptx.libdummy.bc \
// RUN:   --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t_multi.o -o /dev/null 2>&1 | FileCheck -check-prefix=CHECK-WRAPPER-MULTI %s
// CHECK-WRAPPER-MULTI: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} {{[^ ]*}}.amd.devicelib.bc -o
// CHECK-WRAPPER-MULTI: llvm-link{{[^ ]*}} --only-needed --suppress-warnings {{[^ ]*}} {{[^ ]*}}.nvptx.devicelib.bc {{[^ ]*}}.nvptx.libdummy.bc -o

template <typename Name, typename Func>
__attribute__((sycl_kernel)) void kernel(const Func &func) {
  func();
}

void f() { kernel<class TestKernel>([]() {}); }
