// REQUIRES: system-linux

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

/// Verify --offload-new-driver option phases
// RUN:  %clang --target=x86_64-unknown-linux-gnu -fsycl -fsycl-targets=nvptx64-nvidia-cuda,spir64 --offload-new-driver -ccc-print-phases %s 2>&1 \
// RUN:   | FileCheck -check-prefix=OFFLOAD-NEW-DRIVER %s
// OFFLOAD-NEW-DRIVER: 0: input, "[[INPUT:.+\.cpp]]", c++, (host-sycl)
// OFFLOAD-NEW_DRIVER: 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// OFFLOAD-NEW_DRIVER: 2: compiler, {1}, ir, (host-sycl)
// OFFLOAD-NEW_DRIVER: 3: input, "[[INPUT]]", c++, (device-sycl, sm_75)
// OFFLOAD-NEW_DRIVER: 4: preprocessor, {3}, c++-cpp-output, (device-sycl, sm_75)
// OFFLOAD-NEW_DRIVER: 5: compiler, {4}, ir, (device-sycl, sm_75)
// OFFLOAD-NEW_DRIVER: 6: backend, {5}, ir, (device-sycl, sm_75)
// OFFLOAD-NEW_DRIVER: 7: offload, "device-sycl (nvptx64-nvidia-cuda:sm_75)" {6}, ir
// OFFLOAD-NEW_DRIVER: 8: input, "[[INPUT]]", c++, (device-sycl)
// OFFLOAD-NEW_DRIVER: 9: input, "[[INPUT]]", c++, (device-sycl)
// OFFLOAD-NEW_DRIVER: 10: preprocessor, {9}, c++-cpp-output, (device-sycl)
// OFFLOAD-NEW_DRIVER: 11: compiler, {10}, ir, (device-sycl)
// OFFLOAD-NEW_DRIVER: 12: backend, {11}, ir, (device-sycl)
// OFFLOAD-NEW_DRIVER: 13: offload, "device-sycl (spir64-unknown-unknown)" {12}, ir
// OFFLOAD-NEW_DRIVER: 14: llvm-offload-binary, {7, 13}, image, (device-sycl)
// OFFLOAD-NEW_DRIVER: 15: offload, "host-sycl (x86_64-unknown-linux-gnu)" {2}, "device-sycl (x86_64-unknown-linux-gnu)" {14}, ir
// OFFLOAD-NEW_DRIVER: 16: backend, {15}, assembler, (host-sycl)
// OFFLOAD-NEW_DRIVER: 17: assembler, {16}, object, (host-sycl)
// OFFLOAD-NEW_DRIVER: 18: clang-linker-wrapper, {17}, image, (host-sycl)

/// Check the toolflow for SYCL compilation using new offload model
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-targets=spir64 --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 | FileCheck -check-prefix=CHK-FLOW %s
// CHK-FLOW: clang{{.*}} "-cc1" "-triple" "spir64-unknown-unknown" "-aux-triple" "x86_64-unknown-linux-gnu" "-fsycl-is-device" {{.*}} "-fsycl-int-header=[[HEADER:.*]].h" "-fsycl-int-footer=[[FOOTER:.*]].h" {{.*}} "--offload-new-driver" {{.*}} "-o" "[[CC1DEVOUT:.*]]" "-x" "c++" "[[INPUT:.*]]"
// CHK-FLOW-NEXT: llvm-offload-binary{{.*}} "-o" "[[PACKOUT:.*]]" "--image=file=[[CC1DEVOUT]],triple=spir64-unknown-unknown,arch=generic,kind=sycl{{.*}}"
// CHK-FLOW-NEXT: clang{{.*}} "-cc1" "-triple" "x86_64-unknown-linux-gnu"{{.*}} "-fsycl-is-host"{{.*}} "-include-internal-header" "[[HEADER]].h" "-dependency-filter" "[[HEADER]].h" {{.*}} "-include-internal-footer" "[[FOOTER]].h" "-dependency-filter" "[[FOOTER]].h"{{.*}} "--offload-new-driver" {{.*}} "-fembed-offload-object=[[PACKOUT]]" {{.*}} "-o" "[[CC1FINALOUT:.*]]" "-x" "c++" "[[INPUT]]"
// CHK-FLOW-NEXT: clang-linker-wrapper{{.*}} "--host-triple=x86_64-unknown-linux-gnu"{{.*}} "--linker-path={{.*}}/ld" {{.*}} "[[CC1FINALOUT]]"

/// Verify phases used to generate SPIR-V instead of LLVM-IR
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:          -fsycl-device-obj=spirv -ccc-print-phases %s 2>&1 \
// RUN:   | FileCheck -check-prefix SPIRV_OBJ %s
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:          -fsycl-device-only -fsycl-device-obj=spirv \
// RUN:          -ccc-print-phases %s 2>&1 \
// RUN:   | FileCheck -check-prefix SPIRV_OBJ %s
// SPIRV_OBJ: [[#SPVOBJ:]]: input, "{{.*}}", c++, (device-sycl)
// SPIRV_OBJ: [[#SPVOBJ+1]]: preprocessor, {[[#SPVOBJ]]}, c++-cpp-output, (device-sycl)
// SPIRV_OBJ: [[#SPVOBJ+2]]: compiler, {[[#SPVOBJ+1]]}, ir, (device-sycl)
// SPIRV_OBJ: [[#SPVOBJ+3]]: backend, {[[#SPVOBJ+2]]}, ir, (device-sycl)
// SPIRV_OBJ: [[#SPVOBJ+4]]: llvm-spirv, {[[#SPVOBJ+3]]}, spirv, (device-sycl)
// SPIRV_OBJ: [[#SPVOBJ+5]]: offload, "device-sycl (spir64-unknown-unknown)" {[[#SPVOBJ+4]]}, {{.*}}

// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -Xspirv-translator -translator-opt -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_TRANSLATOR %s
// WRAPPER_OPTIONS_TRANSLATOR: clang-linker-wrapper{{.*}} "--llvm-spirv-options=sycl:spir64-unknown-unknown=-translator-opt"

// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -Xdevice-post-link -post-link-opt -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_POSTLINK %s
// WRAPPER_OPTIONS_POSTLINK: clang-linker-wrapper{{.*}} "--sycl-post-link-options=-O2"{{.*}} "--sycl-post-link-options=-device-globals"{{.*}} "--sycl-post-link-options=sycl:spir64-unknown-unknown=-post-link-opt"

// -fsycl-device-only behavior
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:          -fsycl-device-only -ccc-print-phases %s 2>&1 \
// RUN   | FileCheck -check-prefix DEVICE_ONLY %s
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:          --offload-device-only -ccc-print-phases %s 2>&1 \
// RUN:  | FileCheck -check-prefix DEVICE_ONLY %s
// DEVICE_ONLY: 0: input, "{{.*}}", c++, (device-sycl)
// DEVICE_ONLY: 1: preprocessor, {0}, c++-cpp-output, (device-sycl)
// DEVICE_ONLY: 2: compiler, {1}, ir, (device-sycl)
// DEVICE_ONLY: 3: backend, {2}, ir, (device-sycl)
// DEVICE_ONLY: 4: offload, "device-sycl (spir64-unknown-unknown)" {3}, none

/// check for -shared transmission to clang-linker-wrapper tool
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} -target x86_64-unknown-linux-gnu \
// RUN:          -shared %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHECK_SHARED %s
// CHECK_SHARED: clang-linker-wrapper{{.*}} "-shared"

// Verify 'arch' offload-packager values for known targets
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fsycl-targets=spir64 --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK_ARCH \
// RUN:              -DTRIPLE=spir64-unknown-unknown -DARCH= %s
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fsycl-targets=intel_gpu_pvc --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK_ARCH \
// RUN:              -DTRIPLE=spir64_gen-unknown-unknown -DARCH=pvc %s
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fno-sycl-libspirv -fsycl-targets=amd_gpu_gfx900 \
// RUN:          -nogpulib --offload-new-driver %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK_ARCH \
// RUN:              -DTRIPLE=amdgpu9.00-amd-amdhsa -DARCH=gfx900 %s
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fno-sycl-libspirv -fsycl-targets=nvidia_gpu_sm_75 \
// RUN:          -nogpulib --offload-new-driver %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK_ARCH \
// RUN:              -DTRIPLE=nvptx64-nvidia-cuda -DARCH=sm_75 %s
// CHK_ARCH: clang{{.*}} "-triple" "[[TRIPLE]]"
// CHK_ARCH-SAME: "-fsycl-is-device" {{.*}} "--offload-new-driver"{{.*}} "-o" "[[CC1DEVOUT:.+\.bc]]"
// CHK_ARCH-NEXT: llvm-offload-binary{{.*}} "--image=file=[[CC1DEVOUT]],triple=[[TRIPLE]],arch=[[ARCH]]{{.*}},kind=sycl{{.*}}"

// Verify offload-packager option values
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fsycl-targets=spir64,intel_gpu_pvc \
// RUN:          -Xsycl-target-backend=spir64 -spir64-opt \
// RUN:          -Xsycl-target-backend=intel_gpu_pvc -spir64_gen-opt \
// RUN:          -Xsycl-target-linker=spir64 -spir64-link-opt \
// RUN:          -Xsycl-target-linker=intel_gpu_pvc -spir64_gen-link-opt \
// RUN:          --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK_PACKAGER_OPTS %s
// CHK_PACKAGER_OPTS: llvm-offload-binary{{.*}} "-o"
// CHK_PACKAGER_OPTS-SAME: {{.*}}triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts={{.*}}-spir64-opt,link-opts=-spir64-link-opt
// CHK_PACKAGER_OPTS-SAME: {{.*}}triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts={{.*}}-spir64_gen-opt -options -cl-uniform-work-group-size,link-opts=-spir64_gen-link-opt


/// Check phases with multiple intel_gpu settings
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:          -fsycl-targets=intel_gpu_dg1,intel_gpu_pvc \
// RUN:          --offload-new-driver -ccc-print-phases %s 2>&1 \
// RUN:  | FileCheck -check-prefix=MULT_TARG_PHASES %s
// MULT_TARG_PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (host-sycl)
// MULT_TARG_PHASES: 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// MULT_TARG_PHASES: 2: compiler, {1}, ir, (host-sycl)
// MULT_TARG_PHASES: 3: input, "[[INPUT]]", c++, (device-sycl, dg1)
// MULT_TARG_PHASES: 4: preprocessor, {3}, c++-cpp-output, (device-sycl, dg1)
// MULT_TARG_PHASES: 5: compiler, {4}, ir, (device-sycl, dg1)
// MULT_TARG_PHASES: 6: backend, {5}, ir, (device-sycl, dg1)
// MULT_TARG_PHASES: 7: offload, "device-sycl (spir64_gen-unknown-unknown:dg1)" {6}, ir
// MULT_TARG_PHASES: 8: input, "[[INPUT]]", c++, (device-sycl, pvc)
// MULT_TARG_PHASES: 9: preprocessor, {8}, c++-cpp-output, (device-sycl, pvc)
// MULT_TARG_PHASES: 10: compiler, {9}, ir, (device-sycl, pvc)
// MULT_TARG_PHASES: 11: backend, {10}, ir, (device-sycl, pvc)
// MULT_TARG_PHASES: 12: offload, "device-sycl (spir64_gen-unknown-unknown:pvc)" {11}, ir
// MULT_TARG_PHASES: 13: llvm-offload-binary, {7, 12}, image, (device-sycl)
// MULT_TARG_PHASES: 14: offload, "host-sycl (x86_64-unknown-linux-gnu)" {2}, "device-sycl (x86_64-unknown-linux-gnu)" {13}, ir
// MULT_TARG_PHASES: 15: backend, {14}, assembler, (host-sycl)
// MULT_TARG_PHASES: 16: assembler, {15}, object, (host-sycl)

/// Test option passing behavior for clang-offload-wrapper options.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -Xsycl-target-backend -backend-opt -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_BACKEND %s
// WRAPPER_OPTIONS_BACKEND: clang-linker-wrapper{{.*}} "--device-compiler=sycl:spir64-unknown-unknown=--jit-compiler-options=-backend-opt"

// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -Xsycl-target-linker -link-opt -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_LINK %s
// WRAPPER_OPTIONS_LINK: clang-linker-wrapper{{.*}} "--device-linker=sycl:spir64-unknown-unknown=--jit-linker-options=-link-opt"

// Clang's generic LTO mode is forwarded to the wrapper, but must not become
// a JIT runtime option.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-targets=spir64 -foffload-lto=full \
// RUN:          -Xsycl-target-backend -jit-opt -Xsycl-target-linker -jit-link \
// RUN:          -### %s 2>&1 | FileCheck -check-prefix WRAPPER_JIT_LTO %s
// WRAPPER_JIT_LTO: clang-linker-wrapper{{.*}} "--device-compiler=spir64-unknown-unknown=-flto=full"
// WRAPPER_JIT_LTO-SAME: "--device-compiler=sycl:spir64-unknown-unknown=--jit-compiler-options=-jit-opt"
// WRAPPER_JIT_LTO-SAME: "--device-linker=sycl:spir64-unknown-unknown=--jit-linker-options=-jit-link"

// Compilation attaches JIT, GPU AOT, and CPU AOT compiler options to the
// object's image properties.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   -fsycl --offload-new-driver -fsycl-targets=spir64,intel_gpu_pvc,spir64_x86_64 \
// RUN:   -g -O0 -ftarget-register-alloc-mode=pvc:large -c -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OBJECT_COMPILE
// OBJECT_COMPILE: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=-g -ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file -cl-uniform-work-group-size"
// OBJECT_COMPILE-SAME: "--image=file={{.*}},triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-device_options pvc -ze-opt-large-register-file -options -g -cl-opt-disable -cl-uniform-work-group-size"
// OBJECT_COMPILE-SAME: "--image=file={{.*}},triple=spir64_x86_64-unknown-unknown,arch=generic,kind=sycl,compile-opts=--bo=-g --bo=-cl-opt-disable --bo=-cl-uniform-work-group-size"

// Object-only links do not regenerate compiler options from link-time flags;
// compilation options belong to the input images. Explicit linker options
// still reach clang-linker-wrapper for all three targets, with no extra
// JIT compiler or AOT backend options.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl --offload-new-driver -fsycl-targets=spir64,intel_gpu_pvc,spir64_x86_64 \
// RUN:   -g0 -O2 -ftarget-register-alloc-mode=pvc:small \
// RUN:   -Xsycl-target-linker=spir64 -jit-link-opt \
// RUN:   -Xsycl-target-linker=intel_gpu_pvc -gpu-link-opt \
// RUN:   -Xsycl-target-linker=spir64_x86_64 -cpu-link-opt \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OBJECT_LINK \
// RUN:       --implicit-check-not=--jit-compiler-options= \
// RUN:       --implicit-check-not=--ocloc-options= \
// RUN:       --implicit-check-not=--opencl-aot-options=
// OBJECT_LINK: clang-linker-wrapper
// OBJECT_LINK-SAME: "--device-linker=sycl:spir64-unknown-unknown=--jit-linker-options=-jit-link-opt"
// OBJECT_LINK-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-gpu-link-opt"
// OBJECT_LINK-SAME: "--device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=-cpu-link-opt"

/// Test option passing behavior for clang-offload-wrapper options for AOT.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-targets=intel_gpu_pvc,spir64_x86_64 \
// RUN:          -Xsycl-target-backend=intel_gpu_pvc -backend-gen-opt \
// RUN:          -Xsycl-target-backend=spir64_x86_64 -backend-cpu-opt \
// RUN:          -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_BACKEND_AOT %s
// WRAPPER_OPTIONS_BACKEND_AOT: clang-linker-wrapper{{.*}}  "--host-triple=x86_64-unknown-linux-gnu"
// WRAPPER_OPTIONS_BACKEND_AOT-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-backend-gen-opt"
// WRAPPER_OPTIONS_BACKEND_AOT-SAME: "--device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=-backend-cpu-opt"

/// AOT targets map backend and linker options to native tool syntax, one
/// token per occurrence; a "/<arch>" qualifier routes multi-arch GPU options.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-targets=intel_gpu_pvc \
// RUN:          -Xsycl-target-backend -opt1 -Xsycl-target-linker -opt2 \
// RUN:          -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_OPTIONS_AOT_SEPARATE %s
// WRAPPER_OPTIONS_AOT_SEPARATE: clang-linker-wrapper{{.*}} "--device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-opt1"
// WRAPPER_OPTIONS_AOT_SEPARATE-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-opt2"

// Clang's generic LTO mode reaches the wrapper, which drops it before
// invoking ocloc or opencl-aot.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-targets=intel_gpu_pvc,spir64_x86_64 -foffload-lto=full \
// RUN:          -Xsycl-target-linker=intel_gpu_pvc -gpu-link \
// RUN:          -Xsycl-target-linker=spir64_x86_64 -cpu-link -### %s 2>&1 \
// RUN:   | FileCheck -check-prefix WRAPPER_AOT_LTO %s
// WRAPPER_AOT_LTO: clang-linker-wrapper{{.*}} "--device-compiler=spir64_gen-unknown-unknown=-flto=full"
// WRAPPER_AOT_LTO-SAME: "--device-compiler=spir64_x86_64-unknown-unknown=-flto=full"
// WRAPPER_AOT_LTO-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown=--ocloc-options=-gpu-link"
// WRAPPER_AOT_LTO-SAME: "--device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=-cpu-link"

/// Two spir64_gen sub-targets on the same triple: each arch's tokens
/// carry their own "/<arch>" qualifier so options don't cross-contaminate.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-targets=intel_gpu_pvc,intel_gpu_skl \
// RUN:          -Xsycl-target-backend=intel_gpu_pvc "-options -extraopt_pvc" \
// RUN:          -Xsycl-target-backend=intel_gpu_skl "-options -extraopt_skl" \
// RUN:          -### %s 2>&1 \
// RUN:   | FileCheck --implicit-check-not='/pvc=-extraopt_skl' \
// RUN:               --implicit-check-not='/skl=-extraopt_pvc' \
// RUN:               -check-prefix WRAPPER_OPTIONS_MULTI_GEN %s
// WRAPPER_OPTIONS_MULTI_GEN: clang-linker-wrapper
// WRAPPER_OPTIONS_MULTI_GEN-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-extraopt_pvc"
// WRAPPER_OPTIONS_MULTI_GEN-SAME: "--device-linker=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-extraopt_skl"

/// Verify arch settings for nvptx and amdgcn targets
// RUN: %clangxx -fsycl -### -fsycl-targets=amdgcn-amd-amdhsa -fno-sycl-libspirv \
// RUN:          -nocudalib --offload-new-driver \
// RUN:          -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx600 \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix AMD_ARCH %s
// AMD_ARCH: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=amdgpu6.00-amd-amdhsa,arch=gfx600,kind=sycl,compile-opts=--offload-arch=gfx600"

// RUN: %clangxx -fsycl -### -fsycl-targets=nvptx64-nvidia-cuda \
// RUN:          -fno-sycl-libspirv -nocudalib --offload-new-driver %s 2>&1 \
// RUN:   | FileCheck -check-prefix NVPTX_DEF_ARCH %s
// NVPTX_DEF_ARCH: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=nvptx64-nvidia-cuda,arch=sm_75,kind=sycl"

/// check for -sycl-embed-ir transmission to clang-linker-wrapper tool
// RUN: %clangxx -fsycl -### -fsycl-targets=nvptx64-nvidia-cuda \
// RUN:          -fno-sycl-libspirv -nocudalib --offload-new-driver \
// RUN:          -fsycl-embed-ir %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHECK_EMBED_IR %s
// CHECK_EMBED_IR: clang-linker-wrapper{{.*}} "-sycl-embed-ir"

/// Verify the arch value for the packager is populated for intel_gpu_*
// RUN: %clangxx -fsycl -### -fsycl-targets=intel_gpu_bdw \
// RUN: --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:   | FileCheck -check-prefix ARCH_CHECK %s
// RUN: %clang_cl -fsycl -### -fsycl-targets=intel_gpu_bdw \
// RUN: --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:   | FileCheck -check-prefix ARCH_CHECK %s
// ARCH_CHECK: llvm-offload-binary{{.*}} "--image=file={{.*}}triple=spir64_gen-unknown-unknown,arch=bdw,kind=sycl{{.*}}"

// Verify for multiple targets with -Xsycl-target-backend= with commas in the values
// are passed correctly to llvm-offload-binary.
// RUN: %clangxx -fsycl -### --offload-new-driver -ccc-install-dir %{clang_install_dir} -fno-sycl-libspirv \
// RUN:  -fsycl-targets=nvptx64-nvidia-cuda,amdgcn-amd-amdhsa,intel_gpu_pvc \
// RUN:  -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx908,gfx1010 \
// RUN:  -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_86,sm_87,sm_89 \
// RUN:  -Xsycl-target-backend=intel_gpu_pvc "-FOO a,b" \
// RUN:  -Xsycl-target-linker=intel_gpu_pvc "-DFOO,BAR" \
// RUN:  -nogpulib %s 2>&1 | FileCheck -check-prefix=MULTI_ARCH2 %s
// MULTI_ARCH2: llvm-offload-binary{{.*}} "--image=file={{.*}}triple=amdgpu10.10-amd-amdhsa,arch=gfx1010,kind=sycl,compile-opts=--offload-arch=gfx908,compile-opts=gfx1010"
// MULTI_ARCH2-SAME: "--image=file={{.*}}triple=amdgpu9.08-amd-amdhsa,arch=gfx908,kind=sycl,compile-opts=--offload-arch=gfx908,compile-opts=gfx1010"
// MULTI_ARCH2-SAME: "--image=file={{.*}}triple=nvptx64-nvidia-cuda,arch=sm_86,kind=sycl,compile-opts=--offload-arch=sm_86,compile-opts=sm_87,compile-opts=sm_89"
// MULTI_ARCH2-SAME: "--image=file={{.*}}triple=nvptx64-nvidia-cuda,arch=sm_87,kind=sycl,compile-opts=--offload-arch=sm_86,compile-opts=sm_87,compile-opts=sm_89"
// MULTI_ARCH2-SAME: "--image=file={{.*}}triple=nvptx64-nvidia-cuda,arch=sm_89,kind=sycl,compile-opts=--offload-arch=sm_86,compile-opts=sm_87,compile-opts=sm_89"
// MULTI_ARCH2-SAME: "--image=file={{.*}}triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode -FOO a,compile-opts=b -options -cl-uniform-work-group-size,link-opts=-DFOO,link-opts=BAR"

// Verify that the driver correctly handles link-opt and compile-opt values with commas
// RUN: %clangxx -fsycl -### -fsycl-targets=intel_gpu_bdw --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -Xsycl-target-backend "-FOO a,b" \
// RUN:   -Xsycl-target-linker "-BAR x,y" %s 2>&1 \
// RUN:   | FileCheck -check-prefix COMMA_OPTS %s
// COMMA_OPTS: llvm-offload-binary{{.*}} "--image=file={{.*}}triple=spir64_gen-unknown-unknown,arch=bdw,kind=sycl,compile-opts=-FOO a,compile-opts=b -options -cl-uniform-work-group-size,link-opts=-BAR x,link-opts=y"

/// Verify that --cuda-path is passed to clang-linker-wrapper for SYCL offload
// RUN: %clangxx -fsycl -### -fsycl-targets=nvptx64-nvidia-cuda -fno-sycl-libspirv \
// RUN:          --cuda-gpu-arch=sm_20 --cuda-path=%S/Inputs/CUDA_80/usr/local/cuda %s \
// RUN:          --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin 2>&1 \
// RUN:   | FileCheck -check-prefix NVPTX_CUDA_PATH %s
// NVPTX_CUDA_PATH: clang-linker-wrapper{{.*}}--cuda-path={{.*}}Inputs/CUDA_80/usr/local/cuda"

/// Check for -sycl-allow-device-image-dependencies transmission to clang-linker-wrapper tool
// RUN: %clangxx -fsycl -###  --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-allow-device-image-dependencies %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHECK_DYNAMIC_LINKING %s
// CHECK_DYNAMIC_LINKING: clang-linker-wrapper{{.*}} "-sycl-allow-device-image-dependencies"

/// Check that -sycl-allow-device-image-dependencies is not passed to clang-linker-wrapper tool
// RUN: %clangxx -fsycl -### --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fno-sycl-allow-device-image-dependencies %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHECK_NO_DYNAMIC_LINKING %s

/// Check that -sycl-allow-device-image-dependencies is not passed to clang-linker-wrapper tool
// RUN: %clangxx -fsycl -### --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHECK_NO_DYNAMIC_LINKING %s
// CHECK_NO_DYNAMIC_LINKING-NOT: clang-linker-wrapper{{.*}} "-sycl-allow-device-image-dependencies"

// Check if fsycl-targets correctly processes multiple NVidia
// and AMD GPU targets.
// RUN:   %clang -### -fsycl -fsycl-targets=nvidia_gpu_sm_60,nvidia_gpu_sm_70 -fno-sycl-libspirv -nocudalib --offload-new-driver  %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-MACRO-SM-60,CHK-MACRO-SM-70 %s
// CHK-MACRO-SM-60: clang{{.*}} "-fsycl-is-device"{{.*}} "-D__SYCL_TARGET_NVIDIA_GPU_SM_60__"{{.*}}
// CHK-MACRO-SM-70: clang{{.*}} "-fsycl-is-device"{{.*}} "-D__SYCL_TARGET_NVIDIA_GPU_SM_70__"{{.*}}
// RUN:   %clang -### -fsycl -fsycl-targets=amd_gpu_gfx90a,amd_gpu_gfx90c -fno-sycl-libspirv -nogpulib --offload-new-driver  %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-MACRO-GFX90A,CHK-MACRO-GFX90C %s
// CHK-MACRO-GFX90A: clang{{.*}} "-fsycl-is-device"{{.*}} "-D__SYCL_TARGET_AMD_GPU_GFX90A__"{{.*}}
// CHK-MACRO-GFX90C: clang{{.*}} "-fsycl-is-device"{{.*}} "-D__SYCL_TARGET_AMD_GPU_GFX90C__"{{.*}}

/// Check that -sycl-device-link is passed to clang-linker-wrapper tool
// RUN: %clangxx -fsycl -### --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-link %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHECK_SYCL_DEVICE_LINKING %s
// CHECK_SYCL_DEVICE_LINKING: clang-linker-wrapper{{.*}} "--sycl-device-link"

/// Check that SYCL device uses its own toolchain triple when combined with
/// OpenMP offloading. Regression test: TCAndArchs must be cleared per offload
/// kind to prevent OpenMP's TC leaking into SYCL's device phases.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:        --no-offloadlib -fopenmp -fopenmp-targets=spir64 \
// RUN:        --offload-new-driver %s 2>&1 \
// RUN:  | FileCheck -check-prefix=CHK-OPENMP-SYCL-PHASES %s
// CHK-OPENMP-SYCL-PHASES: [[#OMP_DEV:]]: input, "{{.*}}", c++, (device-openmp)
// CHK-OPENMP-SYCL-PHASES: [[#OMP_DEV+1]]: preprocessor, {[[#OMP_DEV]]}, c++-cpp-output, (device-openmp)
// CHK-OPENMP-SYCL-PHASES: [[#OMP_DEV+2]]: compiler, {[[#OMP_DEV+1]]}, ir, (device-openmp)
// CHK-OPENMP-SYCL-PHASES: offload, {{.*}} "device-openmp (spir64)" {[[#OMP_DEV+2]]}, ir
// CHK-OPENMP-SYCL-PHASES: [[#SYCL_DEV:]]: input, "{{.*}}", c++, (device-sycl)
// CHK-OPENMP-SYCL-PHASES: [[#SYCL_DEV+1]]: preprocessor, {[[#SYCL_DEV]]}, c++-cpp-output, (device-sycl)
// CHK-OPENMP-SYCL-PHASES: [[#SYCL_DEV+2]]: compiler, {[[#SYCL_DEV+1]]}, ir, (device-sycl)
// CHK-OPENMP-SYCL-PHASES: [[#SYCL_DEV+3]]: backend, {[[#SYCL_DEV+2]]}, ir, (device-sycl)
// CHK-OPENMP-SYCL-PHASES: offload, "device-sycl (spir64-unknown-unknown)" {[[#SYCL_DEV+3]]}, ir

/// '--offload-arch' with '-fsycl' implies the new offloading driver.
// RUN: %clangxx -### -fsycl --offload-arch=gfx900 -nogpulib \
// RUN:          --no-offloadlib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER \
// RUN:      --implicit-check-not=error: %s
/// An explicit '--offload-new-driver' gives the same output.
// RUN: %clangxx -### -fsycl --offload-new-driver --offload-arch=gfx900 \
// RUN:          -nogpulib --no-offloadlib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER \
// RUN:      --implicit-check-not=error: %s
// CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER: "-cc1" "-triple" "amdgpu{{[^"]*}}"{{.*}} "--offload-new-driver"
// CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER: llvm-offload-binary{{.*}} "--image={{.*}}arch=gfx900,kind=sycl
// CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER: clang-linker-wrapper

/// '--offload-arch' with an NVIDIA GPU and '-fsycl' also implies the new
/// offloading driver.
// RUN: %clangxx -### -fsycl --offload-arch=sm_80 -nogpulib --no-offloadlib \
// RUN:          -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-NVPTX \
// RUN:      --implicit-check-not=error: %s
// CHK-OFFLOAD-ARCH-NVPTX: "-cc1" "-triple" "nvptx64-nvidia-cuda"{{.*}} "--offload-new-driver"
// CHK-OFFLOAD-ARCH-NVPTX: clang-linker-wrapper

/// '--offload-arch' with '-fsycl' given after '-fno-sycl' implies the new
/// offloading driver.
// RUN: %clangxx -### -fno-sycl -fsycl --offload-arch=gfx900 -nogpulib \
// RUN:          --no-offloadlib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-IMPLIES-NEW-DRIVER \
// RUN:      --implicit-check-not=error: %s

/// '--offload-arch' with '-fsycl-device-only' or '-fsyclbin=' (without
/// '-fsycl') also implies the new offloading driver.
// RUN: %clangxx -### -fsycl-device-only --offload-arch=gfx900 -nogpulib \
// RUN:          --no-offloadlib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-DEVICE-ONLY \
// RUN:      --implicit-check-not=error: %s
// CHK-OFFLOAD-ARCH-DEVICE-ONLY: "-cc1" "-triple" "amdgpu{{[^"]*}}"{{.*}} "--offload-new-driver"
// RUN: %clangxx -### -fsyclbin=executable --offload-arch=gfx900 -nogpulib \
// RUN:          --no-offloadlib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-SYCLBIN \
// RUN:      --implicit-check-not=error: %s
// CHK-OFFLOAD-ARCH-SYCLBIN: "-cc1" "-triple" "amdgpu{{[^"]*}}"{{.*}} "--offload-new-driver"

/// '--offload-arch' with '-fsycl' and '--no-offload-new-driver' is an error.
// RUN: not %clangxx -### -fsycl --no-offload-new-driver --offload-arch=gfx900 \
// RUN:          -nogpulib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-NEEDS-NEW-DRIVER \
// RUN:      --implicit-check-not='legacy offloading driver' %s
// CHK-OFFLOAD-ARCH-NEEDS-NEW-DRIVER: error: '--offload-arch' is not supported for SYCL with '--no-offload-new-driver'

/// '--offload-arch' with '-fsycl-device-only' or '-fsyclbin=' and
/// '--no-offload-new-driver' is an error.
// RUN: not %clangxx -### -fsycl-device-only --no-offload-new-driver \
// RUN:          --offload-arch=gfx900 -nogpulib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-NEEDS-NEW-DRIVER \
// RUN:      --implicit-check-not='legacy offloading driver' %s
// RUN: not %clangxx -### -fsyclbin=executable --no-offload-new-driver \
// RUN:          --offload-arch=gfx900 -nogpulib -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-NEEDS-NEW-DRIVER \
// RUN:      --implicit-check-not='legacy offloading driver' %s

/// '--offload-arch' with '-fno-sycl' given last does not imply the new
/// offloading driver.
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl -fno-sycl \
// RUN:          --offload-arch=gfx900 -nogpulib -c %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-NO-SYCL %s
// CHK-OFFLOAD-ARCH-NO-SYCL: warning: argument unused during compilation: '--offload-arch=gfx900'
// CHK-OFFLOAD-ARCH-NO-SYCL-NOT: "--offload-new-driver"
// CHK-OFFLOAD-ARCH-NO-SYCL: "-cc1" "-triple" "x86_64-unknown-linux-gnu"
// CHK-OFFLOAD-ARCH-NO-SYCL-NOT: "--offload-new-driver"

/// '--offload-arch' with '-fsycl' needs no explicit '--offload-new-driver'
/// when OpenMP in the same invocation already enables it implicitly.
// RUN: %clangxx -### -fsycl --offload-arch=gfx900 -nogpulib \
// RUN:          --no-offloadlib -fno-sycl-instrument-device-code \
// RUN:          -fno-sycl-libspirv -fopenmp -fopenmp-targets=spir64 %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-OFFLOAD-ARCH-OPENMP-IMPLICIT \
// RUN:      --implicit-check-not=error: %s
// CHK-OFFLOAD-ARCH-OPENMP-IMPLICIT: llvm-offload-binary{{.*}} "--image={{.*}}triple=spir64-unknown-unknown,arch=gfx900,kind=sycl

/// -fsycl-max-parallel-link-jobs is passed to clang-linker-wrapper as
/// --wrapper-jobs to compile split device modules in parallel.
// RUN: %clangxx -### -fsycl --offload-new-driver -fsycl-max-parallel-link-jobs=4 \
// RUN:          -fsycl-targets=intel_gpu_pvc -fsycl-device-code-split=per_kernel \
// RUN:          --no-offloadlib -fno-sycl-instrument-device-code \
// RUN:          -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-PARALLEL-JOBS %s
/// The same with an Intel GPU given by '--offload-arch', which implies
/// '--offload-new-driver'.
// RUN: %clangxx -### -fsycl -fsycl-max-parallel-link-jobs=4 --offload-arch=pvc \
// RUN:          -fsycl-device-code-split=per_kernel --no-offloadlib \
// RUN:          -fno-sycl-instrument-device-code -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-PARALLEL-JOBS %s
// CHK-PARALLEL-JOBS-NOT: argument unused during compilation: '-fsycl-max-parallel-link-jobs=4'
// CHK-PARALLEL-JOBS: clang-linker-wrapper{{.*}} "--wrapper-jobs=4"

/// --offload-jobs takes precedence over -fsycl-max-parallel-link-jobs.
// RUN: %clangxx -### -fsycl --offload-new-driver -fsycl-max-parallel-link-jobs=4 \
// RUN:          --offload-jobs=8 --no-offloadlib -fno-sycl-instrument-device-code \
// RUN:          -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-PARALLEL-JOBS-OFFLOAD-JOBS %s
// CHK-PARALLEL-JOBS-OFFLOAD-JOBS-NOT: argument unused during compilation: '-fsycl-max-parallel-link-jobs=4'
// CHK-PARALLEL-JOBS-OFFLOAD-JOBS: warning: overriding '-fsycl-max-parallel-link-jobs=4' option with '--offload-jobs=8'
// CHK-PARALLEL-JOBS-OFFLOAD-JOBS-NOT: argument unused during compilation: '-fsycl-max-parallel-link-jobs=4'
// CHK-PARALLEL-JOBS-OFFLOAD-JOBS: clang-linker-wrapper{{.*}} "--wrapper-jobs=8"
// CHK-PARALLEL-JOBS-OFFLOAD-JOBS-NOT: "--wrapper-jobs=4"

/// Invalid values for -fsycl-max-parallel-link-jobs are diagnosed.
// RUN: not %clangxx -### -fsycl --offload-new-driver -fsycl-max-parallel-link-jobs=0 \
// RUN:          --no-offloadlib -fno-sycl-instrument-device-code \
// RUN:          -fno-sycl-libspirv %s 2>&1 \
// RUN:  | FileCheck -check-prefix CHK-PARALLEL-JOBS-INVALID %s
// CHK-PARALLEL-JOBS-INVALID: error: invalid integral value '0' in '-fsycl-max-parallel-link-jobs=0'
