/// Perform several driver tests for SYCL offloading for JIT

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

/// Check the phases graph with -fsycl. Use of -fsycl enables offload
// RUN: %clang --offload-new-driver -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PHASES %s
// RUN: %clang_cl --offload-new-driver -ccc-print-phases --target=x86_64-pc-windows-msvc -fsycl -- %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PHASES %s
// CHK-PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (host-sycl)
// CHK-PHASES-NEXT: 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// CHK-PHASES-NEXT: 2: compiler, {1}, ir, (host-sycl)
// CHK-PHASES-NEXT: 3: input, "[[INPUT]]", c++, (device-sycl)
// CHK-PHASES-NEXT: 4: preprocessor, {3}, c++-cpp-output, (device-sycl)
// CHK-PHASES-NEXT: 5: compiler, {4}, ir, (device-sycl)
// CHK-PHASES-NEXT: 6: backend, {5}, ir, (device-sycl)
// CHK-PHASES-NEXT: 7: offload, "device-sycl (spir64-unknown-unknown)" {6}, ir
// CHK-PHASES-NEXT: 8: llvm-offload-binary, {7}, image, (device-sycl)
// CHK-PHASES-NEXT: 9: offload, "host-sycl (x86_64{{.*}})" {2}, "device-sycl (x86_64{{.*}})" {8}, ir
// CHK-PHASES-NEXT: 10: backend, {9}, assembler, (host-sycl)
// CHK-PHASES-NEXT: 11: assembler, {10}, object, (host-sycl)
// CHK-PHASES-NEXT: 12: clang-linker-wrapper, {11}, image, (host-sycl)

/// Check expected default values for device compilation when using -fsycl as
/// well as llvm-offload-binary inputs.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### -fsycl -c --target=x86_64-unknown-linux-gnu %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-TRIPLE %s
// CHK-DEVICE-TRIPLE: "-cc1"{{.*}} "-triple" "spir64-unknown-unknown"
// CHK-DEVICE-TRIPLE-SAME: "-aux-triple" "x86_64-unknown-linux-gnu"
// CHK-DEVICE-TRIPLE-SAME: "-fsycl-is-device"
// CHK-DEVICE-TRIPLE-SAME: "-O2"
// CHK-DEVICE-TRIPLE: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch=generic,kind=sycl{{.*}}"

// Check if path to libsycl.so is passed to clang-linker-wrapper tool by default for SYCL compilation.
// The test also checks if SYCL header include paths are added to the SYCL host and device compilation.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHECK-LSYCL,CHECK-SYCL-HEADERS-HOST,CHECK-SYCL-HEADERS-DEVICE %s
// CHECK-SYCL-HEADERS-DEVICE: "-fsycl-is-device"{{.*}} "-internal-isystem" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include"
// CHECK-SYCL-HEADERS-HOST: "-fsycl-is-host"{{.*}} "-internal-isystem" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include"
// CHECK-LSYCL: clang-linker-wrapper{{.*}} "{{.*}}libsycl.so"
// Check that -fsycl -fno-sycl does not pass libsycl.so to the linker.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -fno-sycl %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHECK-NO-SYCL-RT %s
// CHECK-NO-SYCL-RT-NOT: libsycl.so

/// Check -fsycl-is-device is passed when compiling for the device.
/// Check -fsycl-is-host is passed when compiling for host.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### -fsycl -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FSYCL-IS-DEVICE,CHK-FSYCL-IS-HOST %s
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### -fsycl -fsycl-device-only %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-FSYCL-IS-DEVICE %s
// RUN: %clang_cl --offload-new-driver -ccc-install-dir %{clang_install_dir} -### -fsycl -c -- %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FSYCL-IS-DEVICE,CHK-FSYCL-IS-HOST %s
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### -fsycl -fsycl-host-only %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-FSYCL-IS-HOST %s
// CHK-FSYCL-IS-DEVICE: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm-bc"
// CHK-FSYCL-IS-HOST: "-cc1"{{.*}} "-fsycl-is-host"

/// Check that -S with a device-only compilation produces textual LLVM IR, with
/// or without -emit-llvm. Unlike upstream, the intel/llvm driver keeps textual
/// LLVM IR for -fsycl-device-only -S (see the TEXTUAL checks in sycl.cpp);
/// device assembly is requested with -fsycl-device-obj=asm instead.
// RUN: %clang -### -fsycl -fsycl-device-only -S %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-ONLY-LL %s
// RUN: %clang -### -fsycl -fsycl-device-only -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-DEVICE-ONLY-LL %s
// CHK-DEVICE-ONLY-LL: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm"
// CHK-DEVICE-ONLY-LL-SAME: "-o" "{{[^"]*}}.ll"

/// Without -fsycl-device-only, the SYCL device code is embedded in the host
/// output, so it stays bitcode with -S. The host output is still assembly, or
/// LLVM IR with -emit-llvm. The intel/llvm driver defaults to the old offload
/// model, so --offload-new-driver is passed to check llvm-offload-binary.
// RUN: %clang --offload-new-driver -### -fsycl -S %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-ASM %s
// RUN: %clang --offload-new-driver -### -fsycl -fno-gpu-rdc -S %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-ASM %s
// RUN: %clang --offload-new-driver -### -fsycl -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-LL %s
// RUN: %clang --offload-new-driver -### -fsycl -fno-gpu-rdc -S -emit-llvm %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-S-DEVICE-BC,CHK-S-HOST-LL %s
// CHK-S-DEVICE-BC: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-emit-llvm-bc"
// CHK-S-DEVICE-BC-SAME: "-o" "[[DEVICE_BC:[^"]*\.bc]]"
// CHK-S-DEVICE-BC: llvm-offload-binary{{.*}} "--image=file=[[DEVICE_BC]],
// CHK-S-HOST-ASM: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-S"
// CHK-S-HOST-ASM-SAME: "-o" "{{[^"]*}}.s"
// CHK-S-HOST-LL: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-emit-llvm"
// CHK-S-HOST-LL-SAME: "-o" "{{[^"]*}}.ll"

/// Check that SYCL compilation defaults to relocatable device code (-fgpu-rdc
/// is passed to both the device and the host -cc1 invocation) and that
/// -fno-gpu-rdc disables it.
// RUN: %clang -### -fsycl -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SYCL-RDC,CHK-SYCL-RDC-HOST %s
// RUN: %clang -### -fsycl -fgpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SYCL-RDC,CHK-SYCL-RDC-HOST %s
// RUN: %clang -### -fsycl -fno-gpu-rdc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SYCL-NORDC %s
// CHK-SYCL-RDC: "-cc1"{{.*}} "-fsycl-is-device" {{.*}} "-fgpu-rdc"
// CHK-SYCL-RDC-HOST: "-cc1"{{.*}} "-fsycl-is-host" {{.*}} "-fgpu-rdc"
// CHK-SYCL-NORDC-NOT: "-fgpu-rdc"

/// Conversely, RDC mode embeds unlinked device code via -fembed-offload-object.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -fgpu-rdc %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-RDC-EMBED %s \
// RUN:     --implicit-check-not='"-foffload-include-binary"' \
// RUN:     --implicit-check-not='"--emit-fatbin-only"'
// CHK-RDC-EMBED: "-cc1"{{.*}} "-fsycl-is-host"{{.*}} "-fembed-offload-object=

// Check that --allow-partial-linkage and --create-library are not passed to
// clang-linker-wrapper for SYCL (they are spirv-link flags, not clang-sycl-linker flags).
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHECK-NO-SPIRVLINK-FLAGS %s
// CHECK-NO-SPIRVLINK-FLAGS-NOT: --device-linker=spirv64-unknown-unknown=--allow-partial-linkage
// CHECK-NO-SPIRVLINK-FLAGS-NOT: --device-linker=spirv64-unknown-unknown=--create-library

/// Check -fsycl-device-image-split= is forwarded to clang-sycl-linker as the
/// corresponding --module-split-mode= value.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split=kernel %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-KERNEL %s
// CHK-SPLIT-KERNEL: clang-linker-wrapper{{.*}}"--device-linker=spir64-unknown-unknown=--module-split-mode=kernel"
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split=translation_unit %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-TU %s
// CHK-SPLIT-TU: clang-linker-wrapper{{.*}}"--device-linker=spir64-unknown-unknown=--module-split-mode=translation_unit"
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split=link_unit %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-LU %s
// CHK-SPLIT-LU: clang-linker-wrapper{{.*}}"--device-linker=spir64-unknown-unknown=--module-split-mode=link_unit"

/// Check the bare -fsycl-device-image-split flag aliases to 'translation_unit'.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-TU %s

/// Check that without -fsycl-device-image-split, no --module-split-mode= is passed.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NO-SPLIT %s
// CHK-NO-SPLIT-NOT: --module-split-mode=

/// Check an invalid -fsycl-device-image-split= value is diagnosed.
// RUN: not %clang --offload-new-driver -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split=bogus %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-INVALID %s
// CHK-SPLIT-INVALID: error: invalid value 'bogus' in '-fsycl-device-image-split='

/// Check -fsycl-device-image-split is unused when not linking (e.g. -c).
// RUN: %clang -### -c --target=x86_64-unknown-linux-gnu -fsycl -fsycl-device-image-split=kernel %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SPLIT-UNUSED %s
// CHK-SPLIT-UNUSED: warning: argument unused during compilation: '-fsycl-device-image-split=kernel'

/// CUDA/ROCm device-compiler paths must not be forwarded unscoped to SPIR.
// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl --cuda-path=/tmp/cuda --rocm-path=/tmp/rocm %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-NO-FOREIGN-PATHS %s
// CHK-NO-FOREIGN-PATHS: clang-linker-wrapper
// CHK-NO-FOREIGN-PATHS-NOT: --device-compiler=--cuda-path=
// CHK-NO-FOREIGN-PATHS-NOT: --device-compiler=--rocm-path=
// CHK-NO-FOREIGN-PATHS-NOT: --device-compiler=spir64-unknown-unknown=--cuda-path=
// CHK-NO-FOREIGN-PATHS-NOT: --device-compiler=spir64-unknown-unknown=--rocm-path=

// RUN: %clang --offload-new-driver -ccc-install-dir %{clang_install_dir} -### --target=x86_64-unknown-linux-gnu -fsycl -fsycl-targets=nvptx64-nvidia-cuda,spir64-unknown-unknown --cuda-path=%S/Inputs/CUDA/usr/local/cuda -fno-sycl-libspirv %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-SCOPED-CUDA-PATH %s
// CHK-SCOPED-CUDA-PATH: clang-linker-wrapper
// CHK-SCOPED-CUDA-PATH-NOT: --device-compiler=--cuda-path=
// CHK-SCOPED-CUDA-PATH-NOT: --device-compiler=spir64-unknown-unknown=--cuda-path=
// CHK-SCOPED-CUDA-PATH-SAME: "--device-compiler=nvptx64-nvidia-cuda=--cuda-path={{[^"]+}}"
// CHK-SCOPED-CUDA-PATH-NOT: --device-compiler=nvptx64-nvidia-cuda=--cuda-path=
// CHK-SCOPED-CUDA-PATH-NOT: --device-compiler=--cuda-path=
// CHK-SCOPED-CUDA-PATH-NOT: --device-compiler=spir64-unknown-unknown=--cuda-path=

/// Check for option incompatibility with -fsycl
// RUN: not %clang -### -fsycl -ffreestanding %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-INCOMPATIBILITY %s -DINCOMPATOPT=-ffreestanding
// RUN: not %clang -### -fsycl -static-libstdc++ %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHK-INCOMPATIBILITY %s -DINCOMPATOPT=-static-libstdc++
// CHK-INCOMPATIBILITY: error: invalid argument '[[INCOMPATOPT]]' not allowed with '-fsycl'
