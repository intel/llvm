// Compiler-owned options are serialized once, during compilation. Link
// orchestration interprets the full context but emits only linker options.

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -g -O0 -ftarget-register-alloc-mode=pvc:large \
// RUN:   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -ftarget-compile-fast \
// RUN:   -### %s 2>&1 | FileCheck %s --check-prefixes=JIT,LINK \
// RUN:       --implicit-check-not=unused-command-line-argument

// Compile-only invocations retain the same compiler options.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 -c \
// RUN:   -g -O0 -ftarget-register-alloc-mode=pvc:large \
// RUN:   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -ftarget-compile-fast \
// RUN:   -### %s 2>&1 | FileCheck %s --check-prefix=JIT \
// RUN:       --implicit-check-not=unused-command-line-argument

// Mixed source/object links do not regenerate compiler options either.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -g -O0 -ftarget-register-alloc-mode=pvc:large \
// RUN:   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -ftarget-compile-fast \
// RUN:   -### %s %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefixes=JIT,LINK \
// RUN:       --implicit-check-not=unused-command-line-argument

// Object-only policy: compiler-owned flags do not alter input options.
// As with CUDA/HIP, compiler-only options are accepted silently at link time.
// BuildActions claims these options even though the linker wrapper drops them.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -Werror=unused-command-line-argument \
// RUN:   -g -O0 -ftarget-register-alloc-mode=pvc:large \
// RUN:   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -ftarget-compile-fast \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK \
// RUN:       --implicit-check-not=unused-command-line-argument

// Multiple SPIR targets follow the same silent-acceptance policy.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu --offload-new-driver \
// RUN:   -fsycl -fsycl-targets=spir64,intel_gpu_pvc,spir64_x86_64 \
// RUN:   -Werror=unused-command-line-argument \
// RUN:   -ftarget-register-alloc-mode=pvc:large \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK \
// RUN:       --implicit-check-not=unused-command-line-argument

// -O still controls host LTO and SYCL post-link optimization. Plain -g is
// accepted by the host linker driver; neither option should be warned about.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -g -O3 -flto=thin -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=HOST_LTO \
// RUN:       --implicit-check-not=unused-command-line-argument
// HOST_LTO: clang-linker-wrapper{{.*}} "--sycl-post-link-options=-O3"
// HOST_LTO-SAME: "-plugin-opt=O3"
// HOST_LTO-SAME: "-plugin-opt=thinlto"

// Link orchestration must not interpret or validate compiler-only settings,
// or warn about their unused values.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -Werror=unused-command-line-argument \
// RUN:   -ftarget-register-alloc-mode=pvc:invalid \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK \
// RUN:       --implicit-check-not=unused-command-line-argument \
// RUN:       --implicit-check-not="error: unsupported argument 'pvc:invalid' to option '-ftarget-register-alloc-mode='"

// Compilation does validate the setting, exactly once. This also keeps the
// exact diagnostic text above in sync with the driver.
// RUN: not %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -ftarget-register-alloc-mode=pvc:invalid \
// RUN:   -### %s 2>&1 | FileCheck %s --check-prefix=INVALID_GRF
// INVALID_GRF: error: unsupported argument 'pvc:invalid' to option '-ftarget-register-alloc-mode='
// INVALID_GRF-NOT: error: unsupported argument 'pvc:invalid' to option '-ftarget-register-alloc-mode='

// Defaults belong to compilation too (including PVC's default GRF setting).
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -### %s 2>&1 | FileCheck %s --check-prefix=LINK
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 | FileCheck %s --check-prefix=LINK

// JIT: llvm-offload-binary{{.*}}compile-opts=-g -ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file -ftarget-compile-fast -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// LINK: clang-linker-wrapper
// LINK-NOT: --jit-compiler-options=
// LINK-NOT: --jit-linker-options=

// AOT and multiple-target invocations use the same ownership rules. Full
// interpretation still includes fp64 emulation, which is not in the generic
// Clang compiler-option allowlist.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64,intel_gpu_pvc \
// RUN:   -g -O0 -fsycl-fp64-conv-emu \
// RUN:   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -ftarget-compile-fast \
// RUN:   -### %s 2>&1 | FileCheck %s --check-prefix=AOT
// AOT: llvm-offload-binary{{.*}}triple=spir64_gen-unknown-unknown{{.*}}compile-opts={{.*}}-options -ze-fp64-gen-conv-emu -g -cl-opt-disable -igc_opts{{.*}}-ze-fp32-correctly-rounded-divide-sqrt
// AOT: clang-linker-wrapper
// AOT-NOT: --jit-compiler-options=
// AOT-NOT: --ocloc-options=

// Explicit backend and linker options remain distinct on object-only links.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spir64 \
// RUN:   -Xsycl-target-backend -backend-opt -Xsycl-target-linker -link-opt \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EXPLICIT
// EXPLICIT: clang-linker-wrapper{{.*}}--jit-compiler-options=-backend-opt
// EXPLICIT-SAME: --jit-linker-options=-link-opt

// Exporting symbols is a linker option, not a packaging option.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=intel_gpu_pvc \
// RUN:   -ftarget-export-symbols -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EXPORT
// EXPORT: llvm-offload-binary
// EXPORT-NOT: -library-compilation
// EXPORT: clang-linker-wrapper{{.*}}--ocloc-options=-options
// EXPORT-SAME: --ocloc-options=-library-compilation
// EXPORT-NOT: -library-compilation

// ocloc also links IGCA targets with Intel GPUs on spirv64, so the driver
// passes its link options for the whole triple. That also covers an object
// compiled with --offload-arch=xe-pvc and then linked with only
// -fsycl-targets=spirv64-unknown-unknown.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl --offload-arch=igca_30r,xe-pvc \
// RUN:   -ftarget-export-symbols -### %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EXPORT-IGCA \
// RUN:       --implicit-check-not="argument unused"
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl --offload-arch=xe-pvc --no-offloadlib \
// RUN:   -fno-sycl-instrument-device-code \
// RUN:   -c %s -o %t-xe-pvc.o
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -fsycl-targets=spirv64-unknown-unknown \
// RUN:   -ftarget-export-symbols -### %t-xe-pvc.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EXPORT-IGCA \
// RUN:       --implicit-check-not="argument unused"
// EXPORT-IGCA: clang-linker-wrapper
// EXPORT-IGCA-SAME: "--device-linker=sycl:spirv64-unknown-unknown=--ocloc-options=-options"
// EXPORT-IGCA-SAME: "--device-linker=sycl:spirv64-unknown-unknown=--ocloc-options=-library-compilation"

// The JIT triple spir64 gets no ocloc link options.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:   --offload-new-driver -fsycl -ftarget-export-symbols \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=EXPORT-JIT
// EXPORT-JIT: clang-linker-wrapper
// EXPORT-JIT-NOT: --ocloc-options

// Link-only SYCLBIN settings retain their full-context implications.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu --offload-new-driver \
// RUN:   -fsycl -fsycl-targets=intel_gpu_pvc -fsyclbin=object \
// RUN:   -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SYCLBIN
// SYCLBIN: clang-linker-wrapper{{.*}}--ocloc-options=-options
// SYCLBIN-SAME: --ocloc-options=-library-compilation

// An explicit opt-out wins over the SYCLBIN implication.
// RUN: %clangxx --target=x86_64-unknown-linux-gnu --offload-new-driver \
// RUN:   -fsycl -fsycl-targets=intel_gpu_pvc -fsyclbin=object \
// RUN:   -fno-target-export-symbols -### %S/Inputs/SYCL/objlin64.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NOEXPORT
// NOEXPORT: clang-linker-wrapper
// NOEXPORT-NOT: -library-compilation
