// Check that -cl-uniform-work-group-size is passed to the SPIR-V backend
// compiler for SYCL, since the 'uniform-work-group-size' function attribute
// set by -foffload-uniform-block is not preserved in SPIR-V.

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

/// For JIT, the option is embedded into the image compile options.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   %s 2>&1 | FileCheck -check-prefix=JIT %s
// JIT: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts={{(.* )?}}-cl-uniform-work-group-size"
// RUN: %clangxx -### -fsycl --no-offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:   | FileCheck -check-prefix=JIT-OLD %s
// JIT-OLD: clang-offload-wrapper{{.*}} "-compile-opts={{(.* )?}}-cl-uniform-work-group-size"

/// For GPU AOT, the option is passed to ocloc via -options.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -fsycl-targets=intel_gpu_bdw %s 2>&1 | FileCheck -check-prefix=GEN %s
// GEN: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=spir64_gen-unknown-unknown,arch=bdw,kind=sycl,compile-opts=-options -cl-uniform-work-group-size"
// RUN: %clangxx -### -fsycl --no-offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=spir64_gen \
// RUN:   -Xsycl-target-backend "-device bdw" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=GEN-OLD %s
// GEN-OLD: ocloc{{.*}} "-options" "-cl-uniform-work-group-size"

/// With the new driver, the implied -options group is emitted after the
/// -Xsycl-target-backend tokens, so top-level ocloc arguments passed by the
/// user are not absorbed into the -options value.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -fsycl-targets=intel_gpu_bdw \
// RUN:   -Xsycl-target-backend "-revision_id 3 -options -cl-fast-relaxed-math" \
// RUN:   -Xsycl-target-linker "-link-top-opt" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=GEN-USER-OPTS %s
// GEN-USER-OPTS: llvm-offload-binary{{.*}} "--image=file={{.*}},triple=spir64_gen-unknown-unknown,arch=bdw,kind=sycl,compile-opts=-revision_id 3 -options -cl-fast-relaxed-math -options -cl-uniform-work-group-size,link-opts=-link-top-opt"

/// For CPU AOT, the option is passed to opencl-aot via --bo.
// RUN: %clangxx -### -fsycl --no-offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=spir64_x86_64 \
// RUN:   %s 2>&1 | FileCheck -check-prefix=CPU-OLD %s
// CPU-OLD: opencl-aot{{.*}} "--bo=-cl-uniform-work-group-size"

/// -fno-offload-uniform-block disables the option.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -fsycl-targets=spir64,intel_gpu_bdw -fno-offload-uniform-block %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DISABLED %s
// RUN: %clangxx -### -fsycl --no-offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=spir64,spir64_gen,spir64_x86_64 \
// RUN:   -Xsycl-target-backend=spir64_gen "-device bdw" -fno-offload-uniform-block %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DISABLED %s
// DISABLED-NOT: -cl-uniform-work-group-size

/// Non-SPIR-V SYCL targets are not affected.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -fsycl-targets=nvptx64-nvidia-cuda -fno-sycl-libspirv -nogpulib %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NVPTX %s
// NVPTX-NOT: -cl-uniform-work-group-size

int main() {}
