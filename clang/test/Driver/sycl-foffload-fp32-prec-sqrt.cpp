// Test SYCL -foffload-fp32-prec-sqrt

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -foffload-fp32-prec-sqrt %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AOT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -foffload-fp32-prec-sqrt %s 2>&1 \
// RUN:   | FileCheck -check-prefix=JIT %s

// AOT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch={{.*}},kind=sycl,compile-opts={{.*}}-options -ze-fp32-correctly-rounded-divide-sqrt{{.*}}"

// JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch={{.*}}compile-opts={{.*}}-foffload-fp32-prec-sqrt -cl-uniform-work-group-size"
