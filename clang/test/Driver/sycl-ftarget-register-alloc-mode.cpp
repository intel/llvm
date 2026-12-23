// Test SYCL -ftarget-register-alloc-mode

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_AOT %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:small %s 2>&1 \
// RUN:   | FileCheck -check-prefix=SMALL_AOT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:default %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT_AOT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_12_60_7 %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc,intel_gpu_mtl_s %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:small,pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=MULTIPLE_ARGS_AOT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=pvc:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_JIT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_JIT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=pvc:small %s 2>&1 \
// RUN:   | FileCheck -check-prefix=SMALL_JIT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=pvc:default %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT_JIT %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_JIT %} %else %{ -check-prefix=AUTO_JIT %} %s

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=pvc:small,pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=MULTIPLE_ARGS_JIT %s

// Intel GPUs other than PVC. -device_options must use the spelling of -device.
// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_cri -ftarget-register-alloc-mode=cri:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_AOT %s -DDEVICE=cri

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_bmg_g21 -ftarget-register-alloc-mode=bmg-g21:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT_DEVICE %s -DDEVICE=bmg_g21

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:    -fsycl-targets=intel_gpu_bmg_g31 -ftarget-register-alloc-mode=bmg_g31:small %s 2>&1 \
// RUN:   | FileCheck -check-prefix=SMALL_AOT_DEVICE %s -DDEVICE=bmg_g31

// RUN: %clang -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} \
// RUN:   -ftarget-register-alloc-mode=cri:auto,bmg-g21:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=OTHER_DEVICES_JIT %s

// Only PVC gets a GRF mode by default.
// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=intel_gpu_cri \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_PVC %s

// RUN: not %clang -### -fsycl --offload-new-driver \
// RUN:    -fsycl-targets=intel_gpu_cri -ftarget-register-alloc-mode=xe3p:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_FAMILY %s

// RUN: not %clang -### -fsycl --offload-new-driver \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=dg2:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_DEVICE %s

// RUN: not %clang -### -fsycl --offload-new-driver \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=pvc:superlarge %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_MODE %s

// RUN: not %clang -### -fsycl --offload-new-driver \
// RUN:    -fsycl-targets=intel_gpu_pvc -ftarget-register-alloc-mode=dg2:superlarge %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_BOTH %s

// RUN: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=intel_gpu_bdw \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_PVC %s

// TODO: Test fails on Windows due to improper temporary file creation given
//       the -device * value.  Re-enable when this is fixed.
// RUNx: %clangxx -### -fsycl --offload-new-driver -ccc-install-dir %{clang_install_dir} -fsycl-targets=spir64_gen -Xs "-device *" \
// RUNx:          %s 2>&1 \
// RUNx:   | FileCheck -check-prefix=NO_PVC %s

// NO_PVC-NOT: -device_options
// NO_PVC-NOT: -ze-opt-large-register-file

// AUTO_AOT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch={{.*}},kind=sycl,compile-opts=-device_options [[DEVICE]] -ze-intel-enable-auto-large-GRF-mode{{.*}}"

// LARGE_AOT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-device_options pvc -ze-opt-large-register-file"

// SMALL_AOT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-device_options pvc -ze-intel-128-GRF-per-thread"

// LARGE_AOT_DEVICE: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch=[[DEVICE]],kind=sycl,compile-opts=-device_options [[DEVICE]] -ze-opt-large-register-file"

// SMALL_AOT_DEVICE: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch=[[DEVICE]],kind=sycl,compile-opts=-device_options [[DEVICE]] -ze-intel-128-GRF-per-thread"

// DEFAULT_AOT-NOT: -device_options

// MULTIPLE_ARGS_AOT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64_gen-unknown-unknown,arch=pvc,kind=sycl,compile-opts=-device_options pvc -ze-intel-128-GRF-per-thread -device_options pvc -ze-opt-large-register-file"

// AUTO_JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch={{.*}},kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode"

// LARGE_JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file"

// SMALL_JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-128-GRF-per-thread"

// DEFAULT_JIT-NOT: -ftarget-register-alloc-mode=

// MULTIPLE_ARGS_JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-128-GRF-per-thread -ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file"

// OTHER_DEVICES_JIT: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spir64-unknown-unknown,arch=generic,kind=sycl,compile-opts=-ftarget-register-alloc-mode=cri:-ze-intel-enable-auto-large-GRF-mode -ftarget-register-alloc-mode=bmg_g21:-ze-opt-large-register-file"

// BAD_FAMILY: unsupported argument 'xe3p:auto' to option '-ftarget-register-alloc-mode='
// BAD_DEVICE: unsupported argument 'dg2:auto' to option '-ftarget-register-alloc-mode='
// BAD_MODE: unsupported argument 'pvc:superlarge' to option '-ftarget-register-alloc-mode='
// BAD_BOTH: unsupported argument 'dg2:superlarge' to option '-ftarget-register-alloc-mode='
