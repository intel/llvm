/// -Xs<arg> implies a leading '-', so "-Xsdevice pvc" and -Xs "-device pvc"
/// mean the same. Check that the driver finds the -device in every form.

/// The PVC device selects the default register allocation mode. The default
/// depends on the host target, so use a fixed one.
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:   --target=x86_64-unknown-linux-gnu -Xs "-device pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:   --target=x86_64-unknown-linux-gnu "-Xsdevice pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:   --target=x86_64-unknown-linux-gnu -Xs -device -Xs pvc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:   --target=x86_64-unknown-linux-gnu -Xsdevice -Xs pvc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PVC
// PVC: ocloc{{.*}} "-device_options" "pvc" "-ze-intel-enable-auto-large-GRF-mode"

/// A -device conflicts with an intel_gpu_* target.
// RUN: not %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_dg2_g10 -Xs "-device pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TARGET
// RUN: not %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_dg2_g10 "-Xsdevice pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TARGET
// RUN: not %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_dg2_g10 -Xsdevice -Xs pvc %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TARGET
// TARGET: error: unsupported option '-device' for target 'intel_gpu_acm_g10'

/// The -device does not have to come first in the value.
// RUN: not %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_dg2_g10 -Xs "-foo -device pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TARGET
// RUN: not %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_dg2_g10 "-Xsfoo -device pvc" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TARGET

/// -device_options is a different option and does not conflict.
// RUN: %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -Xs "-device_options pvc -foo" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-OPTIONS --implicit-check-not=error:
// RUN: %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -Xsdevice_options -Xs pvc -Xsfoo %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-OPTIONS --implicit-check-not=error:
// DEVICE-OPTIONS: ocloc{{.*}} "-device_options" "pvc" "-foo"

/// Other options reach the backend unchanged, and the same in every form.
// RUN: %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -XsDFOO -XsDBAR %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PASS-GPU-OLD
// RUN: %clangxx -### -fsycl --no-offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -Xs "-DFOO -DBAR" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PASS-GPU-OLD
// PASS-GPU-OLD: ocloc{{.*}} "-DFOO" "-DBAR"

// RUN: %clangxx -### -fsycl --offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -XsDFOO -XsDBAR %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PASS-GPU-NEW
// RUN: %clangxx -### -fsycl --offload-new-driver \
// RUN:   -fsycl-targets=intel_gpu_pvc -Xs "-DFOO -DBAR" %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PASS-GPU-NEW
// PASS-GPU-NEW: clang-linker-wrapper
// PASS-GPU-NEW-SAME: --ocloc-options=-DFOO"
// PASS-GPU-NEW-SAME: --ocloc-options=-DBAR"

// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64 \
// RUN:   -XsDFOO -XsDBAR %s 2>&1 | FileCheck %s --check-prefix=PASS-JIT-OLD
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64 \
// RUN:   -Xs "-DFOO -DBAR" %s 2>&1 | FileCheck %s --check-prefix=PASS-JIT-OLD
// PASS-JIT-OLD: clang-offload-wrapper{{.*}} "-compile-opts={{.*}}-DFOO -DBAR"

// RUN: %clangxx -### -fsycl --offload-new-driver -fsycl-targets=spir64 \
// RUN:   -XsDFOO -XsDBAR %s 2>&1 | FileCheck %s --check-prefix=PASS-JIT-NEW
// RUN: %clangxx -### -fsycl --offload-new-driver -fsycl-targets=spir64 \
// RUN:   -Xs "-DFOO -DBAR" %s 2>&1 | FileCheck %s --check-prefix=PASS-JIT-NEW
// PASS-JIT-NEW: clang-linker-wrapper
// PASS-JIT-NEW-SAME: --jit-compiler-options=-DFOO"
// PASS-JIT-NEW-SAME: --jit-compiler-options=-DBAR"
