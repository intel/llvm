// Test SYCL -ftarget-register-alloc-mode

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_AOT %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:small %s 2>&1 \
// RUN:   | FileCheck -check-prefix=SMALL_AOT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:default %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT_AOT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xs "-device pvc" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xsycl-target-backend "-device pvc" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device pvc" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xs "-device 0x0BD5" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xs "-device 12.60.7" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=12.60.7

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -Xs "-device pvc,mtl-s" %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_AOT %} %else %{ -check-prefix=AUTO_AOT %} %s -DDEVICE=pvc

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:small,pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=MULTIPLE_ARGS_AOT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=pvc:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_JIT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_JIT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=pvc:small %s 2>&1 \
// RUN:   | FileCheck -check-prefix=SMALL_JIT %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=pvc:default %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT_JIT %s

// RUN: %clang -### -fsycl --no-offload-new-driver %s 2>&1 \
// RUN:   | FileCheck %if system-windows %{ -check-prefix=DEFAULT_JIT %} %else %{ -check-prefix=AUTO_JIT %} %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=pvc:small,pvc:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=MULTIPLE_ARGS_JIT %s

// Intel GPUs other than PVC. -device_options must use the spelling of -device.
// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=cri:auto \
// RUN:    -Xsycl-target-backend "-device cri" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=AUTO_AOT %s -DDEVICE=cri

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=bmg-g21:large \
// RUN:    -Xsycl-target-backend "-device bmg-g21" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT_DEVICE %s -DDEVICE=bmg-g21

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=bmg_g21:large \
// RUN:    -Xsycl-target-backend "-device pvc,bmg-g21" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT_DEVICE %s -DDEVICE=bmg-g21

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=bmg-g21:large \
// RUN:    -Xsycl-target-backend "-device bmg_g21" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT_DEVICE %s -DDEVICE=bmg_g21

// Each target uses the spelling of its own -device.
// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen,intel_gpu_bmg_g21 \
// RUN:    -ftarget-register-alloc-mode=bmg_g21:large \
// RUN:    -Xsycl-target-backend=spir64_gen "-device bmg-g21" %s 2>&1 \
// RUN:   | FileCheck -check-prefix=MIXED_TARGETS %s

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=intel_gpu_bmg_g21 -ftarget-register-alloc-mode=bmg-g21:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=LARGE_AOT_DEVICE %s -DDEVICE=bmg_g21

// RUN: %clang -### -fsycl --no-offload-new-driver \
// RUN:   -ftarget-register-alloc-mode=cri:auto,bmg-g21:large %s 2>&1 \
// RUN:   | FileCheck -check-prefix=OTHER_DEVICES_JIT %s

// RUN: not %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=xe3p:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_FAMILY %s

// RUN: not %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=dg2:auto %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_DEVICE %s

// RUN: not %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=pvc:superlarge %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_MODE %s

// RUN: not %clang -### -fsycl --no-offload-new-driver \
// RUN:    -fsycl-targets=spir64_gen -ftarget-register-alloc-mode=dg2:superlarge %s 2>&1 \
// RUN:   | FileCheck -check-prefix=BAD_BOTH %s

// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen -Xs "-device bdw" \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_PVC %s

// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen -Xs "-device *" \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_PVC %s

// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen -Xs "-device pvc:mtl-s" \
// RUN:          %s 2>&1 \
// RUN:   | FileCheck -check-prefix=NO_PVC %s

// NO_PVC-NOT: -device_options
// NO_PVC-NOT: -ze-opt-large-register-file

// AUTO_AOT: ocloc{{.*}} "-output"
// AUTO_AOT: -device_options
// AUTO_AOT: [[DEVICE]]
// AUTO_AOT: "-ze-intel-enable-auto-large-GRF-mode"

// LARGE_AOT: ocloc{{.*}} "-output"
// LARGE_AOT: -device_options
// LARGE_AOT: pvc
// LARGE_AOT: "-ze-opt-large-register-file"

// SMALL_AOT: ocloc{{.*}} "-output"
// SMALL_AOT: -device_options
// SMALL_AOT: pvc
// SMALL_AOT: "-ze-intel-128-GRF-per-thread"

// LARGE_AOT_DEVICE: ocloc{{.*}} "-output"
// LARGE_AOT_DEVICE: "-device_options" "[[DEVICE]]" "-ze-opt-large-register-file"

// MIXED_TARGETS: ocloc{{.*}} "-device_options" "bmg-g21" "-ze-opt-large-register-file" "-device" "bmg-g21"
// MIXED_TARGETS: ocloc{{.*}} "-device" "bmg_g21" "-device_options" "bmg_g21" "-ze-opt-large-register-file"

// DEFAULT_AOT-NOT: -device_options

// MULTIPLE_ARGS_AOT: ocloc{{.*}} "-output"
// MULTIPLE_ARGS_AOT: -device_options
// MULTIPLE_ARGS_AOT: pvc
// MULTIPLE_ARGS_AOT: "-ze-intel-128-GRF-per-thread"
// MULTIPLE_ARGS_AOT: -device_options
// MULTIPLE_ARGS_AOT: pvc
// MULTIPLE_ARGS_AOT: "-ze-opt-large-register-file"

// AUTO_JIT: clang-offload-wrapper{{.*}} "-compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode"

// LARGE_JIT: clang-offload-wrapper{{.*}} "-compile-opts=-ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file"

// SMALL_JIT: clang-offload-wrapper{{.*}} "-compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-128-GRF-per-thread"

// DEFAULT_JIT-NOT: -ftarget-register-alloc-mode=

// MULTIPLE_ARGS_JIT: clang-offload-wrapper{{.*}} "-compile-opts=-ftarget-register-alloc-mode=pvc:-ze-intel-128-GRF-per-thread -ftarget-register-alloc-mode=pvc:-ze-opt-large-register-file"

// OTHER_DEVICES_JIT: clang-offload-wrapper{{.*}} "-compile-opts=-ftarget-register-alloc-mode=cri:-ze-intel-enable-auto-large-GRF-mode -ftarget-register-alloc-mode=bmg_g21:-ze-opt-large-register-file"

// BAD_FAMILY: unsupported argument 'xe3p:auto' to option '-ftarget-register-alloc-mode='
// BAD_DEVICE: unsupported argument 'dg2:auto' to option '-ftarget-register-alloc-mode='
// BAD_MODE: unsupported argument 'pvc:superlarge' to option '-ftarget-register-alloc-mode='
// BAD_BOTH: unsupported argument 'dg2:superlarge' to option '-ftarget-register-alloc-mode='
