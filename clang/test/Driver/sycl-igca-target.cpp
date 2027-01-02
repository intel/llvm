// REQUIRES: x86-registered-target

/// Check that IGCA targets given with --offload-arch reach llvm-spirv as
/// --spirv-igca-target=. The driver packages one device image per target with
/// arch=<target>. The clang-linker-wrapper side is tested under
/// OffloadTools/clang-linker-wrapper.

/// Driver: each IGCA target becomes the arch= of its own device image.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 \
// RUN:   --offload-arch=igca_60r,igca_20c -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DRIVER
// DRIVER-NOT: {{error|warning}}:
// DRIVER: llvm-offload-binary
// DRIVER-DAG: triple=spir64-unknown-unknown,arch=igca_60r,kind=sycl
// DRIVER-DAG: triple=spir64-unknown-unknown,arch=igca_20c,kind=sycl

/// Driver: a single IGCA target produces a single device image.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 \
// RUN:   --offload-arch=igca_60r -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DRIVER-SINGLE
// DRIVER-SINGLE-NOT: {{error|warning}}:
// DRIVER-SINGLE: llvm-offload-binary
// DRIVER-SINGLE-SAME: triple=spir64-unknown-unknown,arch=igca_60r,kind=sycl
// DRIVER-SINGLE-NOT: arch=igca_

/// Driver, device-only SPIR-V output: the driver runs llvm-spirv itself, so it
/// must pass each IGCA target on.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=igca_60r,igca_20c \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-ONLY
// DEVICE-ONLY-DAG: llvm-spirv{{.*}} "--spirv-igca-target=igca_60r"
// DEVICE-ONLY-DAG: llvm-spirv{{.*}} "--spirv-igca-target=igca_20c"

/// Driver, device-only SPIR-V output: an Intel GPU is compiled for its IGCA
/// target, so llvm-spirv gets that target.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=xe-pvc \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-ONLY-GPU
// DEVICE-ONLY-GPU: llvm-spirv{{.*}} "--spirv-igca-target=igca_20ca"

/// Driver, device-only SPIR-V output: a non-IGCA arch gets no IGCA target.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=generic \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-ONLY-NO-IGCA \
// RUN:     --implicit-check-not=--spirv-igca-target
// DEVICE-ONLY-NO-IGCA: llvm-spirv
