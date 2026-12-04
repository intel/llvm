// REQUIRES: x86-registered-target

/// Check that IGCA targets given with --offload-arch reach llvm-spirv as
/// --spirv-igca-target=. The driver packages one device image per target with
/// arch=<target>, and clang-linker-wrapper passes that arch to the llvm-spirv
/// invocation for the image if that arch is an IGCA target.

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

/// Driver, device-only SPIR-V output: a non-IGCA arch gets no IGCA target.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=pvc \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DEVICE-ONLY-NO-IGCA \
// RUN:     --implicit-check-not=--spirv-igca-target
// DEVICE-ONLY-NO-IGCA: llvm-spirv

/// Linker wrapper: each image's llvm-spirv invocation gets its own IGCA target.
// RUN: %clang -cc1 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -emit-llvm-bc %s -o %t.dev.bc
// RUN: llvm-offload-binary -o %t.igca.out \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_60r \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_20c
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t.igca.out %s -o %t.igca.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld --dry-run -- -o a.out %t.igca.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPER
// WRAPPER-DAG: llvm-spirv{{.*}} --spirv-igca-target=igca_60r {{.*}}
// WRAPPER-DAG: llvm-spirv{{.*}} --spirv-igca-target=igca_20c {{.*}}

/// Linker wrapper: a single IGCA image gets exactly one IGCA target option.
// RUN: llvm-offload-binary -o %t.single.out \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_60r
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t.single.out %s -o %t.single.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld --dry-run -- -o a.out %t.single.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=WRAPPER-SINGLE
// WRAPPER-SINGLE: llvm-spirv{{.*}} --spirv-igca-target=igca_60r {{.*}}
// WRAPPER-SINGLE-NOT: --spirv-igca-target

/// Linker wrapper: an arch that is not an IGCA target gets no IGCA target. The
/// wrapper does not map real architecture names; the driver does that.
// RUN: llvm-offload-binary -o %t.non-igca.out \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=generic \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=pvc \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=xe-cri \
// RUN:   --image=file=%t.dev.bc,kind=sycl,triple=spir64-unknown-unknown,arch=xe_35.11.0
// RUN: %clang -cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
// RUN:   -fembed-offload-object=%t.non-igca.out %s -o %t.non-igca.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --linker-path=/usr/bin/ld --dry-run -- -o a.out %t.non-igca.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-IGCA \
// RUN:     --implicit-check-not=--spirv-igca-target
// NO-IGCA-COUNT-4: llvm-spirv{{(.exe)?}}"

void foo() {}
