// Check the per-translation-unit __sycl_registerlib_<id> reference that SYCL
// host code generation emits. The id is the translation unit's
// -fsycl-unique-prefix, which the driver generates. The SYCL device link
// defines it.

// RUN: touch %t.o

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --offload-new-driver -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.o %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.o %s -o - | FileCheck %s

// The old offloading model only emits it if the device bitcode has symbols, as
// an object without device code may be linked without a device link.
// RUN: echo 'define void @f() { ret void }' | llvm-as -o %t.old.dev.bc
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fno-gpu-rdc -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.old.dev.bc %s -o - | FileCheck %s
// RUN: echo 'target datalayout = "e"' | llvm-as -o %t.old.empty.bc
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fno-gpu-rdc -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.old.empty.bc %s -o - | FileCheck %s --check-prefix=OLD
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fgpu-rdc -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.old.empty.bc %s -o - | FileCheck %s --check-prefix=OLD

// Nor if the device compilation left the integration header empty, as then
// there are no kernels, such as for a library of SYCL_EXTERNAL functions whose
// host code is also linked into a host-only binary. The new offloading model
// still emits it.
// RUN: rm -f %t.empty-header.h && touch %t.empty-header.h
// RUN: echo '// kernels' > %t.header.h
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fno-gpu-rdc -fsycl-unique-prefix=uid42 -include-internal-header %t.empty-header.h -emit-llvm -fembed-offload-object=%t.old.dev.bc %s -o - | FileCheck %s --check-prefix=OLD
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fgpu-rdc -fsycl-unique-prefix=uid42 -include-internal-header %t.empty-header.h -emit-llvm -fembed-offload-object=%t.old.dev.bc %s -o - | FileCheck %s --check-prefix=OLD
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -fgpu-rdc -fsycl-unique-prefix=uid42 -include-internal-header %t.header.h -emit-llvm -fembed-offload-object=%t.old.dev.bc %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --offload-new-driver -fsycl-unique-prefix=uid42 -include-internal-header %t.empty-header.h -emit-llvm -fembed-offload-object=%t.o %s -o - | FileCheck %s

// With LTO, the reference is only emitted with the new offloading model, as
// clang-offload-wrapper never sees the old one's host bitcode to define it, see
// https://github.com/intel/llvm/issues/24022.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --offload-new-driver -flto=full -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.o %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --no-offload-new-driver -flto=thin -fsycl-unique-prefix=uid42 -emit-llvm -fembed-offload-object=%t.o %s -o - | FileCheck %s --check-prefix=OLD

// Nor when the module embeds its device binary (-fno-sycl-rdc), as it then
// registers the binary itself.
// RUN: echo -n 'FAKE_SYCL_DEVICE_IMAGE' > %t.bin
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsycl-is-host --offload-new-driver -foffload-include-binary %t.bin -fsycl-unique-prefix=uid42 -emit-llvm %s -o - | FileCheck %s --check-prefix=EMBED --implicit-check-not=__sycl_registerlib_

// CHECK: @llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @__sycl_registerlib_ctor, ptr null }]
// CHECK: declare void @__sycl_registerlib_uid42()
// CHECK: define internal void @__sycl_registerlib_ctor()
// CHECK-NEXT: entry:
// CHECK-NEXT: call void @__sycl_registerlib_uid42()
// CHECK-NEXT: ret void

// OLD-NOT: __sycl_registerlib_

// EMBED: @.sycl_offloading.binary

void foo() {}
