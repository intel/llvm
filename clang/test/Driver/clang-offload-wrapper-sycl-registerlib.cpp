// REQUIRES: x86-registered-target

// Check that clang-offload-wrapper defines the __sycl_registerlib_<id>
// functions referenced by -kind=host inputs, including archive members, that
// are not bundled, have device code for a wrapped target, or have a final
// device image.

// RUN: echo 'Content of device file' > %t.dev
// RUN: %clang --target=x86_64-unknown-linux-gnu -c -Xclang -fsycl-is-host -Xclang -fsycl-unique-prefix=plain -Xclang -fembed-offload-object=%t.dev %s -o %t.plain.o
// RUN: %clang --target=x86_64-unknown-linux-gnu -c -Xclang -fsycl-is-host -Xclang -fsycl-unique-prefix=jit -Xclang -fembed-offload-object=%t.dev %s -o %t.jit.host.o
// RUN: %clang --target=x86_64-unknown-linux-gnu -c -Xclang -fsycl-is-host -Xclang -fsycl-unique-prefix=gen -Xclang -fembed-offload-object=%t.dev %s -o %t.gen.host.o
// RUN: clang-offload-bundler -type=o -targets=host-x86_64-unknown-linux-gnu,sycl-spir64-unknown-unknown -input=%t.jit.host.o -input=%t.dev -output=%t.jit.o
// RUN: clang-offload-bundler -type=o -targets=host-x86_64-unknown-linux-gnu,sycl-spir64_gen-unknown-unknown-pvc -input=%t.gen.host.o -input=%t.dev -output=%t.gen.o
// RUN: rm -f %t.a && llvm-ar rc %t.a %t.jit.o %t.gen.o
// RUN: echo '[Code|Symbols|Properties]' > %t.empty.table
// RUN: cp %t.empty.table %t.table
// RUN: echo '%t.dev||' >> %t.table

// RUN: clang-offload-wrapper -o %t.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64 %t.dev -kind=host %t.plain.o -kind=host %t.a
// RUN: llvm-dis %t.bc -o - | FileCheck %s --implicit-check-not=__sycl_registerlib_gen
// RUN: clang-offload-wrapper -o %t.gen.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64_gen -batch %t.table -kind=host %t.a
// RUN: llvm-dis %t.gen.bc -o - | FileCheck %s --check-prefix=GEN --implicit-check-not=__sycl_registerlib_jit --implicit-check-not=__sycl_registerlib_plain
// Device code for another device of the same triple isn't linked.
// RUN: clang-offload-wrapper -o %t.bmg.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64_gen -batch %t.table -target=spir64_gen-unknown-unknown -arch=bmg_g21 -kind=host %t.a
// RUN: llvm-dis %t.bmg.bc -o - | FileCheck %s --check-prefix=NONE
// The archive is passed for both bmg_g21 and pvc. The pvc object's device code
// is unbundled for pvc, so its function is defined.
// RUN: clang-offload-wrapper -o %t.multi.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64_gen -batch %t.table -target=spir64_gen-unknown-unknown -arch=bmg_g21 -kind=host %t.a -target=spir64_gen-unknown-unknown -arch=pvc -kind=host %t.a
// RUN: llvm-dis %t.multi.bc -o - | FileCheck %s --check-prefix=GEN --implicit-check-not=__sycl_registerlib_jit

// The functions are still defined if there are no device images, e.g. when
// sycl-post-link produced no modules because the code has no kernels.
// RUN: clang-offload-wrapper -o %t.empty.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64 -batch %t.empty.table -kind=host %t.plain.o -kind=host %t.a
// RUN: llvm-dis %t.empty.bc -o - | FileCheck %s --implicit-check-not=__sycl_registerlib_gen

// Final device images (_image bundles) from the early device link of AOT
// targets with -fno-sycl-rdc are already wrapped and are linked as is, so their
// functions are defined even if their target isn't being wrapped.
// RUN: %clang --target=x86_64-unknown-linux-gnu -c -Xclang -fsycl-is-host -Xclang -fsycl-unique-prefix=image -Xclang -fembed-offload-object=%t.dev %s -o %t.image.host.o
// RUN: clang-offload-bundler -type=o -targets=host-x86_64-unknown-linux-gnu,sycl-spir64_gen_image-unknown-unknown -input=%t.image.host.o -input=%t.dev -output=%t.image.o
// Even if the driver is only given objects with final device images, it
// still calls clang-offload-wrapper with -kind=sycl -target=spir64 and an
// empty table.
// RUN: clang-offload-wrapper -o %t.image.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64 -batch %t.empty.table -kind=host %t.image.o
// RUN: llvm-dis %t.image.bc -o - | FileCheck %s --check-prefix=IMAGE

// On COFF the functions are dllexport, so that a non-SYCL link can resolve the
// references against a SYCL DLL that defines them.
// RUN: %clang --target=x86_64-pc-windows-msvc -c -Xclang -fsycl-is-host -Xclang -fsycl-unique-prefix=coff -Xclang -fembed-offload-object=%t.dev %s -o %t.coff.obj
// RUN: clang-offload-wrapper -o %t.coff.bc -host=x86_64-pc-windows-msvc -kind=sycl -target=spir64 %t.dev -kind=host %t.coff.obj
// RUN: llvm-dis %t.coff.bc -o - | FileCheck %s --check-prefix=COFF
// RUN: %clang --target=x86_64-pc-windows-msvc -c %t.coff.bc -o %t.wrapper.obj
// RUN: llvm-readobj --coff-directives %t.wrapper.obj | FileCheck %s --check-prefix=COFF-OBJ

// CHECK-DAG: define weak void @__sycl_registerlib_plain() comdat
// CHECK-DAG: define weak void @__sycl_registerlib_jit() comdat
// GEN: define weak void @__sycl_registerlib_gen() comdat
// IMAGE: define weak void @__sycl_registerlib_image() comdat
// NONE-NOT: __sycl_registerlib_
// COFF: define weak dllexport void @__sycl_registerlib_coff() comdat
// COFF-OBJ: /EXPORT:__sycl_registerlib_coff

void foo() {}
