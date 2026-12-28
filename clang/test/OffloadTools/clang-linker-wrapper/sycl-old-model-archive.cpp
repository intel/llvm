// REQUIRES: system-linux, x86-registered-target, spirv-to-ir-wrapper, sycl-post-link

// Check that old offload model device code in a static library, which has no
// arch, is linked into the image of a new offload model object, which has the
// arch "generic", for the same target.

// RUN: %clang_cc1 -fsycl-is-device -disable-llvm-passes -triple=spir64-unknown-unknown -DNAME=new_kernel %s -emit-llvm-bc -o %t.new.bc
// RUN: %clang_cc1 -fsycl-is-device -disable-llvm-passes -triple=spir64-unknown-unknown -DNAME=old_kernel %s -emit-llvm-bc -o %t.old.bc
// RUN: %clang_cc1 -fsycl-is-device -disable-llvm-passes -triple=spir64_gen-unknown-unknown -DNAME=gen_kernel %s -emit-llvm-bc -o %t.gen.bc
// RUN: llvm-offload-binary -o %t.fat --image=file=%t.new.bc,kind=sycl,triple=spir64-unknown-unknown,arch=generic
// RUN: %clang_cc1 -DMAIN %s -triple=x86_64-unknown-linux-gnu -emit-obj -fembed-offload-object=%t.fat -o %t.main.o
// RUN: %clang_cc1 -x c++ /dev/null -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.host.o
// RUN: clang-offload-bundler -type=o -targets=host-x86_64-unknown-linux-gnu,sycl-spir64-unknown-unknown -input=%t.host.o -input=%t.old.bc -output=%t.old.o
// RUN: clang-offload-bundler -type=o -targets=host-x86_64-unknown-linux-gnu,sycl-spir64_gen-unknown-unknown -input=%t.host.o -input=%t.gen.bc -output=%t.gen.o
// RUN: rm -f %t.a && llvm-ar rc %t.a %t.old.o %t.gen.o
// RUN: touch %t.devicelib.bc
// RUN: clang-linker-wrapper --print-wrapped-module --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   -sycl-post-link-options=-split=auto -sycl-post-link-options=-symbols \
// RUN:   -sycl-post-link-options=-properties --linker-path=/usr/bin/ld \
// RUN:   %t.main.o %t.a -o %t.out 2>&1 \
// RUN:   | FileCheck %s --implicit-check-not=gen_kernel

// CHECK-DAG: @__sycl_offload_entry_name{{.*}} c"_ZTSZ3foovE10new_kernel\00"
// CHECK-DAG: @__sycl_offload_entry_name{{.*}} c"_ZTSZ3foovE10old_kernel\00"

// Check that the old offload model device code is linked only into its own image
// when all SYCL device code comes from static libraries.

// RUN: %clang_cc1 -DMAIN %s -triple=x86_64-unknown-linux-gnu -emit-obj -o %t.nodevice.o
// RUN: %clang_cc1 -x c++ /dev/null -triple=x86_64-unknown-linux-gnu -emit-obj -fembed-offload-object=%t.fat -o %t.new.o
// RUN: rm -f %t.new.a %t.old.a && llvm-ar rc %t.new.a %t.new.o && llvm-ar rc %t.old.a %t.old.o
// RUN: clang-linker-wrapper --print-wrapped-module --host-triple=x86_64-unknown-linux-gnu \
// RUN:   --bitcode-library=spir64-unknown-unknown=%t.devicelib.bc \
// RUN:   -sycl-post-link-options=-split=auto -sycl-post-link-options=-symbols \
// RUN:   -sycl-post-link-options=-properties --linker-path=/usr/bin/ld \
// RUN:   %t.nodevice.o %t.new.a %t.old.a -o %t.archives.out > %t.archives.txt 2>&1
// RUN: FileCheck %s --check-prefix=NEW --input-file=%t.archives.txt
// RUN: FileCheck %s --check-prefix=OLD --input-file=%t.archives.txt

// NEW: @__sycl_offload_entry_name{{.*}} c"_ZTSZ3foovE10new_kernel\00"
// OLD: @__sycl_offload_entry_name{{.*}} c"_ZTSZ3foovE10old_kernel\00"
// OLD-NOT: @__sycl_offload_entry_name{{.*}} c"_ZTSZ3foovE10old_kernel\00"

#ifdef MAIN
extern "C" {
// Stubs of the runtime functions that the wrapped host code calls.
void __sycl_register_lib(void *) {}
void __sycl_unregister_lib(void *) {}
int atexit(void (*)()) { return 0; }
}
int main() {}
#else
template <typename Name, typename Func>
__attribute__((sycl_kernel)) void kernel(const Func &F) {
  F();
}
void foo() {
  kernel<class NAME>([]() {});
}
#endif
