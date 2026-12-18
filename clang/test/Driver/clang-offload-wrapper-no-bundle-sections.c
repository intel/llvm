// Check that -no-bundle-sections keeps device images out of offload bundle
// sections and sets the data layout of the host, so that the host compilation
// can link in the wrapper module.

// RUN: echo 'Content of device file' > %t.dev

// RUN: clang-offload-wrapper -o %t.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64 %t.dev
// RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=BUNDLE --implicit-check-not="target datalayout"
// BUNDLE: section "__CLANG_OFFLOAD_BUNDLE__sycl-spir64"

// RUN: clang-offload-wrapper -no-bundle-sections -o %t.linux.bc -host=x86_64-unknown-linux-gnu -kind=sycl -target=spir64 %t.dev
// RUN: llvm-dis %t.linux.bc -o - | FileCheck %s --check-prefix=LINUX --implicit-check-not=__CLANG_OFFLOAD_BUNDLE__
// LINUX: target datalayout = "e-m:e-

// RUN: clang-offload-wrapper -no-bundle-sections -o %t.windows.bc -host=x86_64-pc-windows-msvc -kind=sycl -target=spir64 %t.dev
// RUN: llvm-dis %t.windows.bc -o - | FileCheck %s --check-prefix=WINDOWS --implicit-check-not=__CLANG_OFFLOAD_BUNDLE__
// WINDOWS: target datalayout = "e-m:w-
