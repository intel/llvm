// Test passing of -Xarch_<arch> <option> to SYCL offload compilations.

// Verify that -Xarch_spirv64 forwards options to the SYCL device compilation
// and check what is passed to clang-linker-wrapper via --device-compiler=.
// For SYCL SPIR-V targets, compile options are already serialized in the
// device image, so -O3 is not forwarded via --device-compiler= (intel/llvm
// 9bec7a5f9549).
// RUN: %clang -fsycl --offload-new-driver --offload-targets=spirv64-unknown-unknown -Xarch_spirv64 -O3 -### %s 2>&1 \
// RUN: | FileCheck -check-prefix=SYCL-DEVICE-O3 %s
// SYCL-DEVICE-O3: "-triple" "spirv64-unknown-unknown" "-aux-triple" "{{.*}}" "-O3"{{.*}} "-fsycl-is-device"
// SYCL-DEVICE-O3: {{"[^"]*clang-linker-wrapper[^"]*"}}
// SYCL-DEVICE-O3-NOT: "--device-compiler=spirv64-unknown-unknown=-O3"

// Verify that `-Xarch_spirv64` forwards libraries to the device linker.
// RUN: %clang -fsycl --offload-new-driver --offload-targets=spirv64-unknown-unknown -Xarch_spirv64 -Wl,-lfoo -### %s 2>&1 \
// RUN: | FileCheck -check-prefix=DEVICE-LINKER %s
// DEVICE-LINKER: {{"[^"]*clang-linker-wrapper[^"]*".* "--device-linker=spirv64-unknown-unknown=-lfoo"}}
