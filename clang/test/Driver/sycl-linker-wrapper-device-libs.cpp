/// Check the options that tell clang-linker-wrapper which default SYCL device
/// libraries to link into device code compiled with the old offloading model,
/// and where to find them.

// UNSUPPORTED: system-windows
// DEFINE: %{link} = %clangxx -fsycl --offload-new-driver %s -### -ccc-install-dir %/S/Inputs/SYCL/bin -resource-dir=%/S/Inputs/SYCL/lib/clang/resource_dir

/// All the default libraries are linked by default.
// RUN: %{link} 2>&1 | FileCheck %s --check-prefix=DEFAULT
// DEFAULT: clang-linker-wrapper
// DEFAULT-SAME: "-sycl-device-library-location={{[^"]*}}/lib/dpcpp-{{[0-9]+}}/sycl"
// DEFAULT-SAME: "-sycl-compiler-rt-dir={{[^"]*}}/resource_dir/lib/spirv64-unknown-unknown"
// DEFAULT-SAME: "-sycl-libc-dir={{[^"]*}}/lib/spirv64-unknown-unknown"
// DEFAULT-NOT: "--sycl-no-offloadlib"
// DEFAULT-NOT: "--sycl-no-instrument-device-code"
// DEFAULT-NOT: "--sycl-device-sanitizer=

// RUN: %{link} --no-offloadlib 2>&1 | FileCheck %s --check-prefix=NO-OFFLOADLIB
// RUN: %{link} --no-offloadlib --offloadlib 2>&1 | FileCheck %s --check-prefix=DEFAULT
// NO-OFFLOADLIB: clang-linker-wrapper{{.*}} "--sycl-no-offloadlib"

// RUN: %{link} -fno-sycl-instrument-device-code 2>&1 | FileCheck %s --check-prefix=NO-ITT
// RUN: %{link} -fno-sycl-instrument-device-code -fsycl-instrument-device-code 2>&1 | FileCheck %s --check-prefix=DEFAULT
// NO-ITT: clang-linker-wrapper{{.*}} "--sycl-no-instrument-device-code"

/// The device sanitizer is enabled by -fsanitize= or by forwarding it to the
/// device compilation.
// RUN: %{link} -fsanitize=address 2>&1 | FileCheck %s --check-prefix=ASAN
// RUN: %{link} -Xsycl-target-frontend -fsanitize=address 2>&1 | FileCheck %s --check-prefix=ASAN
// RUN: %{link} -Xsycl-target-frontend=spir64 -fsanitize=address 2>&1 | FileCheck %s --check-prefix=ASAN
// RUN: %{link} -Xarch_device -fsanitize=address 2>&1 | FileCheck %s --check-prefix=ASAN
// RUN: %{link} -Xarch_device -fsanitize=memory 2>&1 | FileCheck %s --check-prefix=MSAN
// RUN: %{link} -Xarch_device -fsanitize=thread 2>&1 | FileCheck %s --check-prefix=TSAN
// ASAN: clang-linker-wrapper{{.*}} "--sycl-device-sanitizer=address"
// MSAN: clang-linker-wrapper{{.*}} "--sycl-device-sanitizer=memory"
// TSAN: clang-linker-wrapper{{.*}} "--sycl-device-sanitizer=thread"

/// A disabled sanitizer, a host only one and one without a device library
/// are not forwarded.
// RUN: %{link} -fsanitize=address -fno-sanitize=address 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: %{link} -Xarch_host -fsanitize=address 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: %{link} -fsanitize=undefined 2>&1 | FileCheck %s --check-prefix=DEFAULT

/// The options do not depend on the SYCL targets of the link: the linked
/// objects can hold SPIR device code whatever they are.
// RUN: %{link} -fsycl-targets=nvptx64-nvidia-cuda -nocudalib -fno-sycl-libspirv --no-offloadlib -fno-sycl-instrument-device-code -fsanitize=address 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NVPTX
// NVPTX: clang-linker-wrapper
// NVPTX-SAME: "--sycl-no-offloadlib"
// NVPTX-SAME: "--sycl-no-instrument-device-code"
// NVPTX-SAME: "--sycl-device-sanitizer=address"
// NVPTX-SAME: "-sycl-compiler-rt-dir={{[^"]*}}/resource_dir/lib/spirv64-unknown-unknown"
// NVPTX-SAME: "-sycl-libc-dir={{[^"]*}}/lib/spirv64-unknown-unknown"
