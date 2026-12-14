/// test behaviors of passing a fat static lib with -fno-sycl-rdc on Windows
// REQUIRES: system-windows

/// Directory holding the compiler resource files, including the SYCL
/// compiler-rt builtins library (libclang_rt.builtins.bc).
// DEFINE: %{resource_dir} = %/S/Inputs/SYCL/lib/clang/resource_dir

/// Compiler will try to find clang-offload-bundler tool in directory
/// specified with '-ccc-install-dir', so create a simulated installation
/// in temporary directory and copy clang-offload-bundler and all dummy
/// devicelib files there.
// RUN: rm -rf %t && mkdir -p %t/bin
// RUN: cp -R %S/Inputs/SYCL/lib %t/lib
// RUN: cp %llvmshlibdir/../bin/clang-offload-bundler.exe %t/bin/
// DEFINE: %{clang_install_dir} = %/t/bin

// Build a fat static lib that will be used for all tests
// RUN: echo "void foo(void) {}" > %t1.cpp
// RUN: %clangxx -target x86_64-pc-windows-msvc -fsycl %t1.cpp -c -o %t1_bundle.o
// RUN: llvm-ar cr %t_lib.a %t1_bundle.o
// RUN: %clang -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=off -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=auto -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=per_kernel -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=per_source -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang_cl -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=off -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang_cl -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=auto -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang_cl -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=per_kernel -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// RUN: %clang_cl -### -fsycl -fno-sycl-rdc -fsycl-instrument-device-code -fsycl-device-code-split=per_source -ccc-install-dir %{clang_install_dir} -resource-dir=%{resource_dir} %t_lib.a 2>&1 -ccc-print-phases | FileCheck %s
// CHECK: 0: input, "[[INPUT:.+\.a]]", object, (host-sycl)
// CHECK: 1: input, "[[INPUT]]", archive
// CHECK: 2: clang-offload-unbundler, {1}, tempfilelist
// CHECK: 3: spirv-to-ir-wrapper, {2}, tempfilelist, (device-sycl)
// CHECK: 4: input, "{{.*}}libsycl-crt.bc", ir, (device-sycl)
// CHECK: 11: input, "{{.*}}libc.bc", ir, (device-sycl)
// CHECK: 12: input, "{{.*}}libm.bc", ir, (device-sycl)
// CHECK: 13: input, "{{.*}}libclang_rt.builtins.bc", ir, (device-sycl)
// CHECK: 14: linker, {4, {{.*}}, 13}, ir, (device-sycl)
// CHECK: 15: linker, {3, 14}, ir, (device-sycl)
// CHECK: 16: foreach, {3, 15}, ir, (device-sycl)
// CHECK: 17: file-table-tform, {3, 16}, tempfilelist, (device-sycl)
// CHECK: 18: sycl-post-link, {17}, tempfiletable, (device-sycl)
// CHECK: 19: foreach, {17, 18}, tempfiletable, (device-sycl)
// CHECK: 20: file-table-tform, {19}, tempfilelist, (device-sycl)
// CHECK: 21: file-table-tform, {19}, tempfilelist, (device-sycl)
// CHECK: 22: foreach, {17, 21}, tempfilelist, (device-sycl)
// CHECK: 23: file-table-tform, {22}, tempfilelist, (device-sycl)
// CHECK: 24: llvm-spirv, {23}, tempfilelist, (device-sycl)
// CHECK: 25: file-table-tform, {20, 24}, tempfiletable, (device-sycl)
// CHECK: 26: clang-offload-wrapper, {25}, object, (device-sycl)
// CHECK: 27: offload, "device-sycl (spir64-unknown-unknown)" {26}, object
// CHECK: 28: linker, {0, 27}, image, (host-sycl)
