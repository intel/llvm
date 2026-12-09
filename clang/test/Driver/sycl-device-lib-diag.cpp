/// Test for SYCL device library diagnostic.

// Only run when the SYCL device libraries are not built.  This allows for a
// known environment that does not have the device libraries installed.

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin
// DEFINE: %{clang_dummy_install_dir} = %/S/Inputs/SYCL/dummy/dummy/bin

/// Check for expected device library diagnostic.
// RUN: not %clangxx -fsycl --offload-new-driver %s -ccc-install-dir %{clang_dummy_install_dir} -### 2>&1 \
// RUN:   | FileCheck %s -check-prefix=SYCL-DEVICE-LIB-DIAG
// SYCL-DEVICE-LIB-DIAG: error: cannot find expected SYCL device library 'libsycl-crt.bc'. Pass '--no-offloadlib' to build without the SYCL device libraries
// SYCL-DEVICE-LIB-DIAG: error: cannot find expected SYCL device library 'libc.bc'. Pass '--no-offloadlib' to build without the SYCL device libraries
// SYCL-DEVICE-LIB-DIAG: error: cannot find expected SYCL device library 'libm.bc'. Pass '--no-offloadlib' to build without the SYCL device libraries

// RUN: %clangxx -fsycl --offload-new-driver %s -ccc-install-dir %{clang_install_dir} -### 2>&1 \
// RUN:   | FileCheck %s -check-prefix=SYCL-DEVICE-LIB-NO-DIAG
// SYCL-DEVICE-LIB-NO-DIAG-NOT: cannot find expected SYCL device library
