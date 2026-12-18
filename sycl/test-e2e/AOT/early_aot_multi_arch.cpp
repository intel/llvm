// Check that a -fno-sycl-rdc object built for two GPU architectures carries
// the device images of both and runs on either device.

// REQUIRES: ocloc, target-spir
// REQUIRES: arch-intel_gpu_acm_g10 || arch-intel_gpu_bmg_g21

// RUN: %clangxx -fsycl -fsycl-targets=intel_gpu_acm_g10,intel_gpu_bmg_g21 -fno-sycl-rdc -c %S/Inputs/simple.cpp -o %t.o
// The object already contains the wrapped device images, so a plain host link
// is enough. On Windows, -fsycl also selects the dynamic C runtime that the
// object was compiled for. This step only links, so compile options such as
// /EHsc on Windows go unused, and -Wno-unused-command-line-argument keeps
// -Werror from failing on them. %sycl_options links the non-preview runtime,
// so preview mode links the preview runtime explicitly.
// RUN: %clangxx -Wno-unused-command-line-argument %if linux %{ %t.o -o %t.out %if preview-mode %{ -lsycl-preview -L%sycl_libs_dir %} %else %{ %sycl_options %} %} %else %{ -fsycl %t.o -o %t.out %}
// RUN: %{run} %t.out
