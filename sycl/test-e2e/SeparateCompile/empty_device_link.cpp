// Device pre-linking host-only or kernel-free SYCL inputs must produce an
// object that a host linker can use without linking the SYCL runtime.
// Regression for https://github.com/intel/llvm/issues/23528.
// clang-cl is kept in CL mode, where %clangxx may carry CL-only flags such as
// /EHsc. /MD makes host-only and SYCL objects use the same CRT.
// DEFINE: %{cxx} = %clangxx %if cl_options %{/MD%} %else %{--driver-mode=g++%}
// Preview mode and CL-only %clangxx flags (e.g. /EHsc) are unused without SYCL
// source compilation.
// DEFINE: %{host} = %{cxx} -fno-sycl %if preview-mode || cl_options %{-Wno-unused-command-line-argument%}
// Disable automatic SYCL library dependencies in Windows objects as well.
// DEFINE: %{sycl} = %{cxx} -fsycl -nolibsycl
// DEFINE: %{sycl_link} = %{sycl} -fsycl-link %if preview-mode || cl_options %{-Wno-unused-command-line-argument%}
// RUN: %{host} -c %s -o %t.host.o

// No device inputs, with both offload drivers.
// RUN: %{sycl_link} --no-offload-new-driver %t.host.o -o %t.old.host.link.o
// RUN: %{host} %t.host.o %t.old.host.link.o -o %t.old.host.out
// RUN: %{run-unfiltered-devices} %t.old.host.out
// RUN: %{sycl_link} --offload-new-driver %t.host.o -o %t.new.host.link.o
// RUN: %{host} %t.host.o %t.new.host.link.o -o %t.new.host.out
// RUN: %{run-unfiltered-devices} %t.new.host.out

// Device inputs whose images become empty during post-link processing.
// RUN: %{sycl} --no-offload-new-driver -fgpu-rdc -c %s -o %t.old.sycl.o
// RUN: %{sycl_link} --no-offload-new-driver %t.old.sycl.o -o %t.old.sycl.link.o
// RUN: %{host} %t.old.sycl.o %t.old.sycl.link.o -o %t.old.sycl.out
// RUN: %{run-unfiltered-devices} %t.old.sycl.out
// RUN: %{sycl} --offload-new-driver -fgpu-rdc -c %s -o %t.new.sycl.o
// RUN: %{sycl_link} --offload-new-driver %t.new.sycl.o -o %t.new.sycl.link.o
// RUN: %{host} %t.new.sycl.o %t.new.sycl.link.o -o %t.new.sycl.out
// RUN: %{run-unfiltered-devices} %t.new.sycl.out

// Without RDC, empty images must still produce the container consumed by host
// compilation, while leaving the resulting object free of runtime references.
// RUN: %{sycl} --no-offload-new-driver -fno-gpu-rdc -c %s -o %t.old.nordc.o
// RUN: %{host} %t.old.nordc.o -o %t.old.nordc.out
// RUN: %{run-unfiltered-devices} %t.old.nordc.out
// RUN: %{sycl} --offload-new-driver -fno-gpu-rdc -c %s -o %t.new.nordc.o
// RUN: %{host} %t.new.nordc.o -o %t.new.nordc.out
// RUN: %{run-unfiltered-devices} %t.new.nordc.out
// RUN-IF: ocloc, %{sycl} -fsycl-targets=%{gpu_aot_target} --no-offload-new-driver -fno-gpu-rdc -c %s -o %t.old.aot.nordc.o
// Old model required for below line due to
// https://github.com/intel/llvm/issues/24182.
// RUN-IF: ocloc, %{host} --no-offload-new-driver -Wno-deprecated %t.old.aot.nordc.o -o %t.old.aot.nordc.out
// RUN-IF: ocloc, %{run-unfiltered-devices} %t.old.aot.nordc.out
// RUN-IF: ocloc, %{sycl} -fsycl-targets=%{gpu_aot_target} --offload-new-driver -fno-gpu-rdc -c %s -o %t.new.aot.nordc.o
// RUN-IF: ocloc, %{host} %t.new.aot.nordc.o -o %t.new.aot.nordc.out
// RUN-IF: ocloc, %{run-unfiltered-devices} %t.new.aot.nordc.out

int main() { return 0; }
