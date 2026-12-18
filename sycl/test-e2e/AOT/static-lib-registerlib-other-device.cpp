// Link a static library member whose device code is only for intel_gpu_dg2.
// For intel_gpu_bmg_g21, the device link doesn't include its device code, so
// nothing defines its __sycl_registerlib_<unique_identifier> function and the
// link fails, instead of the dg2 kernel silently missing at run time.

// REQUIRES: ocloc, target-spir, linux

// RUN: %clangxx -fsycl -fsycl-targets=intel_gpu_dg2 -c %S/Inputs/static-lib-registerlib-dg2.cpp -o %t.dg2.o
// RUN: rm -f %t.a
// RUN: llvm-ar crv %t.a %t.dg2.o

// RUN: not %clangxx -fsycl -fsycl-targets=intel_gpu_bmg_g21 -Wno-error=sycl-target %s %t.a -o %t.bmg.exe 2>&1 | FileCheck %s
// CHECK: {{undefined (reference to|symbol:).*}}__sycl_registerlib_

// RUN: %clangxx -fsycl -fsycl-targets=intel_gpu_dg2 %s %t.a -o %t.dg2.exe
// RUN: %if gpu-intel-dg2 %{ %{run} %t.dg2.exe %}

#include <sycl/detail/core.hpp>

#include <cstddef>
#include <iostream>

#include "Inputs/static-lib-registerlib.hpp"

int main() {
  constexpr std::size_t N = 8;
  std::size_t Out[N] = {};
  run_dg2(Out, N);
  for (std::size_t I = 0; I < N; ++I)
    if (Out[I] != I + DG2Offset) {
      std::cout << "fail: Out[" << I << "] == " << Out[I] << "\n";
      return 1;
    }
  std::cout << "pass\n";
  return 0;
}
