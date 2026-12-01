// RUN: %{perf_compile} --benchmark-name "sycl.hpp, device syntax-only" -- %{build} -fsycl-device-only -fsyntax-only
// RUN: %{perf_compile} --benchmark-name "sycl.hpp, full build" -- %{build} -o %t.out

#include <sycl/sycl.hpp>

int main() { return 0; }
