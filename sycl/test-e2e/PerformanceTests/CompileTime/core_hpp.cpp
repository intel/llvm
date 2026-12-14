// RUN: %{perf_compile} --benchmark-name "core.hpp, device syntax-only" -- %{build} -fsycl-device-only -fsyntax-only
// RUN: %{perf_compile} --benchmark-name "core.hpp, full build" -- %{build} -o %t.out

#include <sycl/detail/core.hpp>

int main() { return 0; }
