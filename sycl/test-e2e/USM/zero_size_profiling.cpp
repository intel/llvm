// REQUIRES: aspect-queue_profiling
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

#include <sycl/detail/core.hpp>

#include <sycl/properties/queue_properties.hpp>
#include <sycl/usm.hpp>

#include <cstdint>
#include <iostream>

using namespace sycl;

static int checkEvent(const char *Name, event E) {
  E.wait();
  uint64_t Start = E.get_profiling_info<info::event_profiling::command_start>();
  uint64_t End = E.get_profiling_info<info::event_profiling::command_end>();
  if (Start <= End)
    return 0;
  std::cerr << Name << ": command_end (" << End << ") is before command_start ("
            << Start << ")\n";
  return 1;
}

int main() {
  queue Q{property::queue::enable_profiling()};
  int *Ptr = malloc_device<int>(1, Q);

  event Dep = Q.memset(Ptr, 0, sizeof(int));
  Dep.wait();

  int Failures = 0;
  Failures += checkEvent("memcpy", Q.memcpy(Ptr, Ptr, 0, Dep));
  Failures += checkEvent("copy", Q.copy(Ptr, Ptr, 0, Dep));
  Failures += checkEvent("memset", Q.memset(Ptr, 0, 0, Dep));
  Failures += checkEvent("handler memcpy", Q.submit([&](handler &CGH) {
    CGH.depends_on(Dep);
    CGH.memcpy(Ptr, Ptr, 0);
  }));

  free(Ptr, Q);
  return Failures;
}
