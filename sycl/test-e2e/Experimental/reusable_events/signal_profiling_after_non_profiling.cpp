// REQUIRES: aspect-ext_oneapi_per_event_profiling
// REQUIRES: level_zero_v2_adapter

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Test: An event first signaled on a non-profiling queue has profiling
// information once it is signaled on a profiling queue.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/reusable_events.hpp>

#include <cassert>

namespace syclex = sycl::ext::oneapi::experimental;

int main() {
  sycl::queue q;
  sycl::context ctx = q.get_context();
  sycl::queue profiling_q{
      ctx, q.get_device(), {sycl::property::queue::enable_profiling{}}};

  auto event = syclex::make_event(ctx);

  syclex::enqueue_signal_event(q, event);
  event.wait();

  bool threw_invalid = false;
  try {
    event.get_profiling_info<sycl::info::event_profiling::command_end>();
  } catch (const sycl::exception &e) {
    threw_invalid = e.code() == sycl::errc::invalid;
  }
  assert(threw_invalid);

  syclex::enqueue_signal_event(profiling_q, event);
  event.wait();

  event.get_profiling_info<sycl::info::event_profiling::command_end>();
  return 0;
}
