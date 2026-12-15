// RUN: %{build} -Wno-error=unused-command-line-argument -fsycl-instrument-device-code -o %t.out
// RUN: %{run} %t.out
// Memory orders are passed to the kernel as arguments.
// RUN: %{build} -DRUNTIME_ORDER -Wno-error=unused-command-line-argument -fsycl-instrument-device-code -o %t.rt.out
// RUN: %{run} %t.rt.out
// Also check unoptimized code, where the annotations are inserted into SYCL
// atomic helpers instead of the kernel.
// RUN: %{build} -O0 -DRUNTIME_ORDER -Wno-error=unused-command-line-argument -fsycl-instrument-device-code -o %t.rt.O0.out
// RUN: %{run} %t.rt.O0.out

// This test checks that the instrumented program runs correctly. The annotation
// output is checked by:
// llvm/test/Transforms/SPIRITTAnnotations/itt_atomic_mem_order.ll.

#include "sycl/atomic_ref.hpp"
#include "sycl/detail/core.hpp"

using namespace sycl;

int main() {
  queue q{};

#ifdef RUNTIME_ORDER
  memory_order LoadOrder = memory_order::acquire;
  memory_order StoreOrder = memory_order::release;
#else
  constexpr memory_order LoadOrder = memory_order::relaxed;
  constexpr memory_order StoreOrder = memory_order::relaxed;
#endif

  int source = 42;
  int target = 0;
  {
    buffer<int> source_buf(&source, 1);
    buffer<int> target_buf(&target, 1);

    // Ensure that a simple kernel gets run when instrumented with
    // ITT start/finish annotations and ITT atomic start/finish annotations.
    q.submit([&](handler &cgh) {
      auto source_acc =
          source_buf.template get_access<access_mode::read_write>(cgh);
      auto target_acc =
          target_buf.get_access(cgh, sycl::write_only, sycl::no_init);
      cgh.single_task<class simple_atomic_kernel>([=]() {
        auto source_atomic =
            atomic_ref<int, memory_order::relaxed, memory_scope::device,
                       access::address_space::global_space>(source_acc[0]);
        // Store source value into target
        target_acc[0] = source_atomic.load(LoadOrder);
        // Nullify source
        source_atomic.store(0, StoreOrder);
      });
    });
  }

  return (target == 42 && source == 0) ? 0 : 1;
}
