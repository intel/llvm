// REQUIRES: aspect-usm_device_allocations
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Zero-area 2D operations are no-ops.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/memcpy2d.hpp>
#include <sycl/properties/queue_properties.hpp>
#include <sycl/usm.hpp>

#include <cassert>

using namespace sycl;

constexpr size_t Pitch = 8;
constexpr size_t Rows = 4;
constexpr size_t Size = Pitch * Rows;

void runZeroSizeOps(queue &Q, int *Dst, const int *Src) {
  for (auto [Width, Height] :
       {std::pair<size_t, size_t>{0, Rows}, {Pitch, 0}}) {
    Q.ext_oneapi_memcpy2d(Dst, Pitch * sizeof(int), Src, Pitch * sizeof(int),
                          Width * sizeof(int), Height)
        .wait();
    Q.ext_oneapi_copy2d(Src, Pitch, Dst, Pitch, Width, Height).wait();
    Q.ext_oneapi_memset2d(Dst, Pitch * sizeof(int), 0, Width * sizeof(int),
                          Height)
        .wait();
    Q.ext_oneapi_fill2d(Dst, Pitch, 7, Width, Height).wait();
  }
}

void test(queue &Q, usm::alloc DstKind) {
  int *Src = malloc_device<int>(Size, Q);
  int *Dst = malloc<int>(Size, Q, DstKind);
  Q.fill(Src, 1, Size).wait();
  Q.fill(Dst, -1, Size).wait();

  runZeroSizeOps(Q, Dst, Src);

  int Host[Size];
  Q.copy(Dst, Host, Size).wait();
  for (int V : Host)
    assert(V == -1 && "zero-area 2D operation modified memory");

  free(Src, Q);
  free(Dst, Q);
}

int main() {
  queue Q;
  queue InOrderQueue{property::queue::in_order{}};
  for (queue *Queue : {&Q, &InOrderQueue}) {
    test(*Queue, usm::alloc::device);
    if (Queue->get_device().has(aspect::usm_host_allocations))
      test(*Queue, usm::alloc::host);
  }
  return 0;
}
