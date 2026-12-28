// RUN: %clangxx %fsycl-host-only -O2 %s -o %t17.out
// RUN: %t17.out
// RUN: %clangxx %fsycl-host-only -std=c++20 -O2 %s -o %t20.out
// RUN: %t20.out
// RUN: %if windows %{ cl /nologo /std:c++17 /Zc:__cplusplus /MD /EHsc /I%sycl_include /c %s /Fo%t.obj %}

// Copies of a host atomic_ref must operate on the original object, including
// when the referenced value is a pointer or a non-builtin floating-point type.
#include <sycl/atomic_ref.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/half_type.hpp>

#include <cassert>

template <typename T>
using AtomicRef = sycl::atomic_ref<T, sycl::memory_order::acq_rel,
                                   sycl::memory_scope::system>;

template <typename T> void checkScalar() {
  alignas(AtomicRef<T>::required_alignment) T Value{1};
  {
    const AtomicRef<T> Ref(Value);
    const auto Copy = Ref;
    assert(Copy.load() == T{1});
    Ref.store(T{2});
    assert(Copy.exchange(T{3}) == T{2});
    T Expected{1};
    assert(!Ref.compare_exchange_weak(Expected, T{4}));
    assert(Expected == T{3});
    assert(Copy.compare_exchange_strong(Expected, T{4}));
    assert(Ref.fetch_add(T{2}) == T{4});
    assert(Copy.fetch_sub(T{1}) == T{6});
  }
  assert(Value == T{5});
}

int main() {
  checkScalar<int>();
  checkScalar<short>();
  checkScalar<double>();
  checkScalar<sycl::half>();
  checkScalar<sycl::ext::oneapi::bfloat16>();

  unsigned Bits = 7;
  const AtomicRef<unsigned> Mask(Bits);
  assert(Mask.fetch_and(3) == 7);
  assert(Mask.fetch_or(4) == 3);
  assert(Mask.fetch_xor(1) == 7);
  assert(Mask.load() == 6);

  int Data[3] = {};
  int *Ptr = Data;
  {
    const AtomicRef<int *> Ref(Ptr);
    assert(Ref.fetch_add(2) == Data);
    int *Expected = Data;
    assert(!Ref.compare_exchange_strong(Expected, Data));
    assert(Expected == Data + 2);
    assert(Ref.compare_exchange_strong(Expected, Data + 1));
    assert(Ref.fetch_sub(1) == Data + 1);
    assert(Ref.exchange(nullptr) == Data);
  }
  assert(Ptr == nullptr);
}
