//==-------- host_atomic_ref.hpp - Atomic access to host objects -----------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <atomic>

namespace sycl {
inline namespace _V1 {
namespace detail {

#if defined(__cpp_lib_atomic_ref)
template <typename T> using host_atomic_ref = std::atomic_ref<T>;
#elif defined(_MSC_VER) && !defined(__clang__)
// In C++17 MSVC has no GNU atomic builtins, but its STL already provides the
// reference-based storage used by std::atomic_ref in C++20.
template <typename T>
struct host_atomic_ref : std::_Choose_atomic_base_t<T, T &> {
  using Base = std::_Choose_atomic_base_t<T, T &>;
  explicit host_atomic_ref(T &Value) noexcept : Base(Value) {}

  bool compare_exchange_strong(T &Expected, T Desired,
                               std::memory_order Success,
                               std::memory_order Failure) noexcept {
    return Base::compare_exchange_strong(
        Expected, Desired, std::_Combine_cas_memory_orders(Success, Failure));
  }
  bool compare_exchange_weak(T &Expected, T Desired, std::memory_order Success,
                             std::memory_order Failure) noexcept {
    return compare_exchange_strong(Expected, Desired, Success, Failure);
  }
};
#else
// Use the generic builtins so even half, bfloat16 and pointers are accessed
// through their original types, not as integers of the same size.
template <typename T> struct host_atomic_ref {
  T &Value;

  void store(T Desired, std::memory_order Order) const noexcept {
    __atomic_store(&Value, &Desired, toBuiltinOrder(Order));
  }
  T load(std::memory_order Order) const noexcept {
    T Result;
    __atomic_load(&Value, &Result, toBuiltinOrder(Order));
    return Result;
  }
  T exchange(T Desired, std::memory_order Order) const noexcept {
    T Result;
    __atomic_exchange(&Value, &Desired, &Result, toBuiltinOrder(Order));
    return Result;
  }
  bool compare_exchange_strong(T &Expected, T Desired,
                               std::memory_order Success,
                               std::memory_order Failure) const noexcept {
    return __atomic_compare_exchange(&Value, &Expected, &Desired, false,
                                     toBuiltinOrder(Success),
                                     toBuiltinOrder(Failure));
  }
  bool compare_exchange_weak(T &Expected, T Desired, std::memory_order Success,
                             std::memory_order Failure) const noexcept {
    return __atomic_compare_exchange(&Value, &Expected, &Desired, true,
                                     toBuiltinOrder(Success),
                                     toBuiltinOrder(Failure));
  }
  T fetch_add(T Operand, std::memory_order Order) const noexcept {
    return __atomic_fetch_add(&Value, Operand, toBuiltinOrder(Order));
  }
  T fetch_sub(T Operand, std::memory_order Order) const noexcept {
    return __atomic_fetch_sub(&Value, Operand, toBuiltinOrder(Order));
  }
  T fetch_and(T Operand, std::memory_order Order) const noexcept {
    return __atomic_fetch_and(&Value, Operand, toBuiltinOrder(Order));
  }
  T fetch_or(T Operand, std::memory_order Order) const noexcept {
    return __atomic_fetch_or(&Value, Operand, toBuiltinOrder(Order));
  }
  T fetch_xor(T Operand, std::memory_order Order) const noexcept {
    return __atomic_fetch_xor(&Value, Operand, toBuiltinOrder(Order));
  }

private:
  static constexpr int toBuiltinOrder(std::memory_order Order) noexcept {
    switch (Order) {
    case std::memory_order_relaxed:
      return __ATOMIC_RELAXED;
    case std::memory_order_consume:
      return __ATOMIC_CONSUME;
    case std::memory_order_acquire:
      return __ATOMIC_ACQUIRE;
    case std::memory_order_release:
      return __ATOMIC_RELEASE;
    case std::memory_order_acq_rel:
      return __ATOMIC_ACQ_REL;
    case std::memory_order_seq_cst:
      return __ATOMIC_SEQ_CST;
    }
    return __ATOMIC_SEQ_CST;
  }
};
#endif

} // namespace detail
} // namespace _V1
} // namespace sycl
