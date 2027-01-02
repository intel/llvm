// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

//==--------- usm_allocator.cpp - USM allocator construction test ----------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>
#include <sycl/usm/usm_allocator.hpp>

#include <cassert>
#include <type_traits>

using namespace sycl;

static_assert(std::is_nothrow_move_constructible_v<
                  usm_allocator<int, usm::alloc::shared>>,
              "usm_allocator must be nothrow move constructible");
static_assert(
    std::is_nothrow_move_constructible_v<usm_allocator<int, usm::alloc::host>>,
    "usm_allocator must be nothrow move constructible");
static_assert(
    std::is_nothrow_move_assignable_v<usm_allocator<int, usm::alloc::shared>>,
    "usm_allocator must be nothrow move assignable");
static_assert(
    std::is_nothrow_move_assignable_v<usm_allocator<int, usm::alloc::host>>,
    "usm_allocator must be nothrow move assignable");

int main() {
  queue q;
  auto dev = q.get_device();
  auto ctxt = q.get_context();

  {
    // Test usm_allocator
    if (dev.has(aspect::usm_shared_allocations) &&
        dev.has(aspect::usm_host_allocations)) {
      usm_allocator<int, usm::alloc::shared> alloc11(ctxt, dev);
      usm_allocator<int, usm::alloc::shared> alloc12(ctxt, dev,
                                                     property_list{});
      usm_allocator<int, usm::alloc::host> alloc21(q);
      usm_allocator<int, usm::alloc::host> alloc22(alloc21);
      usm_allocator<int, usm::alloc::host> alloc23(q, property_list{});

      // usm::alloc::device is not supported by usm_allocator

      assert((alloc11 != alloc22) && "Allocators should NOT be equal.");
      assert((alloc11 == alloc12) && "Allocators should be equal.");
      assert((alloc21 == alloc22) && "Allocators should be equal.");
      assert((alloc21 == alloc23) && "Allocators should be equal.");
    }
  }

  return 0;
}
