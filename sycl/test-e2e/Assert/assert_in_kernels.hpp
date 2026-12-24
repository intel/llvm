//===------------------------assert_in_kernels.hpp-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Tests device assertion handling in an application with multiple kernels,
/// one kernel working at a time.
///
//===----------------------------------------------------------------------===//
#include <array>
#include <cassert>
#include <iostream>
#include <sycl/builtins.hpp>
#include <sycl/detail/core.hpp>

using namespace sycl;
using namespace sycl::access;

void kernelFunc1(int *Buf, int wiID) {
  Buf[wiID] = 9;
  assert(Buf[wiID] != 0 && "One shouldn't see this message");
}

void assertTest1(queue &Q, buffer<int, 1> &Buf) {
  Q.submit([&](handler &CGH) {
    auto Acc = Buf.template get_access<access_mode::read_write>(CGH);

    CGH.parallel_for<class Kernel_1>(
        Buf.get_range(), [=](sycl::id<1> wiID) { kernelFunc1(&Acc[0], wiID); });
  });
}

void kernelFunc2(int *Buf, int wiID) {
  if (wiID % 2 != 0)
    Buf[wiID] = 0;
  assert(Buf[wiID] == 0 && "from assert statement");
}

void assertTest2(queue &Q, buffer<int, 1> &Buf) {
  Q.submit([&](handler &CGH) {
    auto Acc = Buf.template get_access<access_mode::read_write>(CGH);

    CGH.parallel_for<class Kernel_2>(
        Buf.get_range(), [=](sycl::id<1> wiID) { kernelFunc2(&Acc[0], wiID); });
  });
}

void kernelFunc3(int *Buf, int wiID) {
  if (wiID == 0)
    assert(false && "test aborts earlier, one shouldn't see this message");
  Buf[wiID] = 9;
}

void assertTest3(queue &Q, buffer<int, 1> &Buf) {
  Q.submit([&](handler &CGH) {
    auto Acc = Buf.template get_access<access_mode::read_write>(CGH);

    CGH.parallel_for<class Kernel_3>(
        Buf.get_range(), [=](sycl::id<1> wiID) { kernelFunc3(&Acc[0], wiID); });
  });
}

int main(int Argc, const char *Argv[]) {
  std::array<int, 4> Vec = {1, 2, 3, 4};
  sycl::range<1> numOfItems{Vec.size()};
  sycl::buffer<int, 1> Buf(Vec.data(), numOfItems);

  queue Q;
  assertTest1(Q, Buf);
  Q.wait();

  assertTest2(Q, Buf);
  Q.wait();

  assertTest3(Q, Buf);
  Q.wait();

  std::cout << "The test ended." << std::endl;
  return 0;
}
