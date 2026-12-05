// Checks that a program built with LTO and the old offloading model links and
// runs, so no __sycl_registerlib_<unique_identifier> reference is left
// undefined. Static libraries aren't covered, as they aren't supported with LTO
// and the old offloading model, see https://github.com/intel/llvm/issues/24022.
//
// REQUIRES: target-spir, linux, lld

// DEFINE: %{old} = -fsycl %{sycl_target_opts} --no-offload-new-driver

// RUN: %clangxx %{old} -fuse-ld=lld -flto -DKERNEL -DMAIN %s -o %t.onestep.out
// RUN: %{run} %t.onestep.out

// RUN: %clangxx %{old} -flto -DKERNEL -c %s -o %t.kernel.o
// RUN: %clangxx %{old} -flto -DMAIN -c %s -o %t.main.o
// RUN: %clangxx %{old} -fuse-ld=lld -flto %t.kernel.o %t.main.o -o %t.separate.out
// RUN: %{run} %t.separate.out

// RUN: %clangxx %{old} -fuse-ld=lld -fno-sycl-rdc -flto -DKERNEL -DMAIN %s -o %t.nordc.out
// RUN: %{run} %t.nordc.out

#include <sycl/detail/core.hpp>
#include <sycl/usm.hpp>

#include <cstddef>
#include <iostream>

constexpr std::size_t N = 8;

void fill(sycl::queue &Q, std::size_t *Ptr);

#ifdef KERNEL
void fill(sycl::queue &Q, std::size_t *Ptr) {
  Q.parallel_for(N, [=](sycl::id<1> I) { Ptr[I] = I * 2; }).wait();
}
#endif

#ifdef MAIN
int main() {
  sycl::queue Q;
  std::size_t *Ptr = sycl::malloc_shared<std::size_t>(N, Q);
  fill(Q, Ptr);
  int Ret = 0;
  for (std::size_t I = 0; I < N; ++I)
    if (Ptr[I] != I * 2) {
      std::cout << "fail: Ptr[" << I << "] == " << Ptr[I] << "\n";
      Ret = 1;
    }
  sycl::free(Ptr, Q);
  return Ret;
}
#endif
