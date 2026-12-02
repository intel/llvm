// RUN: %{build} -Wno-error=deprecated-pragma -o %t.out %hip_options
// RUN: %{run} %t.out
// REQUIRES: target-amd

// Check that the native work enqueued by ext_codeplay_enqueue_native_command
// waits for the copies that initialize its buffers from host data. With an
// out-of-order queue these copies can be enqueued to other streams than the one
// returned by get_native_queue, so they must be waited on explicitly.

#include <chrono>
#include <iostream>
#include <sycl/backend.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/interop_handle.hpp>
#include <sycl/properties/queue_properties.hpp>
#include <sycl/usm.hpp>
#include <thread>
#include <vector>

#define __HIP_PLATFORM_AMD__

#include <hip/hip_runtime.h>

using namespace sycl;

static constexpr size_t BUFFER_SIZE = 1024;
static constexpr int ITERATIONS = 64;

// Copies initializing buffers from host data may be enqueued to other streams
// of the out-of-order queue than the native command.
bool test_host_data_buffers() {
  int Failures = 0;
  for (int Iter = 0; Iter < ITERATIONS; ++Iter) {
    queue Q;
    std::vector<int> In(BUFFER_SIZE, Iter + 1), Out(BUFFER_SIZE, -1);
    {
      buffer<int, 1> InBuf{In.data(), range<1>{BUFFER_SIZE}};
      buffer<int, 1> OutBuf{Out.data(), range<1>{BUFFER_SIZE}};
      Q.submit([&](handler &CGH) {
        auto InAcc = InBuf.get_access<access_mode::read_write>(CGH);
        auto OutAcc = OutBuf.get_access<access_mode::read_write>(CGH);
        CGH.ext_codeplay_enqueue_native_command([=](interop_handle IH) {
          auto Stream = IH.get_native_queue<backend::ext_oneapi_hip>();
          auto InMem = IH.get_native_mem<backend::ext_oneapi_hip>(InAcc);
          auto OutMem = IH.get_native_mem<backend::ext_oneapi_hip>(OutAcc);
          if (hipMemcpyAsync(OutMem, InMem, sizeof(int) * BUFFER_SIZE,
                             hipMemcpyDeviceToDevice, Stream) != hipSuccess) {
            throw;
          }
        });
      });
      auto Acc = OutBuf.get_host_access();
      for (size_t Idx = 0; Idx < BUFFER_SIZE; ++Idx) {
        if (Acc[Idx] != Iter + 1) {
          std::cerr << "Iteration " << Iter << ": out[" << Idx
                    << "] = " << Acc[Idx] << ", expected " << Iter + 1 << '\n';
          ++Failures;
          break;
        }
      }
    }
  }
  if (Failures != 0) {
    std::cerr << "test_host_data_buffers failed in " << Failures << " of "
              << ITERATIONS << " iterations\n";
  }
  return Failures == 0;
}

void stall(void *) {
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
}

// A dependency on another queue cannot be satisfied by reusing its stream. The
// other queue is stalled so that its work is still pending when the native
// command is enqueued.
bool test_other_queue_dependency() {
  queue Q;
  queue OtherQ{Q.get_context(), Q.get_device(), property::queue::in_order{}};
  int *Src = malloc_device<int>(BUFFER_SIZE, Q);
  Q.fill(Src, 0, BUFFER_SIZE).wait();
  std::vector<int> Host(BUFFER_SIZE, -1);
  int *HostPtr = Host.data();

  OtherQ.submit([&](handler &CGH) {
    CGH.ext_codeplay_enqueue_native_command([=](interop_handle IH) {
      auto Stream = IH.get_native_queue<backend::ext_oneapi_hip>();
      if (hipLaunchHostFunc(Stream, stall, nullptr) != hipSuccess) {
        throw;
      }
    });
  });
  event Fill = OtherQ.fill(Src, 42, BUFFER_SIZE);
  Q.submit([&](handler &CGH) {
     CGH.depends_on(Fill);
     CGH.ext_codeplay_enqueue_native_command([=](interop_handle IH) {
       auto Stream = IH.get_native_queue<backend::ext_oneapi_hip>();
       if (hipMemcpyAsync(HostPtr, Src, sizeof(int) * BUFFER_SIZE,
                          hipMemcpyDeviceToHost, Stream) != hipSuccess) {
         throw;
       }
     });
   }).wait();
  OtherQ.wait();
  free(Src, Q);

  for (size_t Idx = 0; Idx < BUFFER_SIZE; ++Idx) {
    if (Host[Idx] != 42) {
      std::cerr << "test_other_queue_dependency: host[" << Idx
                << "] = " << Host[Idx] << ", expected 42\n";
      return false;
    }
  }
  return true;
}

int main() {
  bool Passed = test_host_data_buffers();
  Passed = test_other_queue_dependency() && Passed;
  if (!Passed) {
    std::cerr << "Test FAILED" << std::endl;
    return 1;
  }
  std::cout << "Test PASSED" << std::endl;
  return 0;
}
