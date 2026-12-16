// REQUIRES: aspect-ext_intel_device_info_node_mask
// REQUIRES: gpu, target-nvidia, cuda_dev_kit || !build-mode, windows

// RUN: %{build} %cuda_options -o %t.out
// RUN: %{run} %t.out

// Test that the node mask is read correctly from CUDA.

#include <cassert>
#include <iomanip>
#include <iostream>
#include <sstream>
#define SYCL_EXT_ONEAPI_BACKEND_CUDA_EXPERIMENTAL 1
#include <cuda.h>
#include <sycl/backend.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/info/device.hpp>

int main() {
  sycl::device dev;
  uint32_t nodeMaskSYCL =
      dev.get_info<sycl::ext::intel::info::device::node_mask>();

  std::cout << "SYCL: " << nodeMaskSYCL << std::endl;

  CUdevice cudaDevice = sycl::get_native<sycl::backend::ext_oneapi_cuda>(dev);

  std::array<char, 8> luidCuda{};
  uint32_t nodeMaskCuda = 0;

  // NOTE: we need to pass both args, else cuDeviceGetLuid returns an error.
  CUresult Result = cuDeviceGetLuid(luidCuda.data(), &nodeMaskCuda, cudaDevice);
  assert(Result == CUDA_SUCCESS && "cuDeviceGetLuid call failed");

  std::cout << "CUDA: " << nodeMaskCuda << std::endl;

  std::stringstream luidCudaHex;
  for (int i = 0; i < 8; ++i)
    luidCudaHex << std::hex << std::setw(2) << std::setfill('0')
                << int(static_cast<unsigned char>(luidCuda[i]));
  std::cout << "CUDA LUID: " << luidCudaHex.str() << std::endl;

  if (nodeMaskSYCL != nodeMaskCuda) {
    std::cout << "FAILED" << std::endl;
    return -1;
  }

  std::cout << "PASSED" << std::endl;
  return 0;
}
