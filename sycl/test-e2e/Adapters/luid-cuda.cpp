// REQUIRES: aspect-ext_intel_device_info_luid
// REQUIRES: gpu, target-nvidia, cuda_dev_kit || !build-mode, windows

// RUN: %{build} %cuda_options -o %t.out
// RUN: %{run} %t.out

// Test that the LUID is read correctly from CUDA.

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
  auto luid = dev.get_info<sycl::ext::intel::info::device::luid>();

  std::stringstream luidSYCLHex;
  for (int i = 0; i < luid.size(); ++i) {
    luidSYCLHex << std::hex << std::setw(2) << std::setfill('0')
                << int(luid[i]);
  }
  std::cout << "SYCL: " << luidSYCLHex.str() << std::endl;

  CUdevice cudaDevice = sycl::get_native<sycl::backend::ext_oneapi_cuda>(dev);

  std::array<char, 8> luidCuda{};
  uint32_t nodeMask = 0;

  // NOTE: we need to pass both args, else cuDeviceGetLuid returns an error.
  CUresult Result = cuDeviceGetLuid(luidCuda.data(), &nodeMask, cudaDevice);
  assert(Result == CUDA_SUCCESS && "cuDeviceGetLuid call failed");

  // Cuda returns luid as char, not unsigned char so convert that here.
  std::array<unsigned char, 8> luidCudaConverted{};
  std::copy(luidCuda.begin(), luidCuda.end(), luidCudaConverted.begin());

  std::stringstream luidCudaHex;
  for (int i = 0; i < 8; ++i)
    luidCudaHex << std::hex << std::setw(2) << std::setfill('0')
                << int(luidCudaConverted[i]);
  std::cout << "CUDA: " << luidCudaHex.str() << std::endl;
  std::cout << "CUDA node mask: " << nodeMask << std::endl;

  if (luidSYCLHex.str() != luidCudaHex.str()) {
    std::cout << "FAILED" << std::endl;
    return -1;
  }

  std::cout << "PASSED" << std::endl;
  return 0;
}
