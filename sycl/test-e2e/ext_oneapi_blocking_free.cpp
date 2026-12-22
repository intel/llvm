// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/info/device.hpp>
#include <sycl/platform.hpp>

#include <cassert>
#include <iostream>

using namespace sycl;
namespace intel_info = ext::intel::info;

int main(int argc, char **argv) {
  if (SYCL_EXT_ONEAPI_BLOCKING_FREE < 1) {
    return 0; // only run the test if the feature test macro indicates the
              // extention is supported
  }
  int pltCount = 1;
  bool query_result = false;
  for (const auto &plt : platform::get_platforms()) {
    int devCount = 1;
    for (const auto &dev : plt.get_devices()) {
      std::cout << "Platform #" << pltCount++ << ":" << std::endl;
      auto name = dev.get_info<info::device::name>();
      std::cout << "Device #" << devCount++ << ": "
                << dev.get_info<info::device::name>() << ":" << std::endl;

      query_result = dev.has(aspect::ext_oneapi_blocking_free);
      std::cout << "Backend and Query Result: ";
      if (plt.get_backend() == backend::ext_oneapi_level_zero) {
        std::cout << "Level Zero: " << query_result << std::endl;
        // expected query result is dependant on device type and driver version
        // for L0, and thus uncertain
      } else if (plt.get_backend() == backend::opencl) {
        std::cout << "OpenCL" << query_result << std::endl;
        assert((!query_result) && "Query result doesn't macth expected value "
                                  "on OpenCL backend, which is False");
      } else if (plt.get_backend() == backend::ext_oneapi_cuda) {
        std::cout << "CUDA" << query_result << std::endl;
        assert((query_result) && "Query result doesn't macth expected value on "
                                 "CUDA backend, which is True");
      } else if (plt.get_backend() == backend::ext_oneapi_hip) {
        std::cout << "HIP" << query_result << std::endl;
        assert((query_result) && "Query result doesn't macth expected value on "
                                 "HIP backend, which is True");
      } else {
        std::cout << "Unknown" << query_result << std::endl;
      }
    }
  }
  std::cout << "Passed!" << std::endl;
  return 0;
}
