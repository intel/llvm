#include <sycl/detail/core.hpp>

#if defined(__SYCL_DEVICE_ONLY__) && defined(TEST_CONSTANT_AS)
// On device side, we have to put format string into a constant address space
// FIXME: remove this header completely once the toolchain's support for
// generic address-spaced format strings is stable.
#define FORMAT_STRING(X) static const __attribute__((opencl_constant)) char X[]
#else
#define FORMAT_STRING(X) static const char X[]
#endif

// OpenCL printf expects a %s operand to be a string literal in the constant
// address space. Unlike FORMAT_STRING, this is unconditional on device.
#if defined(__SYCL_DEVICE_ONLY__)
#define STRING_ARG(X) static const __attribute__((opencl_constant)) char X[]
#else
#define STRING_ARG(X) static const char X[]
#endif

// OpenCL printf follows OpenCL C rules and Qualcomm's implementation enforces
// them (e.g. %c needs a 32-bit operand, 'll'/'j' are undefined), so some tests
// need to use different arguments or formats on these devices.
inline bool running_on_qualcomm_opencl(const sycl::queue &q) {
  constexpr uint32_t qualcomm_vendor_id = 0x5143;
  return q.get_backend() == sycl::backend::opencl &&
         q.get_device().get_info<sycl::info::device::vendor_id>() ==
             qualcomm_vendor_id;
}
