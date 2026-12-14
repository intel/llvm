// REQUIRES: opencl, opencl_icd

// RUN: %{build} -o %t.out %opencl_lib
// RUN: %{run} %t.out

// SYCL 2020 only supports uniform work-groups. The SYCL runtime reports
// non-uniform nd_range launches with errc::nd_range, but only after the
// backend rejects the launch. On OpenCL this relies on the device program
// being built with -cl-uniform-work-group-size: the OpenCL runtime must then
// return CL_INVALID_WORK_GROUP_SIZE from clEnqueueNDRangeKernel when the
// global size is not evenly divisible by the local size.
//
// This test launches kernels directly through OpenCL so that the result
// comes from the OpenCL runtime and not from SYCL error handling:
//  1. An OpenCL C program built with -cl-uniform-work-group-size must reject
//     a non-uniform launch with CL_INVALID_WORK_GROUP_SIZE.
//  2. The same program built without the option must accept the launch if
//     the device supports non-uniform work-groups (so the error in 1 is
//     really caused by the option).
//  3. A SYCL kernel compiled by DPC++ must be rejected the same way, because
//     the compiler passes -cl-uniform-work-group-size to the SPIR-V backend
//     compiler by default. The option must also be visible in the build
//     options of the underlying OpenCL program.

#include <CL/opencl.h>
#include <sycl/backend.hpp>
#include <sycl/backend/opencl.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/kernel_bundle.hpp>

#include <iostream>
#include <string>

using namespace sycl;

class SYCLKernel;

const char KernelSource[] = "__kernel void empty() {}";
const size_t KernelSourceSize = sizeof(KernelSource) - 1;
const char *Sources[1] = {KernelSource};

constexpr size_t UniformGlobal = 32;
constexpr size_t NonUniformGlobal = 33;
constexpr size_t Local = 8;

static int Failures = 0;

static void check(bool Cond, const std::string &What) {
  if (!Cond) {
    std::cout << "FAILED: " << What << std::endl;
    ++Failures;
  }
}

static std::string getDeviceVersion(cl_device_id Dev) {
  size_t Size = 0;
  clGetDeviceInfo(Dev, CL_DEVICE_VERSION, 0, nullptr, &Size);
  std::string Version(Size, '\0');
  clGetDeviceInfo(Dev, CL_DEVICE_VERSION, Size, Version.data(), nullptr);
  return Version;
}

// Returns true if the device allows non-uniform work-groups for programs
// that are not built with -cl-uniform-work-group-size.
static bool supportsNonUniformWG(cl_device_id Dev) {
  const std::string Version = getDeviceVersion(Dev);
  // Version string format: "OpenCL <major>.<minor> <vendor-specific>".
  if (Version.rfind("OpenCL 1.", 0) == 0)
    return false;
  if (Version.rfind("OpenCL 2.", 0) == 0)
    return true; // Mandatory in OpenCL 2.x.
#ifdef CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT
  ::cl_bool Supported = CL_FALSE;
  if (clGetDeviceInfo(Dev, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT,
                      sizeof(Supported), &Supported,
                      nullptr) != CL_SUCCESS)
    return false;
  return Supported == CL_TRUE;
#else
  return false;
#endif
}

// OpenCL C programs only get non-uniform work-group support with
// -cl-std=CL2.0 or later.
static std::string getCLStdOption(cl_device_id Dev) {
  const std::string Version = getDeviceVersion(Dev);
  if (Version.rfind("OpenCL 3.", 0) == 0)
    return "-cl-std=CL3.0";
  if (Version.rfind("OpenCL 2.", 0) == 0)
    return "-cl-std=CL2.0";
  return "";
}

static cl_int enqueue(cl_command_queue CLQueue, cl_kernel CLKernel,
                      size_t Global) {
  cl_int Err = clEnqueueNDRangeKernel(CLQueue, CLKernel, 1, nullptr, &Global,
                                      &Local, 0, nullptr, nullptr);
  if (Err == CL_SUCCESS)
    Err = clFinish(CLQueue);
  return Err;
}

static void testOpenCLCProgram(cl_context CLCtx, cl_device_id CLDev,
                               cl_command_queue CLQueue, bool UniformWGSize,
                               bool NonUniformSupported) {
  const std::string Options =
      getCLStdOption(CLDev) +
      (UniformWGSize ? " -cl-uniform-work-group-size" : "");
  const std::string Desc = "OpenCL C program built with \"" + Options + "\"";

  cl_int Err;
  cl_program Prog = clCreateProgramWithSource(CLCtx, 1, Sources,
                                              &KernelSourceSize, &Err);
  check(Err == CL_SUCCESS, Desc + ": clCreateProgramWithSource");
  Err = clBuildProgram(Prog, 1, &CLDev, Options.c_str(), nullptr, nullptr);
  check(Err == CL_SUCCESS, Desc + ": clBuildProgram");
  cl_kernel CLKernel = clCreateKernel(Prog, "empty", &Err);
  check(Err == CL_SUCCESS, Desc + ": clCreateKernel");

  Err = enqueue(CLQueue, CLKernel, UniformGlobal);
  check(Err == CL_SUCCESS, Desc + ": uniform launch must succeed, got " +
                               std::to_string(Err));

  Err = enqueue(CLQueue, CLKernel, NonUniformGlobal);
  if (UniformWGSize)
    check(Err == CL_INVALID_WORK_GROUP_SIZE,
          Desc + ": non-uniform launch must return "
                 "CL_INVALID_WORK_GROUP_SIZE, got " +
              std::to_string(Err));
  else if (NonUniformSupported)
    check(Err == CL_SUCCESS, Desc + ": non-uniform launch must succeed, got " +
                                 std::to_string(Err));

  clReleaseKernel(CLKernel);
  clReleaseProgram(Prog);
}

static std::string getProgramBuildOptions(cl_kernel CLKernel,
                                          cl_device_id CLDev) {
  cl_program Prog = nullptr;
  if (clGetKernelInfo(CLKernel, CL_KERNEL_PROGRAM, sizeof(Prog), &Prog,
                      nullptr) != CL_SUCCESS)
    return "";
  size_t Size = 0;
  clGetProgramBuildInfo(Prog, CLDev, CL_PROGRAM_BUILD_OPTIONS, 0, nullptr,
                        &Size);
  std::string Opts(Size, '\0');
  clGetProgramBuildInfo(Prog, CLDev, CL_PROGRAM_BUILD_OPTIONS, Size,
                        Opts.data(), nullptr);
  return Opts;
}

static void testSYCLKernel(queue &Q, cl_device_id CLDev,
                           cl_command_queue CLQueue) {
  // Make sure the kernel is emitted and launches fine through SYCL.
  Q.parallel_for<SYCLKernel>(nd_range<1>{UniformGlobal, Local},
                             [=](nd_item<1>) {})
      .wait_and_throw();

  auto Bundle = get_kernel_bundle<bundle_state::executable>(
      Q.get_context(), {Q.get_device()}, {get_kernel_id<SYCLKernel>()});
  kernel K = Bundle.get_kernel(get_kernel_id<SYCLKernel>());
  cl_kernel CLKernel = get_native<backend::opencl>(K);

  const std::string BuildOpts = getProgramBuildOptions(CLKernel, CLDev);
  std::cout << "SYCL program build options: " << BuildOpts << std::endl;
  check(BuildOpts.find("-cl-uniform-work-group-size") != std::string::npos,
        "SYCL program must be built with -cl-uniform-work-group-size");

  cl_int Err = enqueue(CLQueue, CLKernel, UniformGlobal);
  check(Err == CL_SUCCESS,
        "SYCL kernel: uniform launch must succeed, got " + std::to_string(Err));

  Err = enqueue(CLQueue, CLKernel, NonUniformGlobal);
  check(Err == CL_INVALID_WORK_GROUP_SIZE,
        "SYCL kernel: non-uniform launch must return "
        "CL_INVALID_WORK_GROUP_SIZE, got " +
            std::to_string(Err));

  clReleaseKernel(CLKernel);
}

int main() {
  queue Q;
  cl_context CLCtx = get_native<backend::opencl>(Q.get_context());
  cl_device_id CLDev = get_native<backend::opencl>(Q.get_device());
  cl_command_queue CLQueue = get_native<backend::opencl>(Q);

  const bool NonUniformSupported = supportsNonUniformWG(CLDev);
  std::cout << "Device version: " << getDeviceVersion(CLDev)
            << ", non-uniform work-groups supported: " << NonUniformSupported
            << std::endl;

  testOpenCLCProgram(CLCtx, CLDev, CLQueue, /*UniformWGSize=*/true,
                     NonUniformSupported);
  testOpenCLCProgram(CLCtx, CLDev, CLQueue, /*UniformWGSize=*/false,
                     NonUniformSupported);
  testSYCLKernel(Q, CLDev, CLQueue);

  clReleaseCommandQueue(CLQueue);
  clReleaseContext(CLCtx);
  clReleaseDevice(CLDev);

  if (Failures == 0)
    std::cout << "Test passed." << std::endl;
  return Failures;
}
