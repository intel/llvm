// REQUIRES: level_zero, level_zero_dev_kit
// UNSUPPORTED: ze_debug
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/22347

// RUN: %{build} %level_zero_options -o %t.out
// RUN: %if !level_zero_v2_adapter %{env UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 %{run} %t.out%}
// RUN: %if !level_zero_v2_adapter %{env UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 %{run} %t.out%}
//
// Per sycl_ext_oneapi_backend_level_zero.md, when using the L0v2 adapter
// make_queue() only accepts an in-order ze_command_list_handle_t (wrapping a
// bare ze_command_queue_handle_t is not supported and is explicitly rejected
// with UR_RESULT_ERROR_UNSUPPORTED_FEATURE, see
// urQueueCreateWithNativeHandle in v2/queue_create.cpp). So v2 gets its own
// build/run exercising only the interop model it actually supports, instead
// of reusing the v1 command-queue-wrapping variants above.
// RUN: %if level_zero_v2_adapter %{%{build} %level_zero_options -DTEST_LEVEL_ZERO_V2_NATIVE_INTEROP -o %t_v2.out%}
// RUN: %if level_zero_v2_adapter %{%{run} %t_v2.out%}

#include <iostream>
#include <level_zero/ze_api.h>
#include <sycl/backend.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/usm.hpp>
#include <variant>
#include <vector>

// Compile as clang++ -fsycl %s -lze_loader
using namespace sycl;

int main() {

  // L0 object creation
  // Init L0
  ze_result_t result = zeInit(0);
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeInit failed with error code: " << result << std::endl;
    return 1;
  }

  // Create Driver
  uint32_t driver_handle_count = 0;
  result = zeDriverGet(&driver_handle_count, nullptr);
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeDriverGet failed\n";
    return 1;
  }
  std::cout << "Found " << driver_handle_count << " driver(s)\n";
  if (driver_handle_count == 0)
    return 1;

  std::vector<ze_driver_handle_t> driver_handles(driver_handle_count);
  result = zeDriverGet(&driver_handle_count, driver_handles.data());
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeDriverGet failed\n";
    return 1;
  }

  ze_driver_handle_t ZeDriver = driver_handles[0];
  std::cout << "Using default driver, index 0\n";

  // Everything below is created with ownership::keep, so this test owns the
  // Level Zero handles and must destroy them. Declared before the SYCL interop
  // objects so that it is destroyed last: the SYCL queues and context must
  // release the handles before the handles themselves go away.
  struct ZeHandles {
    ze_context_handle_t Context = nullptr;
    ze_command_queue_handle_t Queue = nullptr;
    ze_command_list_handle_t List = nullptr;
    ~ZeHandles() {
      if (List)
        zeCommandListDestroy(List);
      if (Queue)
        zeCommandQueueDestroy(Queue);
      if (Context)
        zeContextDestroy(Context);
    }
  } ZeOwned;

  // Create Context
  ze_context_handle_t ZeContext;
  ze_context_desc_t ctxtDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
  if (zeContextCreate(ZeDriver, &ctxtDesc, &ZeContext) != ZE_RESULT_SUCCESS) {
    std::cout << "Context create failed\n";
    return 1;
  }
  ZeOwned.Context = ZeContext;

  // Create Devices
  uint32_t device_count = 0;
  result = zeDeviceGet(ZeDriver, &device_count, nullptr);
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeDeviceGet failed to get count of devices\n";
    return 1;
  }

  std::vector<ze_device_handle_t> ZeDevices(device_count);
  result = zeDeviceGet(ZeDriver, &device_count, ZeDevices.data());
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeDeviceGet failed to get device handles\n";
    return 1;
  }
  std::cout << "Using default device, index 0\n";

  // Create Command Queue
  ze_command_queue_desc_t Qdescriptor = {};
  Qdescriptor.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  Qdescriptor.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  Qdescriptor.ordinal = 0;
  Qdescriptor.index = 0;
#ifdef TEST_LEVEL_ZERO_V2_NATIVE_INTEROP
  // L0v2 only supports wrapping an in-order immediate command list.
  Qdescriptor.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
#endif

#ifndef TEST_LEVEL_ZERO_V2_NATIVE_INTEROP
  ze_command_queue_handle_t ZeCommand_queue = nullptr;
  result = zeCommandQueueCreate(ZeContext, ZeDevices[0], &Qdescriptor,
                                &ZeCommand_queue);
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeCommandQueueCreate failed\n";
    return 1;
  }
  ZeOwned.Queue = ZeCommand_queue;
  std::cout << "Commandqueue created: " << ZeCommand_queue << std::endl;
#endif

  // Create Command List
  ze_command_list_handle_t ZeCommand_list = nullptr;
  result = zeCommandListCreateImmediate(ZeContext, ZeDevices[0], &Qdescriptor,
                                        &ZeCommand_list);
  if (result != ZE_RESULT_SUCCESS) {
    std::cout << "zeCommandListCreate failed\n";
    return 1;
  }
  ZeOwned.List = ZeCommand_list;
  std::cout << "Commandlist created: " << ZeCommand_list << std::endl;

  // Interop object creation
  backend_traits<backend::ext_oneapi_level_zero>::return_type<device> ZeDevice;
  ZeDevice = ZeDevices[0];

  backend_input_t<backend::ext_oneapi_level_zero, platform>
      InteropPlatformInput{ZeDriver};
  platform InteropPlatform =
      make_platform<backend::ext_oneapi_level_zero>(InteropPlatformInput);
  std::cout << "Made platform\n";

  backend_input_t<backend::ext_oneapi_level_zero, device> InteropDeviceInput{
      ZeDevice};
  device InteropDevice =
      make_device<backend::ext_oneapi_level_zero>(InteropDeviceInput);
  std::cout << "Made device\n";

  backend_input_t<backend::ext_oneapi_level_zero, context> InteropContextInput{
      ZeContext, std::vector<device>(1, InteropDevice),
      ext::oneapi::level_zero::ownership::keep};
  context InteropContext =
      make_context<backend::ext_oneapi_level_zero>(InteropContextInput);
  std::cout << "Made context\n";

#ifndef TEST_LEVEL_ZERO_V2_NATIVE_INTEROP
  backend_input_t<backend::ext_oneapi_level_zero, queue> InteropQueueInputCQ{
      ZeCommand_queue, InteropDevice, ext::oneapi::level_zero::ownership::keep};
  queue InteropQueueCQ = make_queue<backend::ext_oneapi_level_zero>(
      InteropQueueInputCQ, InteropContext);
  std::cout << "Made SYCL queue with L0 command queue\n";

  auto InteropQueueCQ_NewHandle =
      get_native<backend::ext_oneapi_level_zero, queue>(InteropQueueCQ);
  if (std::holds_alternative<ze_command_list_handle_t>(
          InteropQueueCQ_NewHandle)) {
    std::cout << "Test failed, queue created using command queue returns a "
                 "command list type handle"
              << std::endl;
    return 1;
  } else {
    auto Queue =
        std::get_if<ze_command_queue_handle_t>(&InteropQueueCQ_NewHandle);
    std::cout << "Command queue obtained new style: " << *Queue << std::endl;
    if (ZeCommand_queue != *Queue) {
      std::cout << "Test failed, command queue retrieved in new style does not "
                   "match one used in queue creation\n";
      return 1;
    }
  }
#endif

  backend_input_t<backend::ext_oneapi_level_zero, queue> InteropQueueInputCL{
      ZeCommand_list, InteropDevice, ext::oneapi::level_zero::ownership::keep};
  queue InteropQueueCL = make_queue<backend::ext_oneapi_level_zero>(
      InteropQueueInputCL, InteropContext);
  std::cout << "Made SYCL queue with L0 immediate command list\n";
  auto InteropQueueCL_NewHandle =
      get_native<backend::ext_oneapi_level_zero, queue>(InteropQueueCL);
  if (std::holds_alternative<ze_command_list_handle_t>(
          InteropQueueCL_NewHandle)) {
    auto List =
        std::get_if<ze_command_list_handle_t>(&InteropQueueCL_NewHandle);
    std::cout << "Command list obtained new style: " << *List << std::endl;
    if (ZeCommand_list != *List) {
      std::cout << "Test failed, command list retrieved in new style does not "
                   "match one used in queue creation\n";
      return 1;
    }
  } else {
    std::cout << "Test failed, queue created using command list returns a "
                 "command queue type handle"
              << std::endl;
    return 1;
  }

  // On v2 there is no interop queue wrapping a bare command queue, so the
  // command-list-backed interop queue is used for the standard-queue section.
#ifdef TEST_LEVEL_ZERO_V2_NATIVE_INTEROP
  queue &InteropQueueForOps = InteropQueueCL;
#else
  queue &InteropQueueForOps = InteropQueueCQ;
#endif

  int dataSycl[3] = {7, 8, 0};
  int dataCQ[3] = {7, 8, 0};
  int dataCL[3] = {7, 8, 0};
  buffer<int, 1> bufData{dataSycl, 3};
  buffer<int, 1> bufDataCQ{dataCQ, 3};
  buffer<int, 1> bufDataCL{dataCL, 3};
  range<1> dataCount{3};

  queue SyclQueue;
  device SyclDevice = SyclQueue.get_device();
  context SyclContext = SyclQueue.get_context();

  auto deviceData = malloc_device<int>(2, InteropDevice, InteropContext);
  int addend[2];

  for (int i = 0; i < 3; i++) {
    addend[0] = i;
    addend[1] = i + 1;

    // Try SYCL queue
    SyclQueue.copy<int>(addend, deviceData, 2).wait();
    SyclQueue.submit([&](handler &cgh) {
      accessor numbers{bufData, cgh, read_write};
      cgh.parallel_for(dataCount,
                       [=](id<1> Id) { numbers[Id] += deviceData[0]; });
    });
    host_accessor hostOut{bufData, read_only};
    std::cout << "GPU Result from SYCL Q = {" << hostOut[0] << ", "
              << hostOut[1] << ", " << hostOut[2] << "}" << std::endl;

    // Try interop queue with standard commandlist
    InteropQueueForOps.copy<int>(addend, deviceData, 2).wait();
    InteropQueueForOps.submit([&](handler &cgh) {
      accessor numbers{bufDataCQ, cgh, read_write};
      cgh.parallel_for(dataCount,
                       [=](id<1> Id) { numbers[Id] += deviceData[0]; });
    });
    host_accessor hostOutCQ{bufDataCQ, read_only};
    std::cout << "GPU Result from Standard Q = {" << hostOutCQ[0] << ", "
              << hostOutCQ[1] << ", " << hostOutCQ[2] << "}" << std::endl;

    // Try interop queue with immediate commandlist
    InteropQueueCL.copy<int>(addend, deviceData, 2).wait();
    InteropQueueCL.submit([&](handler &cgh) {
      accessor numbers{bufDataCL, cgh, read_write};
      cgh.single_task(
          [=]() { numbers[2] += numbers[0] + numbers[1] + deviceData[1]; });
    });
    host_accessor hostOutCL{bufDataCL, read_only};
    std::cout << "GPU Result from Immediate Q = {" << hostOutCL[0] << ", "
              << hostOutCL[1] << ", " << hostOutCL[2] << "}" << std::endl;
  }

  free(deviceData, InteropContext);

  // Check results
  host_accessor hostResult{bufData, read_only};
  host_accessor hostResultCQ{bufDataCQ, read_only};
  host_accessor hostResultCL{bufDataCL, read_only};
  if (hostResult[0] != 10 || hostResult[1] != 11 || hostResult[2] != 3 ||
      hostResultCQ[0] != 10 || hostResultCQ[1] != 11 || hostResultCQ[2] != 3 ||
      hostResultCL[0] != 7 || hostResultCL[1] != 8 || hostResultCL[2] != 51) {
    std::cout << "Test failed. Results: SYCL Q = {" << hostResult[0] << ", "
              << hostResult[1] << ", " << hostResult[2] << "}, Standard Q = {"
              << hostResultCQ[0] << ", " << hostResultCQ[1] << ", "
              << hostResultCQ[2] << "}, Immediate Q = {" << hostResultCL[0]
              << ", " << hostResultCL[1] << ", " << hostResultCL[2] << "}"
              << std::endl;
    return 1;
  }

  return 0;
}
