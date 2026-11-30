// REQUIRES: aspect-ext_oneapi_virtual_mem
// REQUIRES: aspect-ext_oneapi_ipc_physical_memory
// REQUIRES: level_zero_v2_adapter

// UNSUPPORTED: level_zero && windows
// UNSUPPORTED-TRACKER: UMFW-348

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Tests that IPC handles exported from the same physical_mem are independent
// of each other: a handle can be exported more than once, and releasing
// handles with ipc::physical_memory::put does not invalidate a handle that is
// exported afterwards.

#include <iostream>

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/ipc_physical_memory.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__)
#include <linux/prctl.h>
#include <sys/prctl.h>
#include <unistd.h>
#endif // defined(__linux__)

#include "../VirtualMem/helpers.hpp"

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr size_t N = 32;
constexpr const char *CommsFile = "ipc_physical_mem_reexport_comms.txt";

// Writes the handle data to the comms file and spawns a consumer process that
// opens it. Returns true if the consumer opened the handle.
bool openInConsumer(syclexp::ipc::handle &IPCHandle, const char *Self) {
  {
    syclexp::ipc::handle_data_t HandleData = IPCHandle.data();
    size_t HandleDataSize = HandleData.size();
    std::fstream FS(CommsFile, std::ios_base::out | std::ios_base::binary);
    FS.write(reinterpret_cast<const char *>(&HandleDataSize), sizeof(size_t));
    FS.write(reinterpret_cast<const char *>(HandleData.data()), HandleDataSize);
  }

  std::string Cmd = std::string{Self} + " 1";
  std::cout << "Spawning: " << Cmd << std::endl;
  return std::system(Cmd.c_str()) == 0;
}

int spawner(int argc, char *argv[]) {
  assert(argc == 1);
  sycl::queue Q;

#if defined(__linux__)
  // UR currently requires ptrace permissions to be set for the spawner. As
  // such we need to set it until this limitation has been addressed.
  // https://github.com/oneapi-src/unified-memory-framework/tree/main?tab=readme-ov-file#level-zero-memory-provider
  if (Q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
      prctl(PR_SET_PTRACER, getppid()) == -1) {
    std::cout << "Failed to set ptracer permissions!" << std::endl;
    return 1;
  }
#endif // defined(__linux__)

  sycl::device Device = Q.get_device();
  sycl::context Context = Q.get_context();

  size_t BytesRequired = N * sizeof(int);
  size_t UsedGranularity = GetLCMGranularity(Device, Context);
  size_t AlignedByteSize = GetAlignedByteSize(BytesRequired, UsedGranularity);

  syclexp::properties PropList{syclexp::enable_ipc{true}};
  syclexp::physical_mem PhysMem{Device, Context, AlignedByteSize, PropList};

  int Failures = 0;

  // Export two handles without releasing either. Both must be openable.
  std::vector<syclexp::ipc::handle> Handles;
  for (int I = 0; I < 2; ++I) {
    Handles.push_back(syclexp::ipc::physical_memory::get(PhysMem));
    if (!openInConsumer(Handles.back(), argv[0])) {
      ++Failures;
      std::cout << "Failed from spawner: consumer could not open handle " << I
                << " exported before any put." << std::endl;
    }
  }

  // Release the first handle. The second one must still be openable.
  syclexp::ipc::physical_memory::put(Handles[0], Context);
  if (!openInConsumer(Handles[1], argv[0])) {
    ++Failures;
    std::cout << "Failed from spawner: consumer could not open a handle after "
                 "another handle was put."
              << std::endl;
  }

  // Release the second handle too, then export again. The new handle must be
  // openable.
  syclexp::ipc::physical_memory::put(Handles[1], Context);
  syclexp::ipc::handle NewHandle = syclexp::ipc::physical_memory::get(PhysMem);
  if (!openInConsumer(NewHandle, argv[0])) {
    ++Failures;
    std::cout << "Failed from spawner: consumer could not open a handle "
                 "exported after all earlier handles were put."
              << std::endl;
  }
  syclexp::ipc::physical_memory::put(NewHandle, Context);

  std::remove(CommsFile);
  return Failures;
}

int consumer() {
  sycl::queue Q;
  sycl::device Device = Q.get_device();
  sycl::context Context = Q.get_context();

  // Read the handle data.
  std::fstream FS(CommsFile, std::ios_base::in | std::ios_base::binary);
  size_t HandleSize = 0;
  FS.read(reinterpret_cast<char *>(&HandleSize), sizeof(size_t));
  std::unique_ptr<std::byte[]> HandleData{new std::byte[HandleSize]};
  FS.read(reinterpret_cast<char *>(HandleData.get()), HandleSize);

  syclexp::ipc::handle_data_t HandleDataVec{HandleData.get(),
                                            HandleData.get() + HandleSize};
  try {
    syclexp::physical_mem PhysMem =
        syclexp::ipc::physical_memory::open(HandleDataVec, Context, Device);
  } catch (const sycl::exception &E) {
    std::cout << "Failed from consumer: open threw: " << E.what() << std::endl;
    return 1;
  }
  return 0;
}

int main(int argc, char *argv[]) {
  return argc == 1 ? spawner(argc, argv) : consumer();
}
