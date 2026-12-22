// REQUIRES: aspect-ext_oneapi_virtual_mem
// REQUIRES: aspect-ext_oneapi_ipc_physical_memory
// REQUIRES: level_zero_v2_adapter
// REQUIRES: linux

// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Tests that calling ipc::physical_memory::put is optional: destroying a
// physical_mem that was exported with ipc::physical_memory::get releases the
// resources of its IPC handles, so no file descriptor is left open, whether or
// not put was called.

#include <iostream>

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/ipc_physical_memory.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

#include <cstring>
#include <dirent.h>

#include "../VirtualMem/helpers.hpp"

namespace syclexp = sycl::ext::oneapi::experimental;

constexpr int NumIterations = 64;

// Returns the number of file descriptors this process has open, or -1 if they
// cannot be listed.
static int countOpenFds() {
  DIR *Dir = opendir("/proc/self/fd");
  if (!Dir)
    return -1;
  int Count = 0;
  while (const dirent *Entry = readdir(Dir)) {
    if (std::strcmp(Entry->d_name, ".") != 0 &&
        std::strcmp(Entry->d_name, "..") != 0)
      ++Count;
  }
  closedir(Dir);
  return Count;
}

// Creates an IPC-enabled physical_mem, exports it twice and destroys it.
static void exportAndDestroy(const sycl::device &Device,
                             const sycl::context &Context, size_t ByteSize,
                             bool Put) {
  syclexp::properties PropList{syclexp::enable_ipc{true}};
  syclexp::physical_mem PhysMem{Device, Context, ByteSize, PropList};
  for (int I = 0; I < 2; ++I) {
    syclexp::ipc::handle Handle = syclexp::ipc::physical_memory::get(PhysMem);
    if (Put)
      syclexp::ipc::physical_memory::put(Handle, Context);
  }
}

int main() {
  sycl::queue Q;
  sycl::device Device = Q.get_device();
  sycl::context Context = Q.get_context();

  size_t UsedGranularity = GetLCMGranularity(Device, Context);
  size_t AlignedByteSize = GetAlignedByteSize(sizeof(int), UsedGranularity);

  int Failures = 0;
  for (bool Put : {true, false}) {
    // Run once first so anything opened lazily is not counted as a leak.
    exportAndDestroy(Device, Context, AlignedByteSize, Put);

    int FdsBefore = countOpenFds();
    if (FdsBefore < 0) {
      std::cout << "Cannot list open file descriptors, skipping." << std::endl;
      return 0;
    }
    for (int I = 0; I < NumIterations; ++I)
      exportAndDestroy(Device, Context, AlignedByteSize, Put);
    int FdsAfter = countOpenFds();

    if (FdsAfter != FdsBefore) {
      ++Failures;
      std::cout << "Failed: " << (Put ? "with" : "without") << " put, "
                << FdsBefore << " file descriptors were open before and "
                << FdsAfter << " after " << NumIterations
                << " export/destroy cycles." << std::endl;
    }
  }
  return Failures;
}
