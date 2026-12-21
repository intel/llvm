//===---------------- physical_mem.hpp - Level Zero Adapter ---------------===//
//
// Copyright (C) 2023 Intel Corporation
//
// Part of the Unified-Runtime Project, under the Apache License v2.0 with LLVM
// Exceptions. See LICENSE.TXT
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include "api.hpp"
#include "common/ur_ref_count.hpp"
#include "interfaces.hpp"

#ifdef __linux__
#include <sys/types.h>

// Opaque handle data exchanged between processes for physical memory IPC.
// Says where to find the allocation: the PID of the exporting process and the
// number, in that process, of the file descriptor exported by
// zePhysicalMemGetProperties, plus the allocation size required by
// zePhysicalMemCreate on import.
// Cross-process access uses pidfd_getfd(2) (Linux 5.6+): the consumer obtains
// a duplicate of the exporter's DMA-BUF fd via the exporter's PID.
// The handle data owns nothing: the fd belongs to the driver and stays open
// for as long as the exported physical memory object exists, so the handle
// data is usable for exactly that long.
// Only defined on Linux because pid_t and DMA-BUF fds are Linux concepts.
struct ZeIPCPhysMemHandleData {
  pid_t Pid; // PID of the exporting process
  int Fd;    // Driver-owned DMA-BUF fd in the exporting process
  size_t Size;
};
#endif // __linux__

namespace ur::level_zero {

struct ur_physical_mem_handle_t_ : ur::level_zero::ur_object_t {
  ur_physical_mem_handle_t_(ze_physical_mem_handle_t ZePhysicalMem,
                            ur_context_handle_t Context,
                            ur_device_handle_t Device, size_t Size,
                            bool EnableIpc)
      : ZePhysicalMem{ZePhysicalMem}, Context{Context}, Device{Device},
        Size{Size}, EnableIpc{EnableIpc} {
    // Populate ddi_table from the owning context.
    ddi_table = ddiTableOf(Context);
  }

  // Level Zero physical memory handle.
  ze_physical_mem_handle_t ZePhysicalMem;

  // Keeps the PI context of this memory handle.
  ur_context_handle_t Context;

  // Device this physical memory was allocated on.
  ur_device_handle_t Device;

  // Size in bytes of this physical memory allocation.
  size_t Size;

  // Whether this allocation was created with IPC export enabled.
  bool EnableIpc;

  // The fd the driver exported for this allocation, or -1 if it has not been
  // exported, and the identity (st_dev, st_ino) of the DMA-BUF it refers to.
  // Recorded only so the fd can be closed when the allocation is destroyed,
  // see closeDriverExportFd() in v2/physical_mem.cpp. Guarded by Mutex.
  int ZeExportFd = -1;
  uint64_t ZeExportFdDev = 0;
  uint64_t ZeExportFdIno = 0;

#ifdef __linux__
  // The IPC handle data for this allocation, filled in the first time it is
  // exported (Fd is -1 until then). Every urIPCGetPhysMemHandleExp call on
  // this object returns a pointer to this one instance, so it lives exactly
  // as long as the object and there is nothing for urIPCPutPhysMemHandleExp
  // to release. Written once, under Mutex, and never changed afterwards,
  // because callers read it through that pointer without holding Mutex.
  ZeIPCPhysMemHandleData IpcHandleData = {0, -1, 0};
#endif // __linux__

  ur::RefCount RefCount;
};

} // namespace ur::level_zero
