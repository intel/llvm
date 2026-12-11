//===---------- physical_mem.cpp - Level Zero Adapter v2 ----------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "physical_mem.hpp"
#include "../common.hpp"
#include "../common/device.hpp"

#ifdef __linux__
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "ur_util.hpp"
#include <optional>

#include "context.hpp"

namespace ur::level_zero::v2 {

#ifdef __linux__
// Remembers the fd the driver exported for PhysMem, so that it can be closed
// when PhysMem is destroyed. The driver exports the same fd every time, so
// only the first export needs recording.
static void
recordDriverExportFd(ur::level_zero::ur_physical_mem_handle_t_ &PhysMem,
                     int Fd) {
  std::scoped_lock<ur_shared_mutex> Lock(PhysMem.Mutex);
  if (PhysMem.ZeExportFd == Fd)
    return;
  struct stat St;
  if (fstat(Fd, &St) != 0)
    return;
  PhysMem.ZeExportFd = Fd;
  PhysMem.ZeExportFdDev = static_cast<uint64_t>(St.st_dev);
  PhysMem.ZeExportFdIno = static_cast<uint64_t>(St.st_ino);
}

// WORKAROUND: the Level Zero spec says the fd exported by
// zePhysicalMemGetProperties is owned by the driver, but the driver does not
// close it in zePhysicalMemDestroy, and offers no call that releases it
// (zeMemPutIpcHandle does not). Left alone, every exported physical memory
// object leaks one fd, which also keeps its DMA-BUF alive.
//
// Until the driver is fixed, close that fd here, once the driver object is
// gone. Each DMA-BUF has its own inode, so to stay correct with a driver that
// does close the fd, only close it if it still refers to the same DMA-BUF: if
// the driver closed it, the fd number is either unused or has been reused for
// something else.
// TODO: remove once zePhysicalMemDestroy closes the fd it exported
// (GSD-14472).
static void
closeDriverExportFd(ur::level_zero::ur_physical_mem_handle_t_ &PhysMem) {
  std::scoped_lock<ur_shared_mutex> Lock(PhysMem.Mutex);
  if (PhysMem.ZeExportFd < 0)
    return;
  struct stat St;
  if (fstat(PhysMem.ZeExportFd, &St) == 0 &&
      static_cast<uint64_t>(St.st_dev) == PhysMem.ZeExportFdDev &&
      static_cast<uint64_t>(St.st_ino) == PhysMem.ZeExportFdIno)
    close(PhysMem.ZeExportFd);
  PhysMem.ZeExportFd = -1;
}
#endif // __linux__

ur_result_t urPhysicalMemCreate(::ur_context_handle_t hContextOpque,
                                ::ur_device_handle_t hDeviceOpque, size_t size,
                                const ur_physical_mem_properties_t *pProperties,
                                ::ur_physical_mem_handle_t *phPhysicalMem) {
  auto hContext = v2_cast(hContextOpque);
  auto hDevice = common_cast(hDeviceOpque);

  ZeStruct<ze_physical_mem_desc_t> PhysicalMemDesc;
  PhysicalMemDesc.flags = 0;
  PhysicalMemDesc.size = size;

  // If IPC export is requested, chain in the export descriptor so the
  // physical memory can later be shared via urIPCGetPhysMemHandleExp.
  bool EnableIpc =
      pProperties && (pProperties->flags & UR_PHYSICAL_MEM_FLAG_ENABLE_IPC);
  std::optional<ze_external_memory_export_desc_t> ExportDesc;
  if (EnableIpc) {
    ExportDesc = ze_external_memory_export_desc_t{};
    ExportDesc->stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
    ExportDesc->pNext = nullptr;
    ExportDesc->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD;
    PhysicalMemDesc.pNext = &ExportDesc.value();
  }

  ze_physical_mem_handle_t ZePhysicalMem;
  ZE2UR_CALL(zePhysicalMemCreate, (hContext->getZeHandle(), hDevice->ZeDevice,
                                   &PhysicalMemDesc, &ZePhysicalMem));
  try {
    *phPhysicalMem = common_cast(new ur_physical_mem_handle_t_(
        ZePhysicalMem, hContextOpque, hDevice, size, EnableIpc));
  } catch (const std::bad_alloc &) {
    zePhysicalMemDestroy(hContext->getZeHandle(), ZePhysicalMem);
    return UR_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  } catch (...) {
    zePhysicalMemDestroy(hContext->getZeHandle(), ZePhysicalMem);
    return UR_RESULT_ERROR_UNKNOWN;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t urPhysicalMemRetain(::ur_physical_mem_handle_t hPhysicalMemOpque) {
  common_cast(hPhysicalMemOpque)->RefCount.retain();
  return UR_RESULT_SUCCESS;
}

ur_result_t urPhysicalMemRelease(::ur_physical_mem_handle_t hPhysicalMemOpque) {
  auto hPhysicalMem = common_cast(hPhysicalMemOpque);
  if (!hPhysicalMem->RefCount.release())
    return UR_RESULT_SUCCESS;

  if (checkL0LoaderTeardown()) {
    ZE2UR_CALL(zePhysicalMemDestroy,
               (v2_cast(hPhysicalMem->Context)->getZeHandle(),
                hPhysicalMem->ZePhysicalMem));
  }
#ifdef __linux__
  closeDriverExportFd(*hPhysicalMem);
#endif
  delete hPhysicalMem;

  return UR_RESULT_SUCCESS;
}

ur_result_t urPhysicalMemGetInfo(::ur_physical_mem_handle_t hPhysicalMemOpque,
                                 ur_physical_mem_info_t propName,
                                 size_t propSize, void *pPropValue,
                                 size_t *pPropSizeRet) {
  UrReturnHelper ReturnValue(propSize, pPropValue, pPropSizeRet);

  auto hPhysicalMem = common_cast(hPhysicalMemOpque);

  switch (propName) {
  case UR_PHYSICAL_MEM_INFO_CONTEXT:
    return ReturnValue(hPhysicalMem->Context);
  case UR_PHYSICAL_MEM_INFO_DEVICE:
    return ReturnValue(common_cast(hPhysicalMem->Device));
  case UR_PHYSICAL_MEM_INFO_SIZE:
    return ReturnValue(hPhysicalMem->Size);
  case UR_PHYSICAL_MEM_INFO_PROPERTIES: {
    ur_physical_mem_flags_t Flags = static_cast<ur_physical_mem_flags_t>(0);
    if (hPhysicalMem->EnableIpc)
      Flags = UR_PHYSICAL_MEM_FLAG_ENABLE_IPC;
    ur_physical_mem_properties_t Props = {
        UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES, nullptr, Flags};
    return ReturnValue(Props);
  }
  case UR_PHYSICAL_MEM_INFO_REFERENCE_COUNT:
    return ReturnValue(hPhysicalMem->RefCount.getCount());
  default:
    return UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}

ur_result_t urIPCGetPhysMemHandleExp(::ur_context_handle_t,
                                     ::ur_physical_mem_handle_t hPhysMemOpque,
                                     void **ppIPCPhysMemHandleData,
                                     size_t *pIPCPhysMemHandleDataSizeRet) {
#ifdef __linux__
  auto hPhysMem = common_cast(hPhysMemOpque);
  if (!hPhysMem->EnableIpc)
    return UR_RESULT_ERROR_INVALID_ARGUMENT;

  // Export the physical memory object as an opaque file descriptor.
  ze_external_memory_export_fd_t ExportFd = {};
  ExportFd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
  ExportFd.pNext = nullptr;
  ExportFd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD;
  // Initialize to -1 so we can detect a call that succeeds without producing
  // an fd.
  ExportFd.fd = -1;

  ze_physical_mem_properties_t Props = {};
  Props.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES;
  Props.pNext = &ExportFd;

  // Use hPhysMem->Context (the creation context) rather than the caller's
  // hContext: zePhysicalMemGetProperties requires the same context that was
  // used to create the object.
  ze_result_t ZeRes = ZE_CALL_NOCHECK(
      zePhysicalMemGetProperties, (v2_cast(hPhysMem->Context)->getZeHandle(),
                                   hPhysMem->ZePhysicalMem, &Props));
  if (ZeRes != ZE_RESULT_SUCCESS)
    return ze2urResult(ZeRes);

  if (ExportFd.fd < 0)
    return UR_RESULT_ERROR_INVALID_VALUE;

  // The exported fd is owned by the driver, which returns the same fd on every
  // export of this physical memory object and keeps it open until the object
  // is destroyed (see closeDriverExportFd). So the handle data is the same
  // for every export and needs no resources of its own: it is stored in the
  // physical memory object and every call returns a pointer to that instance.
  // Cross-process consumers use pidfd_getfd(2) to obtain their own duplicate
  // of the fd.
  // Callers read the handle data without holding Mutex, so it is written only
  // once, on the first export. A driver that returned a different fd later
  // would break the assumption above; report that instead of changing handle
  // data that earlier callers may be reading.
  {
    std::scoped_lock<ur_shared_mutex> Lock(hPhysMem->Mutex);
    if (hPhysMem->IpcHandleData.Fd < 0) {
      hPhysMem->IpcHandleData.Pid = getpid();
      hPhysMem->IpcHandleData.Fd = ExportFd.fd;
      hPhysMem->IpcHandleData.Size = hPhysMem->Size;
    } else if (hPhysMem->IpcHandleData.Fd != ExportFd.fd) {
      UR_LOG(ERR,
             "urIPCGetPhysMemHandleExp: the driver exported fd {} for a "
             "physical memory object it previously exported as fd {}",
             ExportFd.fd, hPhysMem->IpcHandleData.Fd);
      return UR_RESULT_ERROR_UNKNOWN;
    }
  }

  recordDriverExportFd(*hPhysMem, ExportFd.fd);

  *ppIPCPhysMemHandleData = &hPhysMem->IpcHandleData;
  *pIPCPhysMemHandleDataSizeRet = sizeof(ZeIPCPhysMemHandleData);
  return UR_RESULT_SUCCESS;
#else
  (void)hPhysMemOpque;
  (void)ppIPCPhysMemHandleData;
  (void)pIPCPhysMemHandleDataSizeRet;
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif // __linux__
}

ur_result_t urIPCPutPhysMemHandleExp(::ur_context_handle_t,
                                     const void *pIPCPhysMemHandleData) {
#ifdef __linux__
  // Nothing to release: the handle data is part of the physical memory object
  // it was exported from, and the fd it names is owned by the driver. Both go
  // away when that object is destroyed, whether or not this is called.
  (void)pIPCPhysMemHandleData;
  return UR_RESULT_SUCCESS;
#else
  (void)pIPCPhysMemHandleData;
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif // __linux__
}

ur_result_t urIPCOpenPhysMemHandleExp(::ur_context_handle_t hContextOpque,
                                      ::ur_device_handle_t hDeviceOpque,
                                      const void *pIPCPhysMemHandleData,
                                      size_t ipcPhysMemHandleDataSize,
                                      ::ur_physical_mem_handle_t *phPhysMem) {
#ifdef __linux__
  auto hContext = v2_cast(hContextOpque);
  auto hDevice = common_cast(hDeviceOpque);

  if (ipcPhysMemHandleDataSize != sizeof(ZeIPCPhysMemHandleData))
    return UR_RESULT_ERROR_INVALID_VALUE;

  auto *HandleData =
      static_cast<const ZeIPCPhysMemHandleData *>(pIPCPhysMemHandleData);

  if (HandleData->Fd < 0 || HandleData->Pid <= 0 || HandleData->Size == 0)
    return UR_RESULT_ERROR_INVALID_VALUE;

  // Obtain a usable fd in the current process.  For same-process opens
  // (e.g. conformance tests) dup() suffices.  For cross-process opens
  // use ur_duplicate_fd() which calls pidfd_getfd(2) (Linux 5.6+) and
  // requires the exporting process to be ptrace-accessible.
  int ImportFdNum = -1;
  if (HandleData->Pid == getpid()) {
    ImportFdNum = dup(HandleData->Fd);
    if (ImportFdNum < 0)
      return UR_RESULT_ERROR_INVALID_VALUE;
  } else {
    ImportFdNum = ur_duplicate_fd(HandleData->Pid, HandleData->Fd);
    if (ImportFdNum < 0)
      return errno == EPERM     ? UR_RESULT_ERROR_INVALID_ARGUMENT
             : errno == ENOTSUP ? UR_RESULT_ERROR_UNSUPPORTED_FEATURE
                                : UR_RESULT_ERROR_INVALID_VALUE;
  }

  ze_external_memory_import_fd_t ImportFd = {};
  ImportFd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
  ImportFd.pNext = nullptr;
  ImportFd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD;
  ImportFd.fd = ImportFdNum;

  ZeStruct<ze_physical_mem_desc_t> PhysMemDesc;
  PhysMemDesc.pNext = &ImportFd;
  PhysMemDesc.flags = 0;
  PhysMemDesc.size = HandleData->Size;

  ze_physical_mem_handle_t ZePhysMem;
  ze_result_t ZeRes = zePhysicalMemCreate(
      hContext->getZeHandle(), hDevice->ZeDevice, &PhysMemDesc, &ZePhysMem);
  // Driver has dup'd ImportFdNum internally; close our copy now.
  close(ImportFdNum);

  if (ZeRes != ZE_RESULT_SUCCESS)
    return ze2urResult(ZeRes);

  try {
    *phPhysMem = common_cast(
        new ur_physical_mem_handle_t_(ZePhysMem, hContextOpque, hDevice,
                                      HandleData->Size, /*EnableIpc=*/true));
  } catch (const std::bad_alloc &) {
    zePhysicalMemDestroy(hContext->getZeHandle(), ZePhysMem);
    return UR_RESULT_ERROR_OUT_OF_HOST_MEMORY;
  } catch (...) {
    zePhysicalMemDestroy(hContext->getZeHandle(), ZePhysMem);
    return UR_RESULT_ERROR_UNKNOWN;
  }
  return UR_RESULT_SUCCESS;
#else
  (void)hContextOpque;
  (void)hDeviceOpque;
  (void)pIPCPhysMemHandleData;
  (void)ipcPhysMemHandleDataSize;
  (void)phPhysMem;
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif // __linux__
}

ur_result_t urIPCClosePhysMemHandleExp(::ur_context_handle_t hContextOpque,
                                       ::ur_physical_mem_handle_t hPhysMem) {
  // Delegate to urPhysicalMemRelease so the refcount is respected: if the
  // handle has been retained (refcount > 1) it will not be destroyed until
  // all references are released.
  (void)hContextOpque;
  return v2::urPhysicalMemRelease(hPhysMem);
}

} // namespace ur::level_zero::v2
