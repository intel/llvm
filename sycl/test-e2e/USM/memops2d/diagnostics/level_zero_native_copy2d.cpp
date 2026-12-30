// #23392 diagnostic: reproduce the 2D copy corruption using raw Level Zero
// (zeCommandListAppendMemoryCopyRegion) directly, with no SYCL and no UR
// in the call path at all, to check whether the bug is reproducible below
// the SYCL/UR layer entirely. Does not assume SYCL's L0v2 adapter maps
// ext_oneapi_copy2d onto this exact API - that still needs to be verified
// against a UR trace before interpreting a PASS here as "the bug is only
// in SYCL/UR", and a FAIL here as "the bug is identical to the SYCL one".
//
// Picks a GPU device directly via the Level Zero API (zeDeviceGetProperties),
// not via ONEAPI_DEVICE_SELECTOR, since there's no SYCL runtime here; prints
// the selected device's name so CI logs can confirm it's the expected card.
//
// Usage: %t.out <variant>, where <variant> is one of:
//   immediate_event      - immediate command list, zeEventHostSynchronize
//   immediate_host_sync  - immediate command list, zeCommandListHostSynchronize
//   regular              - regular command list + queue,
//   zeCommandQueueSynchronize
//
// Exit codes (matching the SYCL diagnostics' bash-loop classification):
//   0  - copy verified correct
//   1  - copy completed but the data is wrong (prints "did not match the
//        expected value", grep-compatible with the other diagnostics)
//   2  - infrastructure error (no GPU, a Level Zero call failed, bad usage)
//
// REQUIRES: level_zero_dev_kit
// RUN: %clangxx -std=c++17 %s %level_zero_options -o %t.out
// This program selects its own GPU via the Level Zero API and skips
// cleanly (prints skipped=... and exits 0) if none is found, so unlike
// the SYCL diagnostics there's no separate adapter-availability probe
// needed here. Each variant always exits 0 itself (recording any
// corruption into %t.diag_failures instead), so one variant's findings
// can't stop the others from running; a single RUN line at the end
// surfaces the accumulated result. Skipped runs (no GPU/driver) are
// counted separately from real passes so a silent skip can't be
// mistaken for a clean repro attempt; %t.native_summary.log always gets
// at least the device line and one summary line per variant, so there's
// a non-empty log to inspect even when every iteration passes (CI
// prunes empty logs before upload, which would otherwise hide a fully
// clean run).
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=immediate_event" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out immediate_event > %t.immediate_event$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.immediate_event$i.log >> %t.native_summary.log || true; fi; \
// RUN:     if grep -q "skipped=" %t.immediate_event$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.immediate_event$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=immediate_event iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=immediate_event iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=immediate_event iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=immediate_event mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=immediate_host_sync" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out immediate_host_sync > %t.immediate_host_sync$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.immediate_host_sync$i.log >> %t.native_summary.log || true; fi; \
// RUN:     if grep -q "skipped=" %t.immediate_host_sync$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.immediate_host_sync$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=immediate_host_sync iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=immediate_host_sync iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=immediate_host_sync iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=immediate_host_sync mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=regular" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out regular > %t.regular$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.regular$i.log >> %t.native_summary.log || true; fi; \
// RUN:     if grep -q "skipped=" %t.regular$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.regular$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=regular iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=regular iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=regular iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=regular mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// Surface any corruption the 3 variants above recorded, now that they've
// all had a chance to run regardless of each other's outcome.
// RUN: bash -c '[ ! -s %t.diag_failures ] && exit 0; echo "[MEMOPS2D] diagnostic variant(s) detected corruption:"; cat %t.diag_failures; exit 1'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include <level_zero/ze_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr size_t Width = 30;  // bytes per row (char, no padding)
constexpr size_t Height = 21; // rows
constexpr size_t Elems = Width * Height;
constexpr uint8_t ExpectedByte = 'f';

void checkZe(ze_result_t Result, const char *What) {
  if (Result != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "[MEMOPS2D] l0native error: %s failed (0x%x)\n", What,
                 static_cast<unsigned>(Result));
    std::exit(2);
  }
}

// Mirrors memops2d_utils.hpp's reportMismatches: total count, first/last
// index, and whether the mismatched region is a contiguous trailing block
// still holding the pre-copy zero pattern (consistent with a truncated
// transfer) - without depending on any SYCL/UR header.
int verify(const std::vector<uint8_t> &Results) {
  size_t Mismatches = 0, FirstMismatch = Elems, LastMismatch = 0;
  bool AllMismatchesAreZero = true;
  for (size_t I = 0; I < Elems; ++I) {
    if (Results[I] != ExpectedByte) {
      if (Mismatches == 0)
        FirstMismatch = I;
      LastMismatch = I;
      if (Results[I] != 0)
        AllMismatchesAreZero = false;
      if (Mismatches < 30)
        std::printf("[MEMOPS2D] l0native value at %zu did not match the "
                    "expected value; 0x%02x != 0x%02x\n",
                    I, Results[I], ExpectedByte);
      ++Mismatches;
    }
  }
  if (Mismatches) {
    bool IsContiguousTrailingRegion =
        (LastMismatch - FirstMismatch + 1 == Mismatches) &&
        (LastMismatch == Elems - 1);
    std::printf(
        "[MEMOPS2D] l0native total mismatches: %zu / %zu (first=%zu, "
        "last=%zu, contiguous-trailing=%s, all-mismatches-still-zero=%s)\n",
        Mismatches, Elems, FirstMismatch, LastMismatch,
        IsContiguousTrailingRegion ? "yes" : "no",
        AllMismatchesAreZero ? "yes" : "no");
  }
  return Mismatches ? 1 : 0;
}

ze_device_handle_t pickGpuDevice() {
  uint32_t DriverCount = 0;
  checkZe(zeDriverGet(&DriverCount, nullptr), "zeDriverGet (count)");
  std::vector<ze_driver_handle_t> Drivers(DriverCount);
  checkZe(zeDriverGet(&DriverCount, Drivers.data()), "zeDriverGet");

  for (ze_driver_handle_t Driver : Drivers) {
    uint32_t DeviceCount = 0;
    checkZe(zeDeviceGet(Driver, &DeviceCount, nullptr), "zeDeviceGet (count)");
    std::vector<ze_device_handle_t> Devices(DeviceCount);
    checkZe(zeDeviceGet(Driver, &DeviceCount, Devices.data()), "zeDeviceGet");

    for (ze_device_handle_t Device : Devices) {
      ze_device_properties_t Props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
      checkZe(zeDeviceGetProperties(Device, &Props), "zeDeviceGetProperties");
      if (Props.type == ZE_DEVICE_TYPE_GPU) {
        std::printf("[MEMOPS2D] l0native device=%s\n", Props.name);
        return Device;
      }
    }
  }
  return nullptr;
}

uint32_t pickQueueOrdinal(ze_device_handle_t Device) {
  uint32_t GroupCount = 0;
  checkZe(zeDeviceGetCommandQueueGroupProperties(Device, &GroupCount, nullptr),
          "zeDeviceGetCommandQueueGroupProperties (count)");
  std::vector<ze_command_queue_group_properties_t> Groups(
      GroupCount, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
  checkZe(zeDeviceGetCommandQueueGroupProperties(Device, &GroupCount,
                                                 Groups.data()),
          "zeDeviceGetCommandQueueGroupProperties");

  // Prefer a dedicated copy-capable group (relevant on DG2, which has
  // separate copy engines), falling back to group 0 (compute, which can
  // always also do copies).
  for (uint32_t I = 0; I < GroupCount; ++I)
    if (Groups[I].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)
      return I;
  return 0;
}

} // namespace

int main(int Argc, char **Argv) {
  if (Argc != 2) {
    std::fprintf(stderr,
                 "[MEMOPS2D] l0native usage: %s "
                 "<immediate_event|immediate_host_sync|regular>\n",
                 Argv[0]);
    return 2;
  }
  std::string Variant = Argv[1];

  // No driver/GPU present (e.g. a CI job without Level Zero hardware) is a
  // clean skip, not an infrastructure failure.
  if (zeInit(0) != ZE_RESULT_SUCCESS) {
    std::printf("[MEMOPS2D] l0native skipped=zeInit_failed\n");
    return 0;
  }

  ze_device_handle_t Device = pickGpuDevice();
  if (!Device) {
    std::printf("[MEMOPS2D] l0native skipped=no_gpu_device\n");
    return 0;
  }

  ze_driver_handle_t Driver;
  {
    // zeInit succeeded and Device came from some driver; re-derive it via
    // the device's own properties is not exposed, so just re-enumerate.
    uint32_t DriverCount = 0;
    checkZe(zeDriverGet(&DriverCount, nullptr), "zeDriverGet (count)");
    std::vector<ze_driver_handle_t> Drivers(DriverCount);
    checkZe(zeDriverGet(&DriverCount, Drivers.data()), "zeDriverGet");
    Driver = Drivers[0];
  }

  ze_context_desc_t ContextDesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
  ze_context_handle_t Context;
  checkZe(zeContextCreate(Driver, &ContextDesc, &Context), "zeContextCreate");

  uint32_t Ordinal = pickQueueOrdinal(Device);

  ze_host_mem_alloc_desc_t HostDesc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  ze_device_mem_alloc_desc_t DeviceDesc{
      ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};

  void *Src = nullptr, *Dst = nullptr;
  checkZe(zeMemAllocHost(Context, &HostDesc, Elems, 1, &Src),
          "zeMemAllocHost (src)");
  checkZe(zeMemAllocDevice(Context, &DeviceDesc, Elems, 1, Device, &Dst),
          "zeMemAllocDevice (dst)");
  std::memset(Src, ExpectedByte, Elems);

  ze_command_list_desc_t ListDesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  ListDesc.commandQueueGroupOrdinal = Ordinal;

  ze_copy_region_t SrcRegion{0, 0, 0, Width, static_cast<uint32_t>(Height), 1};
  ze_copy_region_t DstRegion = SrcRegion;
  uint8_t ZeroPattern = 0;

  if (Variant == "immediate_event" || Variant == "immediate_host_sync") {
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t List;
    checkZe(zeCommandListCreateImmediate(Context, Device, &QueueDesc, &List),
            "zeCommandListCreateImmediate");

    checkZe(zeCommandListAppendMemoryFill(List, Dst, &ZeroPattern, 1, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryFill");

    if (Variant == "immediate_event") {
      ze_event_pool_desc_t PoolDesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
      PoolDesc.count = 1;
      PoolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
      ze_event_pool_handle_t Pool;
      checkZe(zeEventPoolCreate(Context, &PoolDesc, 1, &Device, &Pool),
              "zeEventPoolCreate");
      ze_event_desc_t EventDesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
      EventDesc.index = 0;
      EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      EventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t Event;
      checkZe(zeEventCreate(Pool, &EventDesc, &Event), "zeEventCreate");

      checkZe(zeCommandListAppendMemoryCopyRegion(List, Dst, &DstRegion, Width,
                                                  0, Src, &SrcRegion, Width, 0,
                                                  Event, 0, nullptr),
              "zeCommandListAppendMemoryCopyRegion");
      checkZe(zeEventHostSynchronize(Event, UINT64_MAX),
              "zeEventHostSynchronize");
      zeEventDestroy(Event);
      zeEventPoolDestroy(Pool);
    } else {
      checkZe(zeCommandListAppendMemoryCopyRegion(List, Dst, &DstRegion, Width,
                                                  0, Src, &SrcRegion, Width, 0,
                                                  nullptr, 0, nullptr),
              "zeCommandListAppendMemoryCopyRegion");
      checkZe(zeCommandListHostSynchronize(List, UINT64_MAX),
              "zeCommandListHostSynchronize");
    }
    zeCommandListDestroy(List);
  } else if (Variant == "regular") {
    ze_command_list_handle_t List;
    checkZe(zeCommandListCreate(Context, Device, &ListDesc, &List),
            "zeCommandListCreate");
    checkZe(zeCommandListAppendMemoryFill(List, Dst, &ZeroPattern, 1, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryFill");
    checkZe(zeCommandListAppendMemoryCopyRegion(List, Dst, &DstRegion, Width, 0,
                                                Src, &SrcRegion, Width, 0,
                                                nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopyRegion");
    checkZe(zeCommandListClose(List), "zeCommandListClose");

    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_queue_handle_t Queue;
    checkZe(zeCommandQueueCreate(Context, Device, &QueueDesc, &Queue),
            "zeCommandQueueCreate");
    checkZe(zeCommandQueueExecuteCommandLists(Queue, 1, &List, nullptr),
            "zeCommandQueueExecuteCommandLists");
    checkZe(zeCommandQueueSynchronize(Queue, UINT64_MAX),
            "zeCommandQueueSynchronize");
    zeCommandQueueDestroy(Queue);
    zeCommandListDestroy(List);
  } else {
    std::fprintf(stderr, "[MEMOPS2D] l0native error: unknown variant %s\n",
                 Variant.c_str());
    return 2;
  }

  // Dst is device-only memory on a discrete GPU; copy it back to a host
  // buffer for verification using a plain linear (non-region) copy.
  std::vector<uint8_t> ResultsHost(Elems);
  {
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t List;
    checkZe(zeCommandListCreateImmediate(Context, Device, &QueueDesc, &List),
            "zeCommandListCreateImmediate (readback)");
    checkZe(zeCommandListAppendMemoryCopy(List, ResultsHost.data(), Dst, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
    checkZe(zeCommandListHostSynchronize(List, UINT64_MAX),
            "zeCommandListHostSynchronize (readback)");
    zeCommandListDestroy(List);
  }

  int Result = verify(ResultsHost);

  zeMemFree(Context, Src);
  zeMemFree(Context, Dst);
  zeContextDestroy(Context);

  return Result;
}
