// #23392 diagnostic: reproduce the 2D copy corruption using raw Level Zero
// directly, with no SYCL and no UR in the call path at all, to check
// whether the bug is reproducible below the SYCL/UR layer entirely.
//
// CONFIRMED (by reading unified-runtime's source, not assumed): on L0v2,
// unified-runtime/source/adapters/level_zero/v2/context.cpp hardcodes
// UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT=false (no env var override, unlike
// v1's UR_L0_USE_NATIVE_USM_MEMCPY2D), so
// sycl/source/detail/memory_manager.cpp::copy_2d_usm() ALWAYS takes its
// row-by-row fallback for ext_oneapi_copy2d on USM pointers: Height
// separate non-blocking urEnqueueUSMMemcpy (1D) calls, one per row, each
// with its own event, followed by one urEnqueueEventsWait that coalesces
// all of them into a single completion event.
// zeCommandListAppendMemoryCopyRegion (what the
// immediate_event/immediate_host_sync/regular variants below use) is NEVER
// reached this way - it's dead code for this specific SYCL API on L0v2. The
// row_by_row variant mimics this path, but on a single list.
//
// FIRST REAL-HARDWARE RESULTS (Arc A750): "regular" and "row_by_row" both
// initially showed 100%/98%-of-iterations DETERMINISTIC corruption - the
// readback always read back the pre-copy zero-fill pattern, byte for byte
// identical every time. Giving row_by_row's row copies an explicit
// fill->row event dependency (instead of relying on implicit same-list
// ordering, matching row_by_row_4lists, which already did this) fixed it
// to 100% pass. "regular" (non-immediate list + explicit queue
// submission) still fails 100% even with the same explicit fill->copy
// dependency added, so it now also appends an explicit
// zeCommandListAppendBarrier between the write and the readback, to test
// whether a full barrier (rather than a specific event wait-list) is
// needed for the write to become visible there.
//
// CONFIRMED a second, likely more important detail: the default SYCL queue
// is out-of-order (our test and the original copy2d_common.hpp both use a
// plain `queue Q` with no in_order property), and
// ur_queue_immediate_out_of_order_t spreads EVERY enqueue - including each
// row's urEnqueueUSMMemcpy and the final urEnqueueEventsWait - across 4
// immediate command lists in round-robin
// (queue_immediate_out_of_order.hpp: numCommandLists = 4,
// getNextCommandListId() just does commandListIndex++ % 4 unless a
// graph-capture dependency forces otherwise). For Height=21 rows, that's
// rows 0,1,2,3,0,1,...,0 on lists 0-3, then the coalescing wait+signal on
// list (21 % 4). row_by_row_4lists mimics this exact multi-list structure;
// row_by_row (single list) is kept as a simpler control.
//
// CONFIRMED a third detail: unified-runtime's v2/queue_create.cpp
// (eventFlagsFromQueueFlags) always requests EVENT_FLAGS_COUNTER for every
// queue unless profiling is requested, and v2/event_provider_counter.cpp
// creates those as Level Zero "counter-based events" via
// zeEventCounterBasedCreate (flags IMMEDIATE | NON_IMMEDIATE |
// HOST_VISIBLE, signal scope HOST) - NOT the classic zeEventPoolCreate +
// zeEventCreate pair row_by_row/row_by_row_4lists use. Counter-based
// events are a distinct, newer driver code path designed specifically for
// cross-command-list synchronization, so row_by_row_4lists_counter
// reproduces the 4-list topology with this event kind instead, to check
// whether any corruption is specific to it.
//
// FIRST REAL-HARDWARE RESULTS (Arc A750): once regular/row_by_row's
// synchronization bugs were fixed (explicit event dependencies, plus a
// barrier for regular), ALL single-2D-copy variants above pass 100%
// cleanly - the 4-list round-robin + counter-based-events topology,
// tested in isolation with just ONE 2D copy, does not reproduce the
// corruption on its own. But the ORIGINAL failing SYCL test's Test 7 is
// not one isolated 2D copy - it's 4 CHAINED, cross-dependent 2D copies
// (copy_common.hpp's "2D copy from 2x2 grid of rectangles"), and an
// isolated single-copy reproduction of just Test 7's geometry
// (copy2d_char_pitched_host_to_device.cpp) also passed cleanly, while
// the real, full 4-copy Test 7 (as the 7th of 7 subtests in the
// original file) failed. test7_chain/test7_chain_counter reproduce
// Test 7's FULL 4-copy chained structure instead, to isolate whether
// that internal complexity - not just queue history from Tests 1-6 - is
// what's needed.
//
// Picks a GPU device directly via the Level Zero API (zeDeviceGetProperties),
// not via ONEAPI_DEVICE_SELECTOR, since there's no SYCL runtime here; prints
// the selected device's name so CI logs can confirm it's the expected card.
//
// Usage: %t.out <variant>, where <variant> is one of:
//   immediate_event      - immediate command list, region copy,
//   zeEventHostSynchronize
//   immediate_host_sync  - immediate command list, region copy,
//   zeCommandListHostSynchronize
//   regular              - regular command list + queue, region copy,
//   zeCommandQueueSynchronize
//   row_by_row           - one immediate command list, Height separate 1D
//   copies + one coalescing multi-event wait/signal
//   row_by_row_4lists    - same, but copies round-robined across 4
//   immediate command lists and the coalescing wait/signal on the next list
//   in rotation, matching ur_queue_immediate_out_of_order_t exactly
//   row_by_row_4lists_counter - same 4-list topology, but using
//   zeEventCounterBasedCreate events instead of a classic event pool,
//   matching the real adapter's default event kind exactly
//   test7_chain         - the FULL copy2d_common.hpp "Test 7": 4 chained
//   2D copies (each a row-by-row fallback) sharing one continuously
//   advancing round-robin counter across 4 immediate lists, classic
//   pool events
//   test7_chain_counter - same, but with counter-based events throughout
//
// Exit codes (matching the SYCL diagnostics' bash-loop classification):
//   0  - copy verified correct
//   1  - copy completed but the data is wrong (prints "did not match the
//        expected value", grep-compatible with the other diagnostics)
//   2  - infrastructure error (no GPU, a Level Zero call failed, bad usage)
//
// REQUIRES: level_zero_dev_kit
// RUN: %clangxx -std=c++17 -Wno-unused-command-line-argument %s %level_zero_options -o %t.out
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
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.immediate_event$i.log > %t.immediate_event$i.log.filtered; mv %t.immediate_event$i.log.filtered %t.immediate_event$i.log; \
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
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.immediate_host_sync$i.log > %t.immediate_host_sync$i.log.filtered; mv %t.immediate_host_sync$i.log.filtered %t.immediate_host_sync$i.log; \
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
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.regular$i.log > %t.regular$i.log.filtered; mv %t.regular$i.log.filtered %t.regular$i.log; \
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
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=row_by_row" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out row_by_row > %t.row_by_row$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.row_by_row$i.log >> %t.native_summary.log || true; fi; \
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.row_by_row$i.log > %t.row_by_row$i.log.filtered; mv %t.row_by_row$i.log.filtered %t.row_by_row$i.log; \
// RUN:     if grep -q "skipped=" %t.row_by_row$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.row_by_row$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=row_by_row iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=row_by_row mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=row_by_row_4lists" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out row_by_row_4lists > %t.row_by_row_4lists$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.row_by_row_4lists$i.log >> %t.native_summary.log || true; fi; \
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.row_by_row_4lists$i.log > %t.row_by_row_4lists$i.log.filtered; mv %t.row_by_row_4lists$i.log.filtered %t.row_by_row_4lists$i.log; \
// RUN:     if grep -q "skipped=" %t.row_by_row_4lists$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.row_by_row_4lists$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row_4lists iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row_4lists iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=row_by_row_4lists iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=row_by_row_4lists mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=row_by_row_4lists_counter" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     %{run-unfiltered-devices} %t.out row_by_row_4lists_counter > %t.row_by_row_4lists_counter$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.row_by_row_4lists_counter$i.log >> %t.native_summary.log || true; fi; \
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.row_by_row_4lists_counter$i.log > %t.row_by_row_4lists_counter$i.log.filtered; mv %t.row_by_row_4lists_counter$i.log.filtered %t.row_by_row_4lists_counter$i.log; \
// RUN:     if grep -q "skipped=" %t.row_by_row_4lists_counter$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.row_by_row_4lists_counter$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row_4lists_counter iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=row_by_row_4lists_counter iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=row_by_row_4lists_counter iterations=100 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=row_by_row_4lists_counter mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=test7_chain" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     %{run-unfiltered-devices} %t.out test7_chain > %t.test7_chain$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.test7_chain$i.log >> %t.native_summary.log || true; fi; \
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.test7_chain$i.log > %t.test7_chain$i.log.filtered; mv %t.test7_chain$i.log.filtered %t.test7_chain$i.log; \
// RUN:     if grep -q "skipped=" %t.test7_chain$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.test7_chain$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=test7_chain iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=test7_chain iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=test7_chain iterations=500 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=test7_chain mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=test7_chain_counter" | tee -a %t.native_summary.log; \
// RUN:   passed=0; mismatches=0; other_failures=0; skipped=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     %{run-unfiltered-devices} %t.out test7_chain_counter > %t.test7_chain_counter$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if [ $i -eq 1 ]; then grep "^\[MEMOPS2D\] l0native device=" %t.test7_chain_counter$i.log >> %t.native_summary.log || true; fi; \
// RUN:     grep -v "^\[MEMOPS2D\] l0native device=" %t.test7_chain_counter$i.log > %t.test7_chain_counter$i.log.filtered; mv %t.test7_chain_counter$i.log.filtered %t.test7_chain_counter$i.log; \
// RUN:     if grep -q "skipped=" %t.test7_chain_counter$i.log; then \
// RUN:       skipped=$((skipped + 1)); \
// RUN:     elif grep -q "did not match" %t.test7_chain_counter$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       echo "[MEMOPS2D] variant=test7_chain_counter iteration=$i result=mismatch"; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=test7_chain_counter iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] variant=test7_chain_counter iterations=500 passed=$passed mismatches=$mismatches other_failures=$other_failures skipped=$skipped" | tee -a %t.native_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=test7_chain_counter mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// Surface any corruption the 8 variants above recorded, now that they've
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
                 "<immediate_event|immediate_host_sync|regular|row_by_row|row_"
                 "by_row_4lists|row_by_row_4lists_counter|test7_chain|test7_"
                 "chain_counter>\n",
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

  // Dst is device-only memory on a discrete GPU, so it must be read back to
  // host-visible memory for verification. Each variant below appends this
  // readback copy to the SAME list it already used (right after its own
  // write commands), then does one more host-sync of that list, instead of
  // creating an unrelated list with no wait-event dependency: Level Zero
  // does not guarantee a brand-new list's unsynchronized read observes
  // writes completed on a different list just because the host separately
  // waited on those writes elsewhere.
  std::vector<uint8_t> ResultsHost(Elems);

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
    checkZe(zeCommandListAppendMemoryCopy(List, ResultsHost.data(), Dst, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
    checkZe(zeCommandListHostSynchronize(List, UINT64_MAX),
            "zeCommandListHostSynchronize (readback)");
    zeCommandListDestroy(List);
  } else if (Variant == "regular") {
    ze_command_list_handle_t List;
    checkZe(zeCommandListCreate(Context, Device, &ListDesc, &List),
            "zeCommandListCreate");

    ze_event_pool_desc_t PoolDesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
    PoolDesc.count = 1;
    PoolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    ze_event_pool_handle_t Pool;
    checkZe(zeEventPoolCreate(Context, &PoolDesc, 1, &Device, &Pool),
            "zeEventPoolCreate (regular)");
    ze_event_desc_t FillEventDesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
    FillEventDesc.index = 0;
    FillEventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    FillEventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ze_event_handle_t FillEvent;
    checkZe(zeEventCreate(Pool, &FillEventDesc, &FillEvent),
            "zeEventCreate (regular)");

    // Explicit fill->copy dependency rather than relying on this closed
    // list's own recorded order, for consistency with the other variants.
    checkZe(zeCommandListAppendMemoryFill(List, Dst, &ZeroPattern, 1, Elems,
                                          FillEvent, 0, nullptr),
            "zeCommandListAppendMemoryFill");
    checkZe(zeCommandListAppendMemoryCopyRegion(List, Dst, &DstRegion, Width, 0,
                                                Src, &SrcRegion, Width, 0,
                                                nullptr, 1, &FillEvent),
            "zeCommandListAppendMemoryCopyRegion");
    // Explicit full barrier before the readback: event wait-lists alone
    // did not change the (still 100% wrong) result, so try the heaviest
    // available Level Zero synchronization/visibility primitive next.
    checkZe(zeCommandListAppendBarrier(List, nullptr, 0, nullptr),
            "zeCommandListAppendBarrier (regular)");
    checkZe(zeCommandListAppendMemoryCopy(List, ResultsHost.data(), Dst, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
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
    zeEventDestroy(FillEvent);
    zeEventPoolDestroy(Pool);
    zeCommandListDestroy(List);
  } else if (Variant == "row_by_row") {
    // Mirrors the ACTUAL default SYCL/UR L0v2 path for ext_oneapi_copy2d on
    // USM pointers (unified-runtime's v2/context.cpp hardcodes
    // UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT=false, so
    // memory_manager.cpp::copy_2d_usm always takes its row-by-row fallback,
    // never the region-copy path the other variants above use): Height
    // separate 1D zeCommandListAppendMemoryCopy calls (one per row, each
    // with its own signal event), then a single
    // zeCommandListAppendWaitOnEvents + zeCommandListAppendSignalEvent to
    // coalesce all of them into one completion event - the same sequence as
    // ur_command_list_manager::appendUSMMemcpy (per row) followed by
    // ur_command_list_manager::appendEventsWait.
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t List;
    checkZe(zeCommandListCreateImmediate(Context, Device, &QueueDesc, &List),
            "zeCommandListCreateImmediate (row_by_row)");

    ze_event_pool_desc_t PoolDesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
    PoolDesc.count = static_cast<uint32_t>(Height) + 2; // fill + rows + final
    PoolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    ze_event_pool_handle_t Pool;
    checkZe(zeEventPoolCreate(Context, &PoolDesc, 1, &Device, &Pool),
            "zeEventPoolCreate (row_by_row)");

    auto MakeRowByRowEvent = [&](uint32_t Index) {
      ze_event_desc_t EventDesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
      EventDesc.index = Index;
      EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      EventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t Event;
      checkZe(zeEventCreate(Pool, &EventDesc, &Event),
              "zeEventCreate (row_by_row)");
      return Event;
    };

    // Explicit fill->row dependency (not just implicit same-list order):
    // matches row_by_row_4lists, which already does this and is the only
    // other row-copy-based variant that passes cleanly on real hardware.
    ze_event_handle_t FillEvent = MakeRowByRowEvent(0);
    checkZe(zeCommandListAppendMemoryFill(List, Dst, &ZeroPattern, 1, Elems,
                                          FillEvent, 0, nullptr),
            "zeCommandListAppendMemoryFill");

    std::vector<ze_event_handle_t> RowEvents(Height);
    for (size_t Row = 0; Row < Height; ++Row) {
      RowEvents[Row] = MakeRowByRowEvent(static_cast<uint32_t>(Row) + 1);

      void *RowDst = static_cast<uint8_t *>(Dst) + Row * Width;
      const void *RowSrc = static_cast<const uint8_t *>(Src) + Row * Width;
      checkZe(zeCommandListAppendMemoryCopy(List, RowDst, RowSrc, Width,
                                            RowEvents[Row], 1, &FillEvent),
              "zeCommandListAppendMemoryCopy (row)");
    }

    ze_event_handle_t FinalEvent =
        MakeRowByRowEvent(static_cast<uint32_t>(Height) + 1);

    checkZe(zeCommandListAppendWaitOnEvents(List, static_cast<uint32_t>(Height),
                                            RowEvents.data()),
            "zeCommandListAppendWaitOnEvents");
    checkZe(zeCommandListAppendSignalEvent(List, FinalEvent),
            "zeCommandListAppendSignalEvent");
    checkZe(zeEventHostSynchronize(FinalEvent, UINT64_MAX),
            "zeEventHostSynchronize (row_by_row)");

    checkZe(zeCommandListAppendMemoryCopy(List, ResultsHost.data(), Dst, Elems,
                                          nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
    checkZe(zeCommandListHostSynchronize(List, UINT64_MAX),
            "zeCommandListHostSynchronize (readback)");

    zeEventDestroy(FinalEvent);
    for (ze_event_handle_t Event : RowEvents)
      zeEventDestroy(Event);
    zeEventDestroy(FillEvent);
    zeEventPoolDestroy(Pool);
    zeCommandListDestroy(List);
  } else if (Variant == "row_by_row_4lists") {
    // Same per-row copy + coalescing wait/signal as row_by_row, but
    // distributed across 4 immediate command lists exactly like
    // ur_queue_immediate_out_of_order_t does for the default (out-of-order)
    // SYCL queue: queue_immediate_out_of_order.hpp's getNextCommandListId()
    // just round-robins commandListIndex++ % numCommandLists (4) for every
    // enqueue, with no attempt to keep a 2D copy's rows on one list. The
    // fill goes on list 0; row R goes on list R % 4; the coalescing
    // wait+signal goes on list Height % 4 - so it waits on events signaled
    // across up to 4 different lists, same as the real adapter.
    constexpr uint32_t NumLists = 4;
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t Lists[NumLists];
    for (uint32_t L = 0; L < NumLists; ++L)
      checkZe(
          zeCommandListCreateImmediate(Context, Device, &QueueDesc, &Lists[L]),
          "zeCommandListCreateImmediate (row_by_row_4lists)");

    ze_event_pool_desc_t PoolDesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
    PoolDesc.count = static_cast<uint32_t>(Height) + 2; // fill + rows + final
    PoolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    ze_event_pool_handle_t Pool;
    checkZe(zeEventPoolCreate(Context, &PoolDesc, 1, &Device, &Pool),
            "zeEventPoolCreate (row_by_row_4lists)");

    auto MakeEvent = [&](uint32_t Index) {
      ze_event_desc_t EventDesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
      EventDesc.index = Index;
      EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      EventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t Event;
      checkZe(zeEventCreate(Pool, &EventDesc, &Event),
              "zeEventCreate (row_by_row_4lists)");
      return Event;
    };

    ze_event_handle_t FillEvent = MakeEvent(0);
    checkZe(zeCommandListAppendMemoryFill(Lists[0], Dst, &ZeroPattern, 1, Elems,
                                          FillEvent, 0, nullptr),
            "zeCommandListAppendMemoryFill");

    std::vector<ze_event_handle_t> RowEvents(Height);
    for (size_t Row = 0; Row < Height; ++Row) {
      RowEvents[Row] = MakeEvent(static_cast<uint32_t>(Row) + 1);
      void *RowDst = static_cast<uint8_t *>(Dst) + Row * Width;
      const void *RowSrc = static_cast<const uint8_t *>(Src) + Row * Width;
      ze_command_list_handle_t RowList = Lists[Row % NumLists];
      checkZe(zeCommandListAppendMemoryCopy(RowList, RowDst, RowSrc, Width,
                                            RowEvents[Row], 1, &FillEvent),
              "zeCommandListAppendMemoryCopy (row)");
    }

    ze_event_handle_t FinalEvent = MakeEvent(static_cast<uint32_t>(Height) + 1);
    ze_command_list_handle_t FinalList = Lists[Height % NumLists];
    checkZe(zeCommandListAppendWaitOnEvents(
                FinalList, static_cast<uint32_t>(Height), RowEvents.data()),
            "zeCommandListAppendWaitOnEvents (row_by_row_4lists)");
    checkZe(zeCommandListAppendSignalEvent(FinalList, FinalEvent),
            "zeCommandListAppendSignalEvent (row_by_row_4lists)");
    checkZe(zeEventHostSynchronize(FinalEvent, UINT64_MAX),
            "zeEventHostSynchronize (row_by_row_4lists)");

    checkZe(zeCommandListAppendMemoryCopy(FinalList, ResultsHost.data(), Dst,
                                          Elems, nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
    checkZe(zeCommandListHostSynchronize(FinalList, UINT64_MAX),
            "zeCommandListHostSynchronize (readback)");

    zeEventDestroy(FinalEvent);
    for (ze_event_handle_t Event : RowEvents)
      zeEventDestroy(Event);
    zeEventDestroy(FillEvent);
    zeEventPoolDestroy(Pool);
    for (uint32_t L = 0; L < NumLists; ++L)
      zeCommandListDestroy(Lists[L]);
  } else if (Variant == "row_by_row_4lists_counter") {
    // Same 4-list topology as row_by_row_4lists, but using counter-based
    // events (zeEventCounterBasedCreate) instead of a classic event pool.
    // Confirmed in unified-runtime's v2/queue_create.cpp
    // (eventFlagsFromQueueFlags() always sets EVENT_FLAGS_COUNTER unless
    // the queue requests profiling) and v2/event_provider_counter.cpp
    // (createZeFlags(): ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE |
    // ZE_EVENT_COUNTER_BASED_FLAG_NON_IMMEDIATE, plus _IMMEDIATE for
    // QUEUE_IMMEDIATE) that this - not plain pool events - is what the real
    // adapter actually uses for every event in this path by default.
    // Counter-based events are a newer, different driver code path, so a
    // reproduction using classic events could miss a bug specific to
    // counter-based events synchronizing across multiple command lists.
    constexpr uint32_t NumLists = 4;
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t Lists[NumLists];
    for (uint32_t L = 0; L < NumLists; ++L)
      checkZe(
          zeCommandListCreateImmediate(Context, Device, &QueueDesc, &Lists[L]),
          "zeCommandListCreateImmediate (row_by_row_4lists_counter)");

    auto MakeCounterEvent = [&]() {
      ze_event_counter_based_desc_t EventDesc{
          ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC};
      EventDesc.flags = ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE |
                        ZE_EVENT_COUNTER_BASED_FLAG_NON_IMMEDIATE |
                        ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE;
      EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t Event;
      checkZe(zeEventCounterBasedCreate(Context, Device, &EventDesc, &Event),
              "zeEventCounterBasedCreate (row_by_row_4lists_counter)");
      return Event;
    };

    ze_event_handle_t FillEvent = MakeCounterEvent();
    checkZe(zeCommandListAppendMemoryFill(Lists[0], Dst, &ZeroPattern, 1, Elems,
                                          FillEvent, 0, nullptr),
            "zeCommandListAppendMemoryFill");

    std::vector<ze_event_handle_t> RowEvents(Height);
    for (size_t Row = 0; Row < Height; ++Row) {
      RowEvents[Row] = MakeCounterEvent();
      void *RowDst = static_cast<uint8_t *>(Dst) + Row * Width;
      const void *RowSrc = static_cast<const uint8_t *>(Src) + Row * Width;
      ze_command_list_handle_t RowList = Lists[Row % NumLists];
      checkZe(zeCommandListAppendMemoryCopy(RowList, RowDst, RowSrc, Width,
                                            RowEvents[Row], 1, &FillEvent),
              "zeCommandListAppendMemoryCopy (row)");
    }

    ze_event_handle_t FinalEvent = MakeCounterEvent();
    ze_command_list_handle_t FinalList = Lists[Height % NumLists];
    checkZe(zeCommandListAppendWaitOnEvents(
                FinalList, static_cast<uint32_t>(Height), RowEvents.data()),
            "zeCommandListAppendWaitOnEvents (row_by_row_4lists_counter)");
    checkZe(zeCommandListAppendSignalEvent(FinalList, FinalEvent),
            "zeCommandListAppendSignalEvent (row_by_row_4lists_counter)");
    checkZe(zeEventHostSynchronize(FinalEvent, UINT64_MAX),
            "zeEventHostSynchronize (row_by_row_4lists_counter)");

    checkZe(zeCommandListAppendMemoryCopy(FinalList, ResultsHost.data(), Dst,
                                          Elems, nullptr, 0, nullptr),
            "zeCommandListAppendMemoryCopy (readback)");
    checkZe(zeCommandListHostSynchronize(FinalList, UINT64_MAX),
            "zeCommandListHostSynchronize (readback)");

    zeEventDestroy(FinalEvent);
    for (ze_event_handle_t Event : RowEvents)
      zeEventDestroy(Event);
    zeEventDestroy(FillEvent);
    for (uint32_t L = 0; L < NumLists; ++L)
      zeCommandListDestroy(Lists[L]);
  } else if (Variant == "test7_chain" || Variant == "test7_chain_counter") {
    // Reproduces copy2d_common.hpp's "Test 7" FULL structure natively (no
    // SYCL/UR): 4 CHAINED 2D copies (each itself a row-by-row fallback of
    // 21 1D copies + 1 coalescing wait/signal) across 4 immediate command
    // lists sharing ONE continuously-advancing round-robin counter (never
    // reset between the 4 copy groups, matching
    // ur_queue_immediate_out_of_order_t's single per-queue
    // commandListIndex used for every enqueue in the whole test, not just
    // within one copy). Mirrors the Expanded OperationPath specifically
    // (the one the real corruption log showed: "no shortcut and no
    // depends_on"): each copy's row-copies carry NO wait-list of their
    // own, because doCopy2D<Expanded> does a host-side
    // diagnosticWaitAll() before submitting - so this native version does
    // a real zeEventHostSynchronize on every event a copy group would
    // have depended on, immediately before that group's rows are
    // appended, instead of threading them through as GPU wait-lists.
    // test7_chain uses classic zeEventPoolCreate/zeEventCreate events;
    // test7_chain_counter uses zeEventCounterBasedCreate (the adapter's
    // real default) throughout instead - exactly like
    // row_by_row_4lists/row_by_row_4lists_counter's relationship, just
    // scaled up to the full 4-copy chain. Counter-based events are
    // allocated from a REUSABLE FREELIST (matching
    // event_provider_counter.cpp's provider_counter::allocate(), which
    // only creates a new zeEventCounterBasedCreate event when its
    // freelist is empty, and pushes released events back onto it
    // instead of destroying them) - the first implementation created a
    // fresh event per enqueue (~92 total) and reliably hit
    // ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY before any copy even ran;
    // with reuse, at most ~26 counter-based events are ever created
    // (4 fills, kept alive for the whole test, + one group's worth of
    // 21 row events + 1 merge event, recycled across all 4 groups).
    bool UseCounterEvents = (Variant == "test7_chain_counter");

    constexpr size_t GridRectWidth = 30;  // Test 7's RECT_WIDTH
    constexpr size_t GridRectHeight = 21; // Test 7's RECT_HEIGHT
    constexpr size_t GridSrcElems = 4 * GridRectWidth * GridRectHeight;
    constexpr size_t GridDstElems = GridSrcElems / 4;
    constexpr uint8_t Val1 = 'f', Val2 = 'd';

    // Host-allocate and fill the source directly: matches
    // copy2d_common.hpp's fill_with() for a Host allocation, which does a
    // plain host loop with NO device enqueue (so, unlike the 4 dest
    // fills below, this consumes no round-robin slot in the real
    // adapter either).
    void *GridSrc = nullptr;
    checkZe(zeMemAllocHost(Context, &HostDesc, GridSrcElems, 1, &GridSrc),
            "zeMemAllocHost (test7_chain src)");
    for (size_t I = 0; I < GridSrcElems; ++I)
      static_cast<uint8_t *>(GridSrc)[I] =
          ((I / GridRectWidth) + (I / (2 * GridDstElems))) % 2 ? Val2 : Val1;

    void *GridDst[4];
    for (int D = 0; D < 4; ++D)
      checkZe(zeMemAllocDevice(Context, &DeviceDesc, GridDstElems, 1, Device,
                               &GridDst[D]),
              "zeMemAllocDevice (test7_chain dst)");

    constexpr uint32_t NumLists = 4;
    ze_command_queue_desc_t QueueDesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    QueueDesc.ordinal = Ordinal;
    QueueDesc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    ze_command_list_handle_t Lists[NumLists];
    for (uint32_t L = 0; L < NumLists; ++L)
      checkZe(
          zeCommandListCreateImmediate(Context, Device, &QueueDesc, &Lists[L]),
          "zeCommandListCreateImmediate (test7_chain/test7_chain_counter)");

    // Shared, continuously-advancing round-robin counter across the
    // WHOLE chain (4 fills + all 4 copy groups' rows + merges) - never
    // reset between groups.
    uint32_t NextList = 0;
    auto PickList = [&]() { return Lists[(NextList++) % NumLists]; };

    ze_event_pool_handle_t Pool = nullptr;
    uint32_t NextEventIndex = 0;
    if (!UseCounterEvents) {
      ze_event_pool_desc_t PoolDesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
      // 4 fills + 4 groups * (21 rows + 1 final merge) = 4 + 88 = 92.
      PoolDesc.count = static_cast<uint32_t>(4 + 4 * (GridRectHeight + 1));
      PoolDesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
      checkZe(zeEventPoolCreate(Context, &PoolDesc, 1, &Device, &Pool),
              "zeEventPoolCreate (test7_chain)");
    }
    // Reusable freelist for counter-based events only (classic events
    // keep their existing simple fixed-size-pool behavior, which never
    // hit resource exhaustion). AllCounterEvents tracks every handle
    // ever created so they can all be destroyed at the end, regardless
    // of which ones happen to be in the freelist vs. still checked out.
    std::vector<ze_event_handle_t> CounterFreelist;
    std::vector<ze_event_handle_t> AllCounterEvents;
    auto MakeEvent = [&]() {
      if (UseCounterEvents) {
        if (!CounterFreelist.empty()) {
          ze_event_handle_t Event = CounterFreelist.back();
          CounterFreelist.pop_back();
          return Event;
        }
        ze_event_counter_based_desc_t EventDesc{
            ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC};
        EventDesc.flags = ZE_EVENT_COUNTER_BASED_FLAG_IMMEDIATE |
                          ZE_EVENT_COUNTER_BASED_FLAG_NON_IMMEDIATE |
                          ZE_EVENT_COUNTER_BASED_FLAG_HOST_VISIBLE;
        EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ze_event_handle_t Event;
        checkZe(zeEventCounterBasedCreate(Context, Device, &EventDesc, &Event),
                "zeEventCounterBasedCreate (test7_chain_counter)");
        AllCounterEvents.push_back(Event);
        return Event;
      }
      ze_event_desc_t EventDesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
      EventDesc.index = NextEventIndex++;
      EventDesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      EventDesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t Event;
      checkZe(zeEventCreate(Pool, &EventDesc, &Event),
              "zeEventCreate (test7_chain)");
      return Event;
    };
    // Releases an event: classic events are destroyed immediately (as
    // before); counter-based events go back onto the freelist for reuse
    // instead, matching the real adapter.
    auto ReleaseEvent = [&](ze_event_handle_t Event) {
      if (UseCounterEvents)
        CounterFreelist.push_back(Event);
      else
        zeEventDestroy(Event);
    };

    // 4 destination zero-fills - each a real device enqueue, consuming a
    // round-robin slot (unlike the host-side source fill above). Kept
    // alive (never released) for the whole test, like the real adapter's
    // DstNMemsetEvent objects.
    ze_event_handle_t FillEvents[4];
    for (int D = 0; D < 4; ++D) {
      FillEvents[D] = MakeEvent();
      checkZe(
          zeCommandListAppendMemoryFill(PickList(), GridDst[D], &ZeroPattern, 1,
                                        GridDstElems, FillEvents[D], 0,
                                        nullptr),
          "zeCommandListAppendMemoryFill (test7_chain/test7_chain_counter)");
    }
    for (int D = 0; D < 4; ++D)
      checkZe(zeEventHostSynchronize(FillEvents[D], UINT64_MAX),
              "zeEventHostSynchronize (test7_chain/test7_chain_counter fill)");

    // Geometry for the 4 chained copies, read directly from
    // copy2d_common.hpp's Test 7 (not guessed): shared SrcPitch =
    // 2*GridRectWidth; SrcOffset 0 (top-left) / 2*GridDstElems+
    // GridRectWidth (bottom-right) / 2*GridDstElems (bottom-left) /
    // GridRectWidth (top-right).
    struct CopyGroup {
      void *Dst;
      size_t SrcOffset;
    };
    CopyGroup Groups[4] = {
        {GridDst[0], 0},
        {GridDst[1], 2 * GridDstElems + GridRectWidth},
        {GridDst[2], 2 * GridDstElems},
        {GridDst[3], GridRectWidth},
    };

    for (auto &Group : Groups) {
      std::vector<ze_event_handle_t> RowEvents(GridRectHeight);
      for (size_t Row = 0; Row < GridRectHeight; ++Row) {
        RowEvents[Row] = MakeEvent();
        void *RowDst = static_cast<uint8_t *>(Group.Dst) + Row * GridRectWidth;
        const void *RowSrc = static_cast<const uint8_t *>(GridSrc) +
                             Group.SrcOffset + Row * (2 * GridRectWidth);
        // No wait-list: matches the Expanded path, where the host
        // already blocked on all dependencies before submission (so the
        // real urEnqueueUSMMemcpy call gets an empty wait-list) - but
        // the round-robin counter still advances via PickList().
        checkZe(zeCommandListAppendMemoryCopy(PickList(), RowDst, RowSrc,
                                              GridRectWidth, RowEvents[Row], 0,
                                              nullptr),
                "zeCommandListAppendMemoryCopy (test7_chain row)");
      }
      ze_event_handle_t GroupFinalEvent = MakeEvent();
      ze_command_list_handle_t FinalList = PickList();
      checkZe(zeCommandListAppendWaitOnEvents(
                  FinalList, static_cast<uint32_t>(GridRectHeight),
                  RowEvents.data()),
              "zeCommandListAppendWaitOnEvents (test7_chain)");
      checkZe(zeCommandListAppendSignalEvent(FinalList, GroupFinalEvent),
              "zeCommandListAppendSignalEvent (test7_chain)");
      // Host-blocks on this group's completion before the next group is
      // appended, mirroring Expanded's diagnosticWaitAll() between
      // chained copies.
      checkZe(zeEventHostSynchronize(GroupFinalEvent, UINT64_MAX),
              "zeEventHostSynchronize (test7_chain group)");
      for (ze_event_handle_t Event : RowEvents)
        ReleaseEvent(Event);
      ReleaseEvent(GroupFinalEvent);
    }

    std::vector<uint8_t> GridResults(GridSrcElems);
    for (int D = 0; D < 4; ++D) {
      ze_command_list_handle_t ReadList = PickList();
      checkZe(zeCommandListAppendMemoryCopy(
                  ReadList, GridResults.data() + D * GridDstElems, GridDst[D],
                  GridDstElems, nullptr, 0, nullptr),
              "zeCommandListAppendMemoryCopy (test7_chain readback)");
      checkZe(zeCommandListHostSynchronize(ReadList, UINT64_MAX),
              "zeCommandListHostSynchronize (test7_chain readback)");
    }

    // Per-buffer-aware verification, same format as
    // copy2d_variable_size.hpp's testChainedGridCopy on the SYCL side, so
    // CI logs from both can be compared directly.
    size_t Mismatches = 0;
    for (size_t I = 0; I < GridSrcElems; ++I) {
      uint8_t Expected = I >= 2 * GridDstElems ? Val2 : Val1;
      if (GridResults[I] == Expected)
        continue;
      size_t BufferIdx = I / GridDstElems + 1;
      size_t LocalIdx = I % GridDstElems;
      if (Mismatches < 30)
        std::printf("[MEMOPS2D] l0native value at %zu (GridDst%zu[%zu]) did "
                    "not match the expected value; 0x%02x != 0x%02x\n",
                    I, BufferIdx, LocalIdx, GridResults[I], Expected);
      ++Mismatches;
    }
    if (Mismatches)
      std::printf("[MEMOPS2D] l0native total mismatches: %zu / %zu\n",
                  Mismatches, GridSrcElems);

    for (int D = 0; D < 4; ++D) {
      if (UseCounterEvents)
        AllCounterEvents.push_back(FillEvents[D]);
      else
        zeEventDestroy(FillEvents[D]);
    }
    for (ze_event_handle_t Event : AllCounterEvents)
      zeEventDestroy(Event);
    if (Pool)
      zeEventPoolDestroy(Pool);
    for (uint32_t L = 0; L < NumLists; ++L)
      zeCommandListDestroy(Lists[L]);
    zeMemFree(Context, GridSrc);
    for (int D = 0; D < 4; ++D)
      zeMemFree(Context, GridDst[D]);

    // Bypasses the shared epilogue below (which verifies the simple
    // single-buffer ResultsHost/Elems case this variant doesn't use).
    zeMemFree(Context, Src);
    zeMemFree(Context, Dst);
    zeContextDestroy(Context);
    return Mismatches ? 1 : 0;
  } else {
    std::fprintf(stderr, "[MEMOPS2D] l0native error: unknown variant %s\n",
                 Variant.c_str());
    return 2;
  }

  int Result = verify(ResultsHost);

  zeMemFree(Context, Src);
  zeMemFree(Context, Dst);
  zeContextDestroy(Context);

  return Result;
}
