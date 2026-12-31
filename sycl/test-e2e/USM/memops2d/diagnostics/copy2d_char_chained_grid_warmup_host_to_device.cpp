//==---- copy2d_char_chained_grid_warmup_host_to_device.cpp - warmup ---==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// #23392 diagnostic (char_chained_grid_warmup): like
// copy2d_char_chained_grid_host_to_device.cpp (the full 4-copy Test 7
// chain, isolated, char, host->device, Expanded path), but preceded by a
// controlled number of simple whole-buffer 2D copies (Test 1's shape) on
// the SAME queue first. char_chained_grid (0 warm-up ops) passed cleanly
// at 500 iterations even though it faithfully reproduces Test 7's full
// internal complexity (4 chained copies, real counter-based events) -
// yet the ORIGINAL file's Test 7 only reproduced the corruption as the
// 7th of 7 subtests, preceded by 6 other allocate/copy/free cycles on
// that queue. This isolates whether SOME prior queue/allocator history
// (not Tests 1-6's exact shapes, just repeated use of the same queue) is
// what's actually needed, by varying the warm-up count via argv[1].
// Via testChainedGridCopyWithWarmup so the comparison isn't confounded
// by looping over other OperationPath variants. Does not modify
// copy2d_common.hpp, copy2d_variable_size.hpp, or any existing scenario.
//
// REQUIRES: aspect-usm_host_allocations, aspect-usm_device_allocations
// RUN: %{build} -o %t.out
// Pinned to L0v2 (see the sibling copy2d_common.hpp-based tests for why
// %{run} itself can't be used here: it re-runs once per backend
// configured for this job and would overwrite the same log files). Skips
// cleanly if no L0v2 device is present instead of guessing from static
// lit features. Every iteration's log is kept for inspection (CI deletes
// the empty, all-passed ones before upload); a mismatch or other_failure
// is reported immediately per iteration, not just in the final summary.
// The final summary is also persisted via `tee -a` to
// %t.char_chained_grid_warmup_summary.log. 500 iterations per warm-up
// count (not the usual 100): the original Test 7 failure reproduced at
// roughly a 1% rate. warmup=0 itself is already covered by
// copy2d_char_chained_grid_host_to_device.cpp (500/500 clean), so only
// warmup=1/3/6 are run here to keep CI cost down.
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_chained_grid_warmup1" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.char_chained_grid_warmup_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_chained_grid_warmup_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup1 skipped=no_level_zero_v2_device" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out 1 > %t.char_chained_grid_warmup1_$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_chained_grid_warmup1_$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_chained_grid_warmup1 iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_chained_grid_warmup1 iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_chained_grid_warmup1 iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup1 iterations=500 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=char_chained_grid_warmup1 mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_chained_grid_warmup3" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_chained_grid_warmup_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup3 skipped=no_level_zero_v2_device" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out 3 > %t.char_chained_grid_warmup3_$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_chained_grid_warmup3_$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_chained_grid_warmup3 iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_chained_grid_warmup3 iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_chained_grid_warmup3 iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup3 iterations=500 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=char_chained_grid_warmup3 mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_chained_grid_warmup6" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_chained_grid_warmup_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup6 skipped=no_level_zero_v2_device" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out 6 > %t.char_chained_grid_warmup6_$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_chained_grid_warmup6_$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_chained_grid_warmup6 iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_chained_grid_warmup6 iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_chained_grid_warmup6 iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid_warmup6 iterations=500 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" | tee -a %t.char_chained_grid_warmup_summary.log; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=char_chained_grid_warmup6 mismatches=$mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0'
// Surface any corruption the 3 variants above recorded, now that they've
// all had a chance to run regardless of each other's outcome.
// RUN: bash -c '[ ! -s %t.diag_failures ] && exit 0; echo "[MEMOPS2D] diagnostic variant(s) detected corruption:"; cat %t.diag_failures; exit 1'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "copy2d_variable_size.hpp"

#include <cstdlib>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <warmup_count>" << std::endl;
    return 2;
  }
  size_t WarmupCount = static_cast<size_t>(std::atoi(argv[1]));
  queue Q;
  return testChainedGridCopyWithWarmup<char, Alloc::Host, Alloc::Device,
                                       OperationPath::Expanded>(Q, WarmupCount,
                                                                'f', 'd');
}
