//==---- copy2d_char_chained_grid_host_to_device.cpp - Test 7 chain ---==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// #23392 diagnostic (char_chained_grid): `char` copy2d (host -> device),
// Expanded path only, reproducing copy2d_common.hpp's "Test 7" EXACTLY,
// including its 4 CHAINED, cross-dependent doCopy2D calls (copy N's
// DepEvents include copy N-1's OutEvent, not just its own fill/memset
// events) - unlike copy2d_char_pitched_host_to_device.cpp, which only
// reproduced the FIRST of these 4 copies in isolation. Run as the ONLY
// operation on a fresh queue (no Tests 1-6 preceding it, unlike the real
// test file), to isolate whether Test 7's own internal complexity (4
// chained 2D copies, each itself a row-by-row fallback on L0v2) is
// sufficient to reproduce the corruption, separately from whether queue
// history from Tests 1-6 is also/instead needed. Via testChainedGridCopy
// so the comparison isn't confounded by looping over other
// OperationPath variants. Does not modify copy2d_common.hpp,
// copy2d_variable_size.hpp, or any existing scenario.
//
// REQUIRES: aspect-usm_host_allocations, aspect-usm_device_allocations
// RUN: %{build} -o %t.out
// Pinned to L0v2 (see the sibling copy2d_common.hpp-based tests for why
// %{run} itself can't be used here: it re-runs once per backend
// configured for this job and would overwrite the same log files). Skips
// cleanly if no L0v2 device is present instead of guessing from static
// lit features. Runs 500 (not the usual 100) iterations, since the
// original Test 7 failure in the full file reproduced at roughly a 1%
// rate - 100 iterations alone has a ~37% chance of seeing zero failures
// even if the true rate is 1%. Every iteration's log is kept for
// inspection (CI deletes the empty, all-passed ones before upload); a
// mismatch or other_failure is reported immediately per iteration, not
// just in the final summary.
// The final summary is also persisted via `tee -a` to
// %t.char_chained_grid_summary.log (unlike some earlier diagnostics
// whose summary line only went to lit's captured stdout and so wasn't
// visible as a separate downloadable artifact) since an all-passed run
// would otherwise leave no non-empty log to inspect at all.
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_chained_grid" | tee -a %t.char_chained_grid_summary.log; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.char_chained_grid_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_chained_grid_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid skipped=no_level_zero_v2_device" | tee -a %t.char_chained_grid_summary.log; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 500); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out > %t.char_chained_grid$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_chained_grid$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_chained_grid iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_chained_grid iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_chained_grid iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_chained_grid iterations=500 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" | tee -a %t.char_chained_grid_summary.log; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "copy2d_variable_size.hpp"

int main() {
  queue Q;
  return testChainedGridCopy<char, Alloc::Host, Alloc::Device,
                             OperationPath::Expanded>(Q, 'f', 'd');
}
