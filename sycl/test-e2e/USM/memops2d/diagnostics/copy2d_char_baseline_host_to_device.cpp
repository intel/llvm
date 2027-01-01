//==---- copy2d_char_baseline_host_to_device.cpp - char size diag ---==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// #23392 diagnostic (char_baseline): 30 x 21 `char` copy2d
// (host -> device), Expanded path only, via testVariableSize so the
// transfer-size comparison isn't confounded by also looping over other
// OperationPath variants. Does not modify copy2d_common.hpp,
// copy2d_variable_size.hpp, or any existing scenario.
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
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_baseline"; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.char_baseline_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_baseline_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_baseline skipped=no_level_zero_v2_device"; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out > %t.char_baseline$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_baseline$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_baseline iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_baseline iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_baseline iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_baseline iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "copy2d_variable_size.hpp"

int main() {
  queue Q;
  return testVariableSize<char, Alloc::Host, Alloc::Device,
                          OperationPath::Expanded>(Q, 30, 21, 'f');
}
