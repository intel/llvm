//==---- copy2d_char_pitched_host_to_device.cpp - char size diag ---==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// #23392 diagnostic (char_pitched): `char` copy2d (host -> device),
// Expanded path only, reproducing the exact source memory layout of
// copy2d_common.hpp's "Test 7" top-left-rectangle copy (values read from
// that implementation, not guessed): a 4 * RECT_WIDTH * RECT_HEIGHT
// (= 2520-element) source allocation laid out as a 2x2 grid with
// SrcPitch = 2 * RECT_WIDTH (= 60), reading the top-left RECT_WIDTH x
// RECT_HEIGHT (30 x 21) quadrant at offset 0 into a tightly-packed
// (DestPitch == Width == 30) destination allocation of exactly
// RECT_WIDTH * RECT_HEIGHT (= 630) elements - same Width/Height/
// DestPitch as char_baseline, but with a padded/strided source instead
// of char_baseline's tightly-packed one. Isolates whether a padded
// source pitch (as opposed to transfer size alone) is needed to
// reproduce the corruption. Via testPitchedCopy so the comparison isn't
// confounded by also looping over other OperationPath variants or
// subtests. Does not modify copy2d_common.hpp, copy2d_variable_size.hpp,
// or any existing scenario.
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
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=char_pitched"; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.char_pitched_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.char_pitched_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=char_pitched skipped=no_level_zero_v2_device"; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 %{run-unfiltered-devices} %t.out > %t.char_pitched$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.char_pitched$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=char_pitched iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=char_pitched iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=char_pitched iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=char_pitched iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "copy2d_variable_size.hpp"

int main() {
  queue Q;
  // Test 7's constants: RECT_WIDTH=30, RECT_HEIGHT=21,
  // SRC_ELEMS = 4 * RECT_WIDTH * RECT_HEIGHT, DST_ELEMS = SRC_ELEMS / 4,
  // top-left copy: doCopy2D(Q, USMMemSrc, 2 * RECT_WIDTH, USMMemDst1,
  // RECT_WIDTH, RECT_WIDTH, RECT_HEIGHT, ...), i.e. SrcOffset 0.
  constexpr size_t RectWidth = 30;
  constexpr size_t RectHeight = 21;
  constexpr size_t SrcAllocElems = 4 * RectWidth * RectHeight;
  constexpr size_t DstAllocElems = SrcAllocElems / 4;
  return testPitchedCopy<char, Alloc::Host, Alloc::Device,
                         OperationPath::Expanded>(
      Q, SrcAllocElems, /*SrcOffset=*/0, /*SrcPitch=*/2 * RectWidth,
      DstAllocElems, /*DstPitch=*/RectWidth, RectWidth, RectHeight, 'f');
}
