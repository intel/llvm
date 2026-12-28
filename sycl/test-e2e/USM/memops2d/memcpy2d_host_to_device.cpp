//==-- memcpy2d_host_to_device.cpp - 2D memcpy from host USM to device USM -==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// REQUIRES: aspect-usm_host_allocations, aspect-usm_device_allocations, level_zero_dev_kit
// TODO: level_zero_dev_kit is only needed for Experiment C's native L0
// interop; drop it (narrows coverage vs. the original test) once that
// diagnostic is retired.
// RUN: %{build} %level_zero_options -DMEMOPS2D_NATIVE_WAIT_LINKED -o %t.out
// TODO: revert this once #23392 is root-caused and fixed.
// Diagnostic variants below use %{run-unfiltered-devices} with an
// explicit device selector instead of %{run}, which otherwise re-runs
// (and overwrites the same log files) once per backend configured for
// this job, e.g. L0v1 and OpenCL. They can't be gated with
// "%if level_zero_v2_adapter %{ ... %}": that feature is only injected
// into the %if conditions for %{run} lines (per-device fanout), not for
// plain commands like these, so the condition is always false here and
// silently drops the whole line ("RUN: ... has no command after
// substitutions"). Each block instead prints a diagnostics-start marker
// unconditionally, probes the actual adapter via sycl-ls --verbose (the
// same "Level-Zero V2" string lit.cfg.py itself checks for), and skips
// cleanly if no L0v2 device is present instead of guessing from static
// features. Every iteration's log is kept for inspection (CI deletes the
// empty, all-passed ones before upload), and each run is classified and
// immediately reported as mismatch (even on a surprising exit 0, tagged
// mismatch_exit0) or other_failure (crash, etc. with no mismatch
// report), instead of masking a nonzero exit code with "|| true" or
// requiring a search through every log file. Each block always exits 0
// (recording any corruption found into %t.diag_failures instead), so
// one variant's findings can't abort lit before the other variants, or
// the unmodified default control path below, get a chance to run; the
// accumulated failures are surfaced by a single RUN line at the very end
// of this file instead.
// Run the batched (non-immediate command list) experiment first and
// before the default path below (which can abort the script on a real
// failure), so a real failure there can't prevent us from seeing whether
// batched mode avoids it.
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=batched"; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.batched_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.batched_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=batched skipped=no_level_zero_v2_device"; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 UR_L0_V2_FORCE_BATCHED=1 %{run-unfiltered-devices} %t.out > %t.batched$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.batched$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=batched iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=batched iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=batched iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=batched iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=batched mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0' %}
// Isolate the copy-offload-hint variable from the submission-mode
// variable: keep immediate command lists (the default), but force the
// driver to disable copy engine offload globally, independent of any
// DG2-specific gating in this adapter's own code.
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=offload_disabled"; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.offload_disabled_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.offload_disabled_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=offload_disabled skipped=no_level_zero_v2_device"; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 %{run-unfiltered-devices} %t.out > %t.offload_disabled$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.offload_disabled$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=offload_disabled iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=offload_disabled iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=offload_disabled iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=offload_disabled iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=offload_disabled mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0' %}
// Experiment C (#23392): diagnostic native Level Zero host-synchronize
// instead of SYCL event::wait(), to check whether the bug is in the actual
// data transfer or in how UR/SYCL report its completion.
// RUN: bash -c ' \
// RUN:   echo "[MEMOPS2D] diagnostics-start variant=native_wait"; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.native_wait_adapter_info.log 2>&1 || true; \
// RUN:   if ! grep -q "Level-Zero V2" %t.native_wait_adapter_info.log; then \
// RUN:     echo "[MEMOPS2D] backend=level_zero_v2 variant=native_wait skipped=no_level_zero_v2_device"; \
// RUN:     exit 0; \
// RUN:   fi; \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   for i in $(seq 1 30); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 MEMOPS2D_NATIVE_WAIT=1 %{run-unfiltered-devices} %t.out > %t.native_wait$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.native_wait$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then \
// RUN:         exit0_mismatches=$((exit0_mismatches + 1)); \
// RUN:         echo "[MEMOPS2D] variant=native_wait iteration=$i result=mismatch_exit0"; \
// RUN:       else echo "[MEMOPS2D] variant=native_wait iteration=$i result=mismatch"; fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else \
// RUN:       other_failures=$((other_failures + 1)); \
// RUN:       echo "[MEMOPS2D] variant=native_wait iteration=$i result=other_failure"; \
// RUN:     fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=native_wait iterations=30 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   if [ "$mismatches" -ne 0 ] || [ "$other_failures" -ne 0 ]; then \
// RUN:     echo "variant=native_wait mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures" >> %t.diag_failures; \
// RUN:   fi; \
// RUN:   exit 0' %}
// Default (immediate command list) path; repeated for intermittent
// failures. A real failure here aborts the test, as before.
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out
// RUN: %{run} %t.out

// Surface any corruption the diagnostic variants above recorded, now that
// they (and the unmodified default control path above) have all had a
// chance to run regardless of each other's outcome.
// RUN: bash -c '[ ! -s %t.diag_failures ] && exit 0; echo "[MEMOPS2D] diagnostic variant(s) detected corruption:"; cat %t.diag_failures; exit 1'

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "memcpy2d_common.hpp"

int main() { return test<Alloc::Host, Alloc::Device>(); }
