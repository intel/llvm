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
// Diagnostic variants below only run under %if level_zero_v2_adapter and
// use %{run-unfiltered-devices} with an explicit device selector instead
// of %{run}, which otherwise re-runs (and overwrites the same log files)
// once per backend configured for this job, e.g. L0v1 and OpenCL. Every
// iteration's log is kept for inspection; a one-off sycl-ls trace logs
// the actual adapter/device selected, since matching ONEAPI_DEVICE_SELECTOR
// + UR_LOADER_USE_LEVEL_ZERO_V2 is what the rest of the lit config uses,
// but isn't verified at runtime otherwise. Each run is classified as
// mismatch (a "did not match" report, even on a surprising exit 0),
// passed, or other_failure (crash, missing device, etc. with no
// mismatch report) instead of masking a nonzero exit code with
// "|| true", and the loop ends with one [MEMOPS2D] summary line per
// variant and fails if any run didn't cleanly pass.
// Run the batched (non-immediate command list) experiment first and
// before the default path below (which can abort the script on a real
// failure), so a real failure there can't prevent us from seeing whether
// batched mode avoids it.
// RUN: %if level_zero_v2_adapter %{ bash -c ' \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.batched_adapter_info.log 2>&1 || true; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 UR_L0_V2_FORCE_BATCHED=1 %{run-unfiltered-devices} %t.out > %t.batched$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.batched$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then exit0_mismatches=$((exit0_mismatches + 1)); fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else other_failures=$((other_failures + 1)); fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=batched iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]' %}
// Isolate the copy-offload-hint variable from the submission-mode
// variable: keep immediate command lists (the default), but force the
// driver to disable copy engine offload globally, independent of any
// DG2-specific gating in this adapter's own code.
// RUN: %if level_zero_v2_adapter %{ bash -c ' \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.offload_disabled_adapter_info.log 2>&1 || true; \
// RUN:   for i in $(seq 1 100); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 %{run-unfiltered-devices} %t.out > %t.offload_disabled$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.offload_disabled$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then exit0_mismatches=$((exit0_mismatches + 1)); fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else other_failures=$((other_failures + 1)); fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=offload_disabled iterations=100 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]' %}
// Experiment C (#23392): diagnostic native Level Zero host-synchronize
// instead of SYCL event::wait(), to check whether the bug is in the actual
// data transfer or in how UR/SYCL report its completion.
// RUN: %if level_zero_v2_adapter %{ bash -c ' \
// RUN:   passed=0; mismatches=0; exit0_mismatches=0; other_failures=0; \
// RUN:   env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 SYCL_UR_TRACE=2 %{run-unfiltered-devices} sycl-ls --verbose > %t.native_wait_adapter_info.log 2>&1 || true; \
// RUN:   for i in $(seq 1 30); do \
// RUN:     env ONEAPI_DEVICE_SELECTOR=level_zero:gpu UR_LOADER_USE_LEVEL_ZERO_V2=1 MEMOPS2D_NATIVE_WAIT=1 %{run-unfiltered-devices} %t.out > %t.native_wait$i.log 2>&1; \
// RUN:     rc=$?; \
// RUN:     if grep -q "did not match" %t.native_wait$i.log; then \
// RUN:       mismatches=$((mismatches + 1)); \
// RUN:       if [ $rc -eq 0 ]; then exit0_mismatches=$((exit0_mismatches + 1)); fi; \
// RUN:     elif [ $rc -eq 0 ]; then passed=$((passed + 1)); \
// RUN:     else other_failures=$((other_failures + 1)); fi; \
// RUN:   done; \
// RUN:   echo "[MEMOPS2D] backend=level_zero_v2 variant=native_wait iterations=30 passed=$passed mismatches=$mismatches exit0_mismatches=$exit0_mismatches other_failures=$other_failures"; \
// RUN:   [ "$mismatches" -eq 0 ] && [ "$other_failures" -eq 0 ]' %}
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

// UNSUPPORTED: hip
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/10157

#include "memcpy2d_common.hpp"

int main() { return test<Alloc::Host, Alloc::Device>(); }
