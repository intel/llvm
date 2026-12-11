/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file sanitizer_stacktrace.hpp
 *
 */

#pragma once

#include "sanitizer_common.hpp"

#include <vector>

namespace ur_sanitizer_layer {

constexpr size_t MAX_BACKTRACE_FRAMES = 64;

struct StackTrace {
  std::vector<BacktraceFrame> stack;

  void print() const;
};

StackTrace GetCurrentBacktrace();

char **GetBacktraceSymbols(const std::vector<BacktraceFrame> &BacktraceFrames);

// Finds the module that contains Addr, the path to it and the offset of Addr in
// it, like Symbolizer::FindModuleNameAndOffsetForAddress() of compiler-rt.
// Returns false if the module can't be found.
bool GetModuleNameAndOffset(uptr Addr, std::string &ModuleName,
                            uptr &ModuleOffset);

} // namespace ur_sanitizer_layer
