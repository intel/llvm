/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file sanitizer_stacktrace.cpp
 *
 */

#include "sanitizer_stacktrace.hpp"
#include "ur_sanitizer_layer.hpp"

#ifdef UR_HAVE_SYMBOLIZER
extern "C" void SymbolizeCode(const char *ModuleName, uint64_t ModuleOffset,
                              char *ResultString, size_t ResultSize,
                              size_t *RetSize);
#endif

namespace ur_sanitizer_layer {

namespace {

bool Contains(const std::string &s, const char *p) {
  return s.find(p) != std::string::npos;
}

#ifdef UR_HAVE_SYMBOLIZER
// Parse symbolizer output in the following formats:
//   <function_name>
//   <file_name>:<line_number>[:<column_number>]
SourceInfo ParseSymbolizerOutput(const std::string &Output) {
  SourceInfo Info;
  // Parse function name
  size_t End = Output.find_first_of('\n');
  assert(End != std::string::npos);
  Info.function = Output.substr(0, End);
  // Parse file name
  size_t Start = End + 1;
  End = Output.find_first_of(':', Start);
  assert(End != std::string::npos);
  Info.file = Output.substr(Start, End - Start);
  // Parse line number
  Start = End + 1;
  End = Output.find_first_of(":\n", Start);
  assert(End != std::string::npos);
  Info.line = std::stoi(Output.substr(Start, End - Start));
  // Parse column number if exists
  if (Output[End] == ':') {
    Start = End + 1;
    End = Output.find_first_of("\n", Start);
    assert(End != std::string::npos);
    Info.column = std::stoi(Output.substr(Start, End - Start));
  }

  return Info;
}
#endif

} // namespace

void StackTrace::print() const {
  if (!stack.size()) {
    UR_LOG_L(getContext()->logger, QUIET, "  failed to acquire backtrace");
    return;
  }

  unsigned index = 0;

  char **BacktraceSymbols = GetBacktraceSymbols(stack);

  for (size_t i = 0; i < stack.size(); i++) {
    BacktraceInfo BI = BacktraceSymbols[i];

    // Skip runtime modules
    if (Contains(BI, "libsycl.so") || Contains(BI, "libur_loader.so") ||
        Contains(BI, "libomptarget.rtl.unified_runtime.so") ||
        Contains(BI, "libomptarget.so")) {
      continue;
    }

#ifdef UR_HAVE_SYMBOLIZER
    std::string ModuleName;
    uptr ModuleOffset = 0;
    if (GetModuleNameAndOffset((uptr)stack[i], ModuleName, ModuleOffset)) {
      SourceInfo SrcInfo;
      size_t ResultSize = 0;
      SymbolizeCode(ModuleName.c_str(), ModuleOffset, nullptr, 0, &ResultSize);
      if (ResultSize) {
        std::vector<char> ResultVector(ResultSize);
        SymbolizeCode(ModuleName.c_str(), ModuleOffset, ResultVector.data(),
                      ResultSize, nullptr);
        SrcInfo = ParseSymbolizerOutput(ResultVector.data());
      }
      if (!SrcInfo.file.empty() && SrcInfo.file != "??") {
        UR_LOG_L(getContext()->logger, QUIET, " #{} in {} {}:{}:{}", index,
                 SrcInfo.function, SrcInfo.file, SrcInfo.line, SrcInfo.column);
      } else {
        UR_LOG_L(getContext()->logger, QUIET, " #{} in {} ({}+{})", index,
                 SrcInfo.function.empty() ? "??" : SrcInfo.function, ModuleName,
                 (void *)ModuleOffset);
      }
    } else {
      UR_LOG_L(getContext()->logger, QUIET, " #{} {}", index, BI);
    }
#else
    UR_LOG_L(getContext()->logger, QUIET, "  #{} {}", index, BI);
#endif
    ++index;
  }
  UR_LOG_L(getContext()->logger, QUIET, "");

  free(BacktraceSymbols);
}

} // namespace ur_sanitizer_layer
