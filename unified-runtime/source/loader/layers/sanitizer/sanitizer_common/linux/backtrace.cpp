/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file backtrace.cpp
 *
 */
#include "sanitizer_common/sanitizer_stacktrace.hpp"

#include <cinttypes>
#include <cstdio>
#include <execinfo.h>
#include <fstream>
#include <link.h>
#include <stdint.h>
#include <string>

namespace ur_sanitizer_layer {

StackTrace GetCurrentBacktrace() {
  BacktraceFrame Frames[MAX_BACKTRACE_FRAMES];
  int FrameCount = backtrace(Frames, MAX_BACKTRACE_FRAMES);

  // The Frames contain the return addresses, which is one instruction after the
  // call instruction. Adjust the addresses so that symbolizer would give more
  // precise result.
  for (int I = 0; I < FrameCount; I++) {
    Frames[I] = (void *)((uintptr_t)Frames[I] - 1);
  }

  StackTrace Stack;
  Stack.stack = std::vector<BacktraceFrame>(&Frames[0], &Frames[FrameCount]);

  return Stack;
}

char **GetBacktraceSymbols(const std::vector<BacktraceFrame> &BacktraceFrames) {
  assert(!BacktraceFrames.empty());

  char **BacktraceSymbols =
      backtrace_symbols(&BacktraceFrames[0], BacktraceFrames.size());
  return BacktraceSymbols;
}

// Returns the path to the file mapped at Addr. It is used for the main
// executable, whose dlpi_name is empty, as argv[0], which backtrace_symbols()
// reports instead, may not be a path to it, and /proc/self/exe is the dynamic
// loader if the dynamic loader is run as a command, i.e. "ld.so <program>".
static bool GetMappedFilePath(uptr Addr, std::string &Path) {
  std::ifstream Maps("/proc/self/maps");
  std::string Line;
  while (std::getline(Maps, Line)) {
    // <begin>-<end> <perms> <offset> <dev> <inode> [<path>]
    uptr Begin = 0, End = 0;
    int PathPos = 0;
    if (std::sscanf(Line.c_str(),
                    "%" SCNxPTR "-%" SCNxPTR " %*s %*s %*s %*s %n", &Begin,
                    &End, &PathPos) < 2 ||
        Addr < Begin || Addr >= End) {
      continue;
    }
    if (PathPos <= 0 || (size_t)PathPos >= Line.size() ||
        Line[PathPos] != '/') {
      return false;
    }
    Path = Line.substr(PathPos);
    return true;
  }
  return false;
}

bool GetModuleNameAndOffset(uptr Addr, std::string &ModuleName,
                            uptr &ModuleOffset) {
  struct ModuleQuery {
    uptr Addr;
    bool Found;
    bool IsMain;
    std::string Name;
    uptr Base;
  } Query{Addr, false, true, {}, 0};
  dl_iterate_phdr(
      [](struct dl_phdr_info *Info, size_t, void *Arg) {
        auto *Query = (ModuleQuery *)Arg;
        for (ElfW(Half) I = 0; I < Info->dlpi_phnum; ++I) {
          const auto &Phdr = Info->dlpi_phdr[I];
          const uptr Begin = Info->dlpi_addr + Phdr.p_vaddr;
          if (Phdr.p_type == PT_LOAD && Query->Addr >= Begin &&
              Query->Addr - Begin < Phdr.p_memsz) {
            Query->Found = true;
            Query->Name = Info->dlpi_name;
            Query->Base = Info->dlpi_addr;
            return 1;
          }
        }
        // The main executable is visited first
        Query->IsMain = false;
        return 0;
      },
      (void *)&Query);
  if (!Query.Found) {
    return false;
  }

  if (Query.IsMain && !GetMappedFilePath(Addr, Query.Name)) {
    return false;
  }

  ModuleName = std::move(Query.Name);
  ModuleOffset = Addr - Query.Base;
  return true;
}

} // namespace ur_sanitizer_layer
