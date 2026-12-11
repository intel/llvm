/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions. See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file symbolizer.cpp
 *
 */
#include "llvm/DebugInfo/Symbolize/DIPrinter.h"
#include "llvm/DebugInfo/Symbolize/Symbolize.h"

static llvm::symbolize::PrinterConfig GetPrinterConfig() {
  llvm::symbolize::PrinterConfig Config;
  Config.Pretty = false;
  Config.PrintAddress = false;
  Config.PrintFunctions = true;
  Config.SourceContextLines = 0;
  Config.Verbose = false;
  return Config;
}

extern "C" {

// Symbolizes the code at ModuleOffset in the module at path ModuleName. Sets
// nothing if the module can't be symbolized, e.g. it can't be opened.
void SymbolizeCode(const char *ModuleName, uint64_t ModuleOffset,
                   char *ResultString, size_t ResultSize, size_t *RetSize) {
  std::string Result;
  llvm::raw_string_ostream OS(Result);
  llvm::symbolize::Request Request{ModuleName, ModuleOffset};
  llvm::symbolize::PrinterConfig Config = GetPrinterConfig();
  llvm::symbolize::ErrorHandler EH = [&](const llvm::ErrorInfoBase &ErrorInfo,
                                         llvm::StringRef ErrorBanner) {
    OS << ErrorBanner;
    ErrorInfo.log(OS);
    OS << '\n';
  };
  llvm::symbolize::LLVMSymbolizer Symbolizer;
  llvm::symbolize::LLVMPrinter Printer(OS, EH, Config);

  auto ResOrErr = Symbolizer.symbolizeInlinedCode(
      ModuleName, {ModuleOffset, llvm::object::SectionedAddress::UndefSection});

  if (!ResOrErr) {
    llvm::consumeError(ResOrErr.takeError());
    return;
  }
  Printer.print(Request, *ResOrErr);
  Symbolizer.pruneCache();
  if (RetSize) {
    *RetSize = Result.size() + 1;
  }
  if (ResultString) {
    std::strncpy(ResultString, Result.c_str(), ResultSize);
    ResultString[ResultSize - 1] = '\0';
  }
}
}
