//=-------- SYCLPostLink.cpp - post-link processing for SYCL offloading -----=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------------===//

#include "llvm/SYCLPostLink/SYCLPostLink.h"
#include "llvm/SYCLPostLink/ModuleSplitter.h"
#include "llvm/SYCLPostLink/SpecializationConstants.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Bitcode/BitcodeWriterPass.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IRPrinter/IRPrintingPasses.h"
#include "llvm/SYCLPostLink/ESIMDPostSplitProcessing.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LineIterator.h"

using namespace llvm;

namespace {

Error saveModuleIRInFile(Module &M, StringRef FilePath, bool OutputAssembly) {
  int FD = -1;
  if (std::error_code EC = sys::fs::openFileForWrite(FilePath, FD))
    return errorCodeToError(EC);

  raw_fd_ostream OS(FD, true);
  ModulePassManager MPM;
  ModuleAnalysisManager MAM;
  MAM.registerPass([&] { return PassInstrumentationAnalysis(); });
  if (OutputAssembly)
    MPM.addPass(PrintModulePass(OS, /*Banner=*/"",
                                /*ShouldPreserveUseListOrder=*/false,
                                /*EmitSummaryIndex=*/false,
                                /*ShouldRenumberMetadata=*/true));
  else
    MPM.addPass(BitcodeWriterPass(OS));

  MPM.run(M, MAM);
  return Error::success();
}

} // anonymous namespace

Expected<module_split::SplitModule>
llvm::sycl_post_link::saveModuleDesc(module_split::ModuleDesc &MD,
                                     std::string Prefix, bool OutputAssembly) {
  module_split::SplitModule SM;
  Prefix += OutputAssembly ? ".ll" : ".bc";
  MD.saveSplitInformationAsMetadata();
  Error E = saveModuleIRInFile(MD.getModule(), Prefix, OutputAssembly);
  if (E)
    return E;

  SM.ModuleFilePath = Prefix;
  SM.Symbols = MD.makeSymbolTable();
  return SM;
}

Expected<std::vector<module_split::SplitModule>>
llvm::sycl_post_link::parseSplitModulesFromFile(StringRef File) {
  auto EntriesMBOrErr = llvm::MemoryBuffer::getFile(File);

  if (!EntriesMBOrErr)
    return createFileError(File, EntriesMBOrErr.getError());

  line_iterator LI(**EntriesMBOrErr);
  // Symbols column is absent under -sycl-thin-lto; leave it empty then.
  bool HasSymbolsColumn;
  if (LI.is_at_eof())
    return createStringError(inconvertibleErrorCode(),
                             "invalid SYCL Table file.");
  if (*LI == "[Code|Properties|Symbols]")
    HasSymbolsColumn = true;
  else if (*LI == "[Code|Properties]")
    HasSymbolsColumn = false;
  else
    return createStringError(inconvertibleErrorCode(),
                             "invalid SYCL Table file.");

  ++LI;
  size_t ExpectedParts = HasSymbolsColumn ? 3 : 2;
  std::vector<module_split::SplitModule> Modules;
  while (!LI.is_at_eof()) {
    StringRef Line = *LI;
    if (Line.empty())
      return createStringError(inconvertibleErrorCode(),
                               "invalid SYCL table row.");

    SmallVector<StringRef, 3> Parts;
    Line.split(Parts, "|");
    if (Parts.size() != ExpectedParts)
      return createStringError(inconvertibleErrorCode(),
                               "invalid SYCL Table row.");

    StringRef IRFilePath = Parts[0];
    StringRef PropertyFilePath = Parts[1];
    if (PropertyFilePath.empty())
      return createStringError(inconvertibleErrorCode(),
                               "invalid SYCL Table row.");

    auto MBOrErr = MemoryBuffer::getFile(PropertyFilePath);
    if (!MBOrErr)
      return createFileError(PropertyFilePath, MBOrErr.getError());

    auto &MB = **MBOrErr;
    auto PropSetOrErr = llvm::util::PropertySetRegistry::read(&MB);
    if (!PropSetOrErr)
      return PropSetOrErr.takeError();

    llvm::util::PropertySetRegistry Properties = std::move(**PropSetOrErr);
    std::string Symbols;
    if (HasSymbolsColumn) {
      StringRef SymbolsFilePath = Parts[2];
      if (SymbolsFilePath.empty())
        return createStringError(inconvertibleErrorCode(),
                                 "invalid SYCL Table row.");
      MBOrErr = MemoryBuffer::getFile(SymbolsFilePath);
      if (!MBOrErr)
        return createFileError(SymbolsFilePath, MBOrErr.getError());

      auto &MB2 = *MBOrErr;
      Symbols = std::string(MB2->getBufferStart(), MB2->getBufferEnd());
    }
    Modules.emplace_back(IRFilePath, std::move(Properties), std::move(Symbols));
    ++LI;
  }

  return Modules;
}

std::string llvm::sycl_post_link::convertSettingsToString(
    const llvm::sycl_post_link::PostLinkSettings &Settings) {
  StringRef SpecConstMode =
      Settings.SpecConstMode ? SpecConstantsPass::convertHandlingModeToString(
                                   *Settings.SpecConstMode)
                             : "";

  return formatv(
      "OutputAssembly: {0}, SplitMode: {1}, SpecializationConstantMode: "
      "{2}, GenerateModuleWithDefaultSpecConstValues: {3}, "
      "EmitOnlyKernelsAsEntryPoints: {4}, EmitParamInfo: {5}, "
      "EmitProgramMetadata: {6}, EmitKernelNames: {7}, "
      "EmitExportedSymbols: {8}, EmitImportedSymbols: {9}, "
      "SuppressUndefinedFuncWarnings: {10}, UndefinedSymbolsAreErrors: {11}, "
      "{12}",
      Settings.OutputAssembly,
      module_split::convertSplitModeToString(Settings.SplitMode), SpecConstMode,
      Settings.GenerateModuleDescWithDefaultSpecConsts,
      Settings.EmitOnlyKernelsAsEntryPoints, Settings.EmitParamInfo,
      Settings.EmitProgramMetadata, Settings.EmitKernelNames,
      Settings.EmitExportedSymbols, Settings.EmitImportedSymbols,
      Settings.SuppressUndefinedFuncWarnings,
      Settings.UndefinedSymbolsAreErrors,
      sycl_post_link::convertESIMDOptionsToString(Settings.ESIMDOptions));
}

Expected<std::vector<module_split::SplitModule>>
llvm::sycl_post_link::performPostLinkProcessing(
    std::unique_ptr<Module> M,
    llvm::sycl_post_link::PostLinkSettings Settings) {
  std::vector<module_split::SplitModule> SplitModules;
  auto PostSplitCallback =
      [&SplitModules,
       Settings](std::unique_ptr<module_split::ModuleDesc> M) -> Error {
    if (Settings.UndefinedSymbolsAreErrors)
      if (Error E = module_split::diagnoseUndefinedSymbols(M->getModule()))
        return E;

    M->fixupLinkageOfDirectInvokeSimdTargets();

    bool Modified = false;
    bool SplitOccurred = false;
    auto ModulesOrErr = sycl_post_link::handleESIMD(
        std::move(M), Settings.ESIMDOptions, Modified, SplitOccurred);
    if (!ModulesOrErr)
      return ModulesOrErr.takeError();

    SmallVector<std::unique_ptr<module_split::ModuleDesc>, 2> &Modules =
        *ModulesOrErr;
    assert(Modules.size() &&
           "at least one module is expected after ESIMD split");

    SmallVector<std::unique_ptr<module_split::ModuleDesc>> NewModules;
    if (Settings.SpecConstMode)
      llvm::sycl_post_link::handleSpecializationConstants(
          Modules, *Settings.SpecConstMode, NewModules,
          Settings.GenerateModuleDescWithDefaultSpecConsts,
          Settings.SpecConstIDs.empty() ? nullptr : &Settings.SpecConstIDs);

    for (std::unique_ptr<module_split::ModuleDesc> &MD : NewModules)
      Modules.push_back(std::move(MD));

    for (std::unique_ptr<module_split::ModuleDesc> &MD : Modules) {
      if (MD->getModule().global_values().empty() &&
          MD->getModule().getModuleInlineAsm().empty())
        continue;

      size_t ID = SplitModules.size();
      StringRef Suffix = MD->isESIMD() ? "_esimd" : "";
      std::string OutIRFilename =
          (Settings.OutputPrefix + Suffix + "_" + Twine(ID)).str();
      Expected<module_split::SplitModule> SplitImageOrErr =
          saveModuleDesc(*MD, OutIRFilename, Settings.OutputAssembly);
      if (!SplitImageOrErr)
        return SplitImageOrErr.takeError();

      MD.reset();
      SplitModules.push_back(std::move(*SplitImageOrErr));
    }

    return Error::success();
  };

  module_split::ModuleSplitterSettings SplitSettings;
  SplitSettings.Mode = Settings.SplitMode;
  SplitSettings.SuppressUndefinedFuncWarnings =
      Settings.SuppressUndefinedFuncWarnings ||
      Settings.UndefinedSymbolsAreErrors;
  SplitSettings.Slices = Settings.Slices;
  if (Error E = module_split::splitSYCLModule(std::move(M), SplitSettings,
                                              PostSplitCallback))
    return createStringError(formatv("sycl post link processing failed. {0}",
                                     toString(std::move(E))));

  return SplitModules;
}
