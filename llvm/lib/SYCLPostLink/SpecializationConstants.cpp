//= SpecializationConstants.cpp - Processing of SYCL Specialization Constants //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// See comments in the header.
//===----------------------------------------------------------------------===//

#include "llvm/SYCLPostLink/SpecializationConstants.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/SYCLLowerIR/SpecConstants.h"
#include "llvm/SYCLPostLink/ModuleSplitter.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/IPO/StripDeadPrototypes.h"

#include <optional>

using namespace llvm;
using namespace llvm::module_split;

namespace {

bool lowerSpecConstants(ModuleDesc &MD, SpecConstantsPass::HandlingMode Mode,
                        const NativeSpecConstantIDMapTy *NativeIDs) {
  ModulePassManager RunSpecConst;
  ModuleAnalysisManager MAM;
  SpecConstantsPass SCP(Mode, NativeIDs);
  // Register required analysis.
  MAM.registerPass([&] { return PassInstrumentationAnalysis(); });
  RunSpecConst.addPass(std::move(SCP));

  // Perform the specialization constant intrinsics transformation on resulting
  // module.
  PreservedAnalyses Res = RunSpecConst.run(MD.getModule(), MAM);
  MD.Props.SpecConstsMet = !Res.areAllPreserved();
  return MD.Props.SpecConstsMet;
}

/// Function generates the copy of the given \p MD where all uses of
/// Specialization constants are replaced by corresponding default values.
/// If the Module in \p MD doesn't contain specialization constants then
/// std::nullopt is returned.
std::optional<std::unique_ptr<ModuleDesc>>
cloneModuleWithSpecConstsReplacedByDefaultValues(const ModuleDesc &MD) {
  if (!checkModuleContainsSpecConsts(MD.getModule()))
    return std::nullopt;

  std::unique_ptr<ModuleDesc> NewMD = MD.clone();
  NewMD->setSpecConstantDefault(true);

  ModulePassManager MPM;
  // StripDeadPrototypesPass requires FunctionAnalysisManagerModuleProxy. FAM
  // must outlive MAM.
  FunctionAnalysisManager FAM;
  FAM.registerPass([&] { return PassInstrumentationAnalysis(); });
  ModuleAnalysisManager MAM;
  SpecConstantsPass SCP(SpecConstantsPass::HandlingMode::default_values);
  MAM.registerPass([&] { return PassInstrumentationAnalysis(); });
  MAM.registerPass([&] { return FunctionAnalysisManagerModuleProxy(FAM); });
  FAM.registerPass([&] { return ModuleAnalysisManagerFunctionProxy(MAM); });
  MPM.addPass(std::move(SCP));
  MPM.addPass(StripDeadPrototypesPass());

  PreservedAnalyses Res = MPM.run(NewMD->getModule(), MAM);
  NewMD->Props.SpecConstsMet = !Res.areAllPreserved();
  assert(NewMD->Props.SpecConstsMet &&
         "SpecConstsMet should be true since the presence of SpecConsts "
         "has been checked before the run of the pass");
  NewMD->rebuildEntryPoints();
  return std::move(NewMD);
}

} // namespace

bool llvm::sycl_post_link::handleSpecializationConstants(
    SmallVectorImpl<std::unique_ptr<ModuleDesc>> &MDs,
    std::optional<SpecConstantsPass::HandlingMode> Mode,
    SmallVectorImpl<std::unique_ptr<ModuleDesc>> &NewModuleDescs,
    bool GenerateModuleDescWithDefaultSpecConsts,
    const NativeSpecConstantIDMapTy *NativeIDs) {
  bool Modified = false;
  for (std::unique_ptr<ModuleDesc> &MD : MDs) {
    if (GenerateModuleDescWithDefaultSpecConsts)
      if (std::optional<std::unique_ptr<ModuleDesc>> NewMD =
              cloneModuleWithSpecConstsReplacedByDefaultValues(*MD))
        NewModuleDescs.push_back(std::move(*NewMD));

    if (Mode)
      Modified |= lowerSpecConstants(*MD, *Mode, NativeIDs);
  }

  return Modified;
}

Expected<NativeSpecConstantIDMapTy>
llvm::sycl_post_link::readNativeSpecConstantIDs(StringRef File) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
      MemoryBuffer::getFile(File);
  if (!BufferOrErr)
    return createFileError(File, BufferOrErr.getError());

  NativeSpecConstantIDMapTy IDs;
  SmallVector<StringRef> Lines;
  StringRef Buffer = (*BufferOrErr)->getBuffer();
  Buffer.split(Lines, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef Line : Lines) {
    auto [SymID, FirstID] = Line.rsplit(' ');
    unsigned ID;
    if (SymID.empty() || FirstID.getAsInteger(10, ID))
      return createStringError("invalid specialization constant ID '" + Line +
                               "' in '" + File + "'");
    IDs[SymID] = ID;
  }
  return IDs;
}

Error llvm::sycl_post_link::writeNativeSpecConstantIDs(
    StringRef File, const NativeSpecConstantIDMapTy &IDs) {
  std::error_code EC;
  raw_fd_ostream OS(File, EC, sys::fs::OF_Text);
  if (EC)
    return createFileError(File, EC);
  // The specialization constants are sorted, so the file does not depend on
  // the order of the map.
  SmallVector<StringRef> SymIDs(IDs.keys());
  llvm::sort(SymIDs);
  for (StringRef SymID : SymIDs)
    OS << SymID << ' ' << IDs.lookup(SymID) << '\n';
  return Error::success();
}
