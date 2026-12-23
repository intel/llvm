//===- SPIRVLLVMTranslation.h - Translation between LLVM IR and SPIR-V ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "JITContext.h"
#include "LLVMSPIRVOpts.h"
#include "llvm/IR/Module.h"
#include <llvm/Support/Error.h>

namespace jit_compiler {

class SPIRVLLVMTranslator {
public:
  /// Translate the LLVM IR module Mod to SPIR-V, store it in the JITContext and
  /// return a pointer to its container. A non-empty IGCATarget, e.g.
  /// "igca_20ca", restricts the SPIR-V extensions to the ones that the IGCA
  /// target allows and records the target in the module.
  static llvm::Expected<JITBinary *>
  translateLLVMtoSPIRV(llvm::Module &Mod, JITContext &JITCtx,
                       llvm::StringRef IGCATarget = {});

private:
  /// Default settings for the SPIRV translation options.
  static SPIRV::TranslatorOpts &translatorOpts();

  /// Settings for the SPIRV translation options for the IGCA target
  /// IGCATarget.
  static llvm::Expected<SPIRV::TranslatorOpts>
  translatorOpts(llvm::StringRef IGCATarget);
};

} // namespace jit_compiler
