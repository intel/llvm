//===- SPIRVLLVMTranslation.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SPIRVLLVMTranslation.h"

#include "LLVMSPIRVLib.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/IntelGPUTargetParser.h"
#include <iostream>
#include <optional>
#include <sstream>

using namespace jit_compiler;
using namespace llvm;

static SPIRV::TranslatorOpts
createTranslatorOpts(ArrayRef<SPIRV::ExtensionID> AllowedExtensions) {
  // Options for translation between SPIR-V and LLVM IR.
  // Set SPIRV-V 1.5 as the maximum version number for now.
  SPIRV::TranslatorOpts TransOpt{SPIRV::VersionNumber::SPIRV_1_5};
  // Enable attachment of kernel arg names as metadata.
  TransOpt.enableGenArgNameMD();
  // Enable mem2reg.
  TransOpt.setMemToRegEnabled(true);
  for (auto &Ext : AllowedExtensions)
    TransOpt.setAllowedToUseExtension(Ext, true);
  TransOpt.setDesiredBIsRepresentation(
      SPIRV::BIsRepresentation::SPIRVFriendlyIR);
  TransOpt.setDebugInfoEIS(
      SPIRV::DebugInfoEIS::NonSemantic_Shader_DebugInfo_200);
  TransOpt.setSPIRVAllowUnknownIntrinsics({"llvm.genx."});
  return TransOpt;
}

SPIRV::TranslatorOpts &SPIRVLLVMTranslator::translatorOpts() {
  // Keep this in sync with clang/lib/Driver/ToolChains/Clang.cpp
  // TODO: consider introducing a config file that both clang and jit-compiler
  // could use during options setting.
  std::vector<SPIRV::ExtensionID> AllowedExtensions{
      SPIRV::ExtensionID::SPV_EXT_shader_atomic_float_add,
      SPIRV::ExtensionID::SPV_EXT_shader_atomic_float_min_max,
      SPIRV::ExtensionID::SPV_KHR_no_integer_wrap_decoration,
      SPIRV::ExtensionID::SPV_KHR_float_controls,
      SPIRV::ExtensionID::SPV_KHR_expect_assume,
      SPIRV::ExtensionID::SPV_KHR_linkonce_odr,
      SPIRV::ExtensionID::SPV_INTEL_subgroups,
      SPIRV::ExtensionID::SPV_INTEL_unstructured_loop_controls,
      SPIRV::ExtensionID::SPV_INTEL_function_pointers,
      SPIRV::ExtensionID::SPV_INTEL_kernel_attributes,
      SPIRV::ExtensionID::SPV_INTEL_inline_assembly,
      SPIRV::ExtensionID::SPV_INTEL_arbitrary_precision_integers,
      SPIRV::ExtensionID::SPV_INTEL_float_controls2,
      SPIRV::ExtensionID::SPV_INTEL_vector_compute,
      SPIRV::ExtensionID::SPV_INTEL_variable_length_array,
      SPIRV::ExtensionID::SPV_INTEL_fp_fast_math_mode,
      SPIRV::ExtensionID::SPV_INTEL_long_composites,
      SPIRV::ExtensionID::SPV_INTEL_arithmetic_fence,
      SPIRV::ExtensionID::SPV_INTEL_global_variable_decorations,
      SPIRV::ExtensionID::SPV_INTEL_cache_controls,
      SPIRV::ExtensionID::SPV_KHR_shader_clock,
      SPIRV::ExtensionID::SPV_INTEL_bindless_images,
      SPIRV::ExtensionID::SPV_INTEL_split_barrier,
      SPIRV::ExtensionID::SPV_INTEL_2d_block_io,
      SPIRV::ExtensionID::SPV_INTEL_subgroup_matrix_multiply_accumulate,
      SPIRV::ExtensionID::SPV_INTEL_bfloat16_conversion,
      SPIRV::ExtensionID::SPV_INTEL_joint_matrix,
      SPIRV::ExtensionID::SPV_KHR_uniform_group_instructions,
      SPIRV::ExtensionID::SPV_INTEL_masked_gather_scatter,
      SPIRV::ExtensionID::SPV_INTEL_tensor_float32_conversion,
      SPIRV::ExtensionID::SPV_INTEL_optnone,
      SPIRV::ExtensionID::SPV_KHR_non_semantic_info,
      SPIRV::ExtensionID::SPV_KHR_cooperative_matrix,
      SPIRV::ExtensionID::SPV_EXT_shader_atomic_float16_add,
      SPIRV::ExtensionID::SPV_INTEL_fp_max_error};

  static SPIRV::TranslatorOpts Opts = createTranslatorOpts(AllowedExtensions);
  return Opts;
}

Expected<SPIRV::TranslatorOpts>
SPIRVLLVMTranslator::translatorOpts(StringRef IGCATarget) {
  // For an IGCA target, enable exactly the extensions that the IGCA
  // specification allows at that target and the translator implements, so
  // that the module stays portable to every device at the target. Keep this in
  // sync with clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp.
  Expected<SmallVector<StringRef>> Extensions =
      IntelGPU::getIGCASPIRVExtensions(IGCATarget);
  if (!Extensions)
    return Extensions.takeError();
  static const StringMap<SPIRV::ExtensionID> KnownExtensions = {
#define EXT(X) {#X, SPIRV::ExtensionID::X},
#include "LLVMSPIRVExtensions.inc"
#undef EXT
  };
  std::vector<SPIRV::ExtensionID> AllowedExtensions;
  for (StringRef Ext : *Extensions) {
    auto It = KnownExtensions.find(Ext);
    if (It != KnownExtensions.end())
      AllowedExtensions.push_back(It->second);
  }
  SPIRV::TranslatorOpts Opts = createTranslatorOpts(AllowedExtensions);
  Opts.setIGCATarget(IGCATarget.str());
  return Opts;
}

Expected<jit_compiler::JITBinary *>
SPIRVLLVMTranslator::translateLLVMtoSPIRV(Module &Mod, JITContext &JITCtx,
                                          StringRef IGCATarget) {
  std::optional<SPIRV::TranslatorOpts> IGCAOpts;
  if (!IGCATarget.empty())
    if (auto Error = translatorOpts(IGCATarget).moveInto(IGCAOpts))
      return Error;
  std::ostringstream BinaryStream;
  std::string ErrMsg;
  auto Success = llvm::writeSpirv(&Mod, IGCAOpts ? *IGCAOpts : translatorOpts(),
                                  BinaryStream, ErrMsg);
  if (!Success) {
    return createStringError(
        inconvertibleErrorCode(),
        "Translation of LLVM IR to SPIR-V failed with error %s",
        ErrMsg.c_str());
  }
  return &JITCtx.emplaceBinary(BinaryStream.str(), BinaryFormat::SPIRV);
}
