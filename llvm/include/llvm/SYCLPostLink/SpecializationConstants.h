//= SpecializationConstants.h - Processing of SYCL Specialization Constants ==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Specialization constants processing consists of lowering and generation
// of new module with spec consts replaced by default values.
//===----------------------------------------------------------------------===//

#ifndef LLVM_SYCL_POST_LINK_SPECIALIZATION_CONSTANTS_H
#define LLVM_SYCL_POST_LINK_SPECIALIZATION_CONSTANTS_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/SYCLLowerIR/SpecConstants.h"
#include "llvm/SYCLPostLink/ModuleSplitter.h"
#include "llvm/Support/Error.h"

#include <memory>
#include <optional>

namespace llvm {
namespace sycl_post_link {

/// Metadata and intrinsics related to SYCL specialization constants are lowered
/// depending on the given
/// \p Mode. If \p Mode is std::nullopt, then no lowering happens.
/// If \p GenerateModuleDescWithDefaultSpecConsts is true, then a generation
/// of new modules with specialization constants replaced by default values
/// happens and the result is written in \p NewModuleDescs.
/// In native mode, \p NativeIDs, if not null, gives the numeric IDs of the
/// specialization constants, see SpecConstantsPass.
///
/// \returns Boolean value indicating whether the lowering has changed the input
/// modules.
bool handleSpecializationConstants(
    llvm::SmallVectorImpl<std::unique_ptr<module_split::ModuleDesc>> &MDs,
    std::optional<SpecConstantsPass::HandlingMode> Mode,
    llvm::SmallVectorImpl<std::unique_ptr<module_split::ModuleDesc>>
        &NewModuleDescs,
    bool GenerateModuleDescWithDefaultSpecConsts,
    const NativeSpecConstantIDMapTy *NativeIDs = nullptr);

/// Reads the numeric IDs of native specialization constants from \p File, which
/// has a line '<symbolic ID> <first numeric ID>' for every specialization
/// constant.
Expected<NativeSpecConstantIDMapTy> readNativeSpecConstantIDs(StringRef File);

/// Writes \p IDs to \p File in the format read by readNativeSpecConstantIDs.
Error writeNativeSpecConstantIDs(StringRef File,
                                 const NativeSpecConstantIDMapTy &IDs);

} // namespace sycl_post_link
} // namespace llvm

#endif // LLVM_SYCL_POST_LINK_SPECIALIZATION_CONSTANTS_H
