//===----- SpecConstants.h - SYCL Specialization Constants Pass -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A transformation pass which converts symbolic id-based specialization
// constant intrinsics to integer id-based ones to later map to SPIRV spec
// constant operations. The spec constant IDs are symbolic before linkage to
// make separate compilation possible. After linkage all spec constants are
// available to the pass, and it can assign consistent integer IDs.
//===----------------------------------------------------------------------===//

#pragma once

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <vector>

namespace llvm {

class StringRef;

// Represents either an element of a composite specialization constant or a
// single scalar specialization constant - at SYCL RT level composite
// specialization constants are being represented as a single byte-array, while
// at SPIR-V level they are represented by a number of scalar specialization
// constants.
// The same representation is re-used for scalar specialization constants in
// order to unify they processing with composite ones.
struct SpecConstantDescriptor {
  // Encodes ID of a scalar specialization constants which is a leaf of some
  // composite specialization constant.
  unsigned ID;
  // Encodes offset from the beginning of composite, where scalar resides, i.e.
  // location of the scalar value within a byte-array containing the whole
  // composite specialization constant. If descriptor is used to represent a
  // whole scalar specialization constant instead of an element of a composite,
  // this field should be contain zero.
  unsigned Offset;
  // Encodes size of scalar specialization constant.
  unsigned Size;
};

using SpecIDMapTy = MapVector<StringRef, std::vector<SpecConstantDescriptor>>;

// Maps the symbolic ID of a native specialization constant to its first
// numeric ID. The constant takes consecutive IDs from there, one for every
// scalar element and for every undefined value used as its padding.
using NativeSpecConstantIDMapTy = StringMap<unsigned>;

class SpecConstantsPass : public OptionalPassInfoMixin<SpecConstantsPass> {
public:
  // HandlingMode parameter controls spec constant handling:
  // - default_values: spec constant uses are replaced by default values.
  // - emulation: spec constant intrinsics are replaced by RT buffers which
  //              are passed through kernel parameters.
  // - native: spec constant intrinsics are lowered to spirv intrinsics which
  //           retrieve values.
  enum class HandlingMode { default_values, emulation, native };

public:
  // In native mode, \p NativeIDs gives the numeric IDs of the specialization
  // constants, e.g. so that modules compiled for different devices agree on
  // them. Every specialization constant of the module must be in it. If it is
  // null, the IDs are assigned in the order of the uses in the module.
  SpecConstantsPass(HandlingMode Mode = HandlingMode::emulation,
                    const NativeSpecConstantIDMapTy *NativeIDs = nullptr)
      : Mode(Mode), NativeIDs(NativeIDs) {
    assert((!NativeIDs || Mode == HandlingMode::native) &&
           "Numeric IDs are given only in native mode");
  }
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);

  static StringRef convertHandlingModeToString(HandlingMode Mode);

  // Searches given module for occurrences of specialization constant-specific
  // metadata and builds "spec constant name" -> vector<"spec constant int ID">
  // map
  static bool collectSpecConstantMetadata(const Module &M, SpecIDMapTy &IDMap);
  // Searches given module for occurrences of specialization constant-specific
  // metadata and builds vector of default values for every spec constant.
  static bool
  collectSpecConstantDefaultValuesMetadata(const Module &M,
                                           std::vector<char> &DefaultValues);

  // Adds the symbolic ID of every specialization constant used in \p M to
  // \p Counts, mapped to the number of numeric IDs it takes in native mode.
  // The specialization constants of \p M are lowered to native ones in the
  // process, so \p M is meant to be discarded afterwards.
  static void collectNativeSpecConstantIDCounts(Module &M,
                                                StringMap<unsigned> &Counts);
  // Assigns consecutive numeric IDs to the specialization constants in
  // \p Counts, as many as each of them takes, in the order of their symbolic
  // IDs, and returns the first ID of each.
  static NativeSpecConstantIDMapTy
  assignNativeSpecConstantIDs(const StringMap<unsigned> &Counts);

  // Name of the metadata which indicates this module was proccessed with the
  // default values handing mode.
  static constexpr char SPEC_CONST_DEFAULT_VAL_MODULE_MD_STRING[] =
      "sycl.specialization-constants-default-values-module";

private:
  HandlingMode Mode;
  const NativeSpecConstantIDMapTy *NativeIDs;
  // If set, receives the number of numeric IDs of every specialization
  // constant, see collectNativeSpecConstantIDCounts.
  StringMap<unsigned> *NativeIDCounts = nullptr;
};

bool checkModuleContainsSpecConsts(const Module &M);

} // namespace llvm
