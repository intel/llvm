//===- PerTargetProperties.h - Fold per-IGCA-target property sets ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Folds the property sets of the sub-modules of an uber-module, one sub-module
// per IGCA target, into the single property set registry the device image
// carries. See sycl/doc/design/PropertySets.md for the resulting layout.
//===----------------------------------------------------------------------===//

#ifndef LLVM_SYCL_POST_LINK_PER_TARGET_PROPERTIES_H
#define LLVM_SYCL_POST_LINK_PER_TARGET_PROPERTIES_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/PropertySetIO.h"

#include <string>

namespace llvm {
namespace sycl_post_link {

/// The property sets one sub-module of an uber-module contributes to the fold.
struct PerTargetPropertySets {
  /// IGCA target the sub-module was compiled for, for example "igca_10".
  StringRef Target;
  const util::PropertySetRegistry *Props;
};

/// Builds the name a set takes when it holds values for a single IGCA target.
/// The target is inserted after the leading namespace component, so
/// ("igca_10", "SYCL/device requirements") gives
/// "SYCL/igca_10/device requirements".
std::string getPerTargetSetName(StringRef Target, StringRef SetName);

/// Folds the per-target property sets of an uber-module's sub-modules into the
/// single registry its device image carries.
///
/// A property that is present with the same value for every target is emitted
/// once under its original set name. A property that is absent for some target
/// or whose value differs between targets is emitted once per target, under the
/// name getPerTargetSetName() returns, so that the per-set key and value
/// formats stay unchanged. A key therefore never appears in both the flat set
/// and a per-target set.
///
/// \p PropsPerTarget must hold one entry per IGCA target, each target appearing
/// at most once, describing sub-modules that define the same set of kernels.
util::PropertySetRegistry
foldPerTargetProperties(ArrayRef<PerTargetPropertySets> PropsPerTarget);

} // namespace sycl_post_link
} // namespace llvm

#endif // LLVM_SYCL_POST_LINK_PER_TARGET_PROPERTIES_H
