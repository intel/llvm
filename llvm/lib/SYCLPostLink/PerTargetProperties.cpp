//===- PerTargetProperties.cpp - Fold per-IGCA-target property sets -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/SYCLPostLink/PerTargetProperties.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"

#include <utility>

using namespace llvm;
using namespace llvm::util;

namespace llvm {
namespace sycl_post_link {

std::string getPerTargetSetName(StringRef Target, StringRef SetName) {
  auto [Namespace, Rest] = SetName.split('/');
  return (Namespace + Twine('/') + Target + Twine('/') + Rest).str();
}

PropertySetRegistry
foldPerTargetProperties(ArrayRef<PerTargetPropertySets> PropsPerTarget) {
#ifndef NDEBUG
  // Two entries for the same target would write to the same per-target sets,
  // and the second would silently overwrite the first.
  StringSet<> SeenTargets;
  for (const PerTargetPropertySets &In : PropsPerTarget)
    assert(SeenTargets.insert(In.Target).second &&
           "each IGCA target must appear at most once");
#endif

  const unsigned NumTargets = PropsPerTarget.size();

  // Regroup the input by set name, with one slot per target. For example, with
  // igca_10 and igca_20 having "SYCL/misc properties" and only igca_10 having
  // "SYCL/device requirements":
  //   "SYCL/misc properties"     -> { &igca_10's set, &igca_20's set }
  //   "SYCL/device requirements" -> { &igca_10's set, nullptr }
  MapVector<StringRef, SmallVector<const PropertySet *>> SetsByName;
  for (unsigned I = 0; I < NumTargets; ++I) {
    const PropertySetRegistry::MapTy &TargetSets =
        PropsPerTarget[I].Props->getPropSets();
    for (const auto &[SetName, SetContent] : TargetSets) {
      // The first time a set name is seen, create NumTargets empty slots.
      SmallVector<const PropertySet *> &SetsPerTarget = SetsByName[SetName];
      if (SetsPerTarget.empty())
        SetsPerTarget.resize(NumTargets, nullptr);
      SetsPerTarget[I] = &SetContent;
    }
  }

  PropertySetRegistry UberModuleRegistry;
  // Fold one set at a time; each one is independent of the others.
  for (const auto &[SetName, SetsPerTarget] : SetsByName) {
    // Regroup this set by key: each key maps to the (target index, value)
    // pairs of the targets that have it. Targets without the key are left out.
    MapVector<StringRef,
              SmallVector<std::pair<unsigned, const PropertyValue *>>>
        Keys;
    for (unsigned I = 0; I < NumTargets; ++I)
      if (const PropertySet *SetContent = SetsPerTarget[I])
        for (const auto &[Key, Value] : *SetContent)
          Keys[Key].emplace_back(I, &Value);

    PropertySet Flat;
    SmallVector<PropertySet> OutPerTarget(NumTargets);
    // Each key is decided on its own: flat or per target.
    for (const auto &[Key, ValuesPerTarget] : Keys) {
      // A property only stays flat when every target agrees on it. Being
      // absent for a target is a disagreement: "missing" is meaningful for
      // most properties, so it has to be preserved per target.
      const PropertyValue &First = *ValuesPerTarget.front().second;
      bool IsUniform = ValuesPerTarget.size() == NumTargets &&
                       all_of(drop_begin(ValuesPerTarget), [&](const auto &P) {
                         return *P.second == First;
                       });
      if (IsUniform) {
        Flat.insert({Key, First});
        continue;
      }
      for (const auto &[I, Value] : ValuesPerTarget)
        OutPerTarget[I].insert({Key, *Value});
    }

    // Sets are built locally and moved in at the end, because adding a set to
    // UberModuleRegistry invalidates references to the sets it already holds.
    if (!Flat.empty())
      UberModuleRegistry[SetName] = std::move(Flat);
    for (unsigned I = 0; I < NumTargets; ++I) {
      if (OutPerTarget[I].empty())
        continue;
      std::string Name = getPerTargetSetName(PropsPerTarget[I].Target, SetName);
      UberModuleRegistry[Name] = std::move(OutPerTarget[I]);
    }
  }
  return UberModuleRegistry;
}

} // namespace sycl_post_link
} // namespace llvm
