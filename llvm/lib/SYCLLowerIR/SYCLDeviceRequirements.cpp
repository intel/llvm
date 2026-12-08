//===----- SYCLDeviceRequirements.cpp - collect data for used aspects ----=-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/SYCLLowerIR/SYCLDeviceRequirements.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Module.h"
#include "llvm/SYCLLowerIR/DeviceConfigFile.hpp"
#include "llvm/Support/PropertySetIO.h"

#include <set>
#include <vector>

using namespace llvm;

static int64_t ExtractSignedIntegerFromMDNodeOperand(const MDNode *N,
                                                     unsigned OpNo) {
  Constant *C = cast<ConstantAsMetadata>(N->getOperand(OpNo).get())->getValue();
  return C->getUniqueInteger().getSExtValue();
}
static uint64_t ExtractUnsignedIntegerFromMDNodeOperand(const MDNode *N,
                                                        unsigned OpNo) {
  Constant *C = cast<ConstantAsMetadata>(N->getOperand(OpNo).get())->getValue();
  return C->getUniqueInteger().getZExtValue();
}
static llvm::StringRef ExtractStringFromMDNodeOperand(const MDNode *N,
                                                      unsigned OpNo) {
  MDString *S = cast<llvm::MDString>(N->getOperand(OpNo).get());
  return S->getString();
}

/// Adds the requirements given by the metadata of \p F to \p Reqs.
static void addFunctionRequirements(const Function &F,
                                    SYCLDeviceRequirements &Reqs) {
  if (auto *MDN = F.getMetadata("sycl_used_aspects")) {
    for (size_t I = 0, E = MDN->getNumOperands(); I < E; ++I) {
      StringRef AspectName = "";
      int64_t AspectValue;
      if (auto Pair = dyn_cast<MDNode>(MDN->getOperand(I))) {
        assert(Pair->getNumOperands() == 2);
        AspectName = ExtractStringFromMDNodeOperand(Pair, 0);
        AspectValue = ExtractSignedIntegerFromMDNodeOperand(Pair, 1);
      } else {
        AspectValue = ExtractSignedIntegerFromMDNodeOperand(MDN, I);
      }
      // Don't put internal aspects (with negative integer value) into the
      // requirements, they are used only for device image splitting.
      if (AspectValue >= 0)
        Reqs.Aspects.insert({AspectName, uint32_t(AspectValue)});
    }
  }

  if (auto *MDN = F.getMetadata("sycl_fixed_targets")) {
    for (size_t I = 0, E = MDN->getNumOperands(); I < E; ++I) {
      auto Val = ExtractUnsignedIntegerFromMDNodeOperand(MDN, I);
      Reqs.FixedTarget.insert(Val);
    }
  }

  if (auto *MDN = F.getMetadata("work_group_num_dim")) {
    uint32_t WGND = ExtractUnsignedIntegerFromMDNodeOperand(MDN, 0);
    if (!Reqs.ReqdWorkGroupSize.has_value())
      Reqs.WorkGroupNumDim = WGND;
  }

  if (auto *MDN = F.getMetadata("reqd_work_group_size")) {
    llvm::SmallVector<uint64_t, 3> NewReqdWorkGroupSize;
    for (size_t I = 0, E = MDN->getNumOperands(); I < E; ++I)
      NewReqdWorkGroupSize.push_back(
          ExtractUnsignedIntegerFromMDNodeOperand(MDN, I));
    if (!Reqs.ReqdWorkGroupSize.has_value())
      Reqs.ReqdWorkGroupSize = NewReqdWorkGroupSize;
  }

  if (auto *MDN = F.getMetadata("sycl_joint_matrix")) {
    auto Val = ExtractStringFromMDNodeOperand(MDN, 0);
    if (!Val.empty())
      Reqs.JointMatrix = Val;
  }

  if (auto *MDN = F.getMetadata("sycl_joint_matrix_mad")) {
    auto Val = ExtractStringFromMDNodeOperand(MDN, 0);
    if (!Val.empty())
      Reqs.JointMatrixMad = Val;
  }
}

/// Adds the requirements given by the metadata of the entry point \p F to
/// \p Reqs.
static void addEntryPointRequirements(const Function &F,
                                      SYCLDeviceRequirements &Reqs,
                                      bool AllowSubGroupSizeDisagreement) {
  if (auto *MDN = F.getMetadata("intel_reqd_sub_group_size")) {
    // There should only be at most one function with
    // intel_reqd_sub_group_size metadata when considering the entry
    // points of a module, but not necessarily when considering all the
    // functions of a module: an entry point with a
    // intel_reqd_sub_group_size can call an ESIMD function through
    // invoke_esimd, and that function has intel_reqd_sub_group_size=1,
    // which is valid.
    assert(MDN->getNumOperands() == 1 &&
           "intel_reqd_sub_group_size metadata expects exactly one argument!");
    auto MDValue = ExtractUnsignedIntegerFromMDNodeOperand(MDN, 0);
    // On disagreement, the first entry point processed wins; later
    // disagreeing values are silently dropped.
    if (!Reqs.SubGroupSize)
      Reqs.SubGroupSize = MDValue;
    else if (!AllowSubGroupSizeDisagreement)
      assert(*Reqs.SubGroupSize == static_cast<uint32_t>(MDValue));
  }
}

SYCLDeviceRequirements
llvm::computeDeviceRequirements(const Module &M,
                                const SetVector<Function *> &EntryPoints,
                                bool AllowSubGroupSizeDisagreement) {
  SYCLDeviceRequirements Reqs;
  // Process all functions in the module
  for (const Function &F : M)
    addFunctionRequirements(F, Reqs);

  // Process just the entry points in the module
  for (const Function *F : EntryPoints)
    addEntryPointRequirements(*F, Reqs, AllowSubGroupSizeDisagreement);

  return Reqs;
}

SYCLDeviceRequirements
llvm::computeDeviceRequirements(const Function &EntryPoint) {
  SYCLDeviceRequirements Reqs;
  // Process the functions which the entry point calls, directly or not. The
  // aspects of the functions defined in other translation units are not
  // propagated to the entry point.
  SmallPtrSet<const Function *, 16> Visited = {&EntryPoint};
  SmallVector<const Function *, 16> Worklist = {&EntryPoint};
  while (!Worklist.empty()) {
    const Function *F = Worklist.pop_back_val();
    addFunctionRequirements(*F, Reqs);
    for (const Instruction &I : instructions(*F))
      if (const auto *CB = dyn_cast<CallBase>(&I))
        if (const Function *Callee = CB->getCalledFunction())
          if (Visited.insert(Callee).second)
            Worklist.push_back(Callee);
  }

  addEntryPointRequirements(EntryPoint, Reqs,
                            /*AllowSubGroupSizeDisagreement=*/false);
  return Reqs;
}

bool llvm::isTargetCompatibleWithRequirements(
    const std::string &Target, const SYCLDeviceRequirements &ModuleReqs,
    bool IsESIMD) {
  if (Target.empty())
    return true;

  // TODO: If a target not found in the device config file is passed,
  // to SYCLPostLink, then we should probably throw an error. However,
  // since not all the information for all the targets is filled out
  // right now, we return true, having the affect that unrecognized
  // targets have no filtering applied to them.
  if (!is_contained(DeviceConfigFile::TargetTable, Target))
    return true;

  const DeviceConfigFile::TargetInfo &TargetInfo =
      DeviceConfigFile::TargetTable[Target];

  // Check to see if all the requirements of the input module
  // are compatbile with the target.
  for (const auto &Aspect : ModuleReqs.Aspects) {
    if (!is_contained(TargetInfo.aspects, Aspect.Name))
      return false;
  }

  // Check if module sub group size is compatible with the target.
  // For ESIMD, the reqd_sub_group_size will be 1; this is not
  // a supported by any backend (e.g. no backend can support a kernel
  // with sycl::reqd_sub_group_size(1)), but for ESIMD, this is
  // a special case.
  if (!IsESIMD && ModuleReqs.SubGroupSize.has_value() &&
      !is_contained(TargetInfo.subGroupSizes, *ModuleReqs.SubGroupSize))
    return false;

  return true;
}

std::map<StringRef, util::PropertyValue> SYCLDeviceRequirements::asMap() const {
  std::map<StringRef, util::PropertyValue> Requirements;

  // For all properties except for "aspects", we'll only add the
  // value to the map if the corresponding value from
  // SYCLDeviceRequirements has a value/is non-empty.
  std::vector<uint32_t> AspectValues;
  AspectValues.reserve(Aspects.size());
  for (const auto &Aspect : Aspects)
    AspectValues.push_back(Aspect.Value);
  Requirements["aspects"] = std::move(AspectValues);

  if (!FixedTarget.empty())
    Requirements["fixed_target"] =
        std::vector<uint32_t>(FixedTarget.begin(), FixedTarget.end());

  // TODO: Before intel/llvm#10620, the reqd_work_group_size attribute
  // stores its values as uint32_t, but this needed to be expanded to
  // uint64_t.  However, this change did not happen in ABI-breaking
  // window, so we attach the required work-group size as the
  // reqd_work_group_size_uint64_t attribute. At the next ABI-breaking
  // window, this can be changed back to reqd_work_group_size.
  if (ReqdWorkGroupSize.has_value())
    Requirements[util::PropertySetRegistry::PROPERTY_REQD_WORK_GROUP_SIZE] =
        *ReqdWorkGroupSize;

  if (JointMatrix.has_value())
    Requirements["joint_matrix"] = *JointMatrix;

  if (JointMatrixMad.has_value())
    Requirements["joint_matrix_mad"] = *JointMatrixMad;

  if (SubGroupSize.has_value())
    Requirements["reqd_sub_group_size"] = *SubGroupSize;

  if (WorkGroupNumDim.has_value())
    Requirements["work_group_num_dim"] = *WorkGroupNumDim;

  return Requirements;
}
