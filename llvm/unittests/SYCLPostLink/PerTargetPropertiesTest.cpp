//===- PerTargetPropertiesTest.cpp - Per-IGCA-target property fold tests --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/SYCLPostLink/PerTargetProperties.h"
#include "llvm/Support/raw_ostream.h"

#include "gtest/gtest.h"

#include <vector>

using namespace llvm;
using namespace llvm::sycl_post_link;
using namespace llvm::util;

namespace {

using Reg = PropertySetRegistry;

// The set names, keys, values and targets below are only examples for
// exercising the fold. They are not guaranteed to match how real properties
// are produced or which values they can take.
constexpr char Misc[] = "SYCL/misc properties";
constexpr char DevReqs[] = "SYCL/device requirements";
constexpr char KernelNames[] = "SYCL/kernel names";
constexpr char Misc10[] = "SYCL/igca_10/misc properties";
constexpr char Misc20[] = "SYCL/igca_20/misc properties";
constexpr char Misc30[] = "SYCL/igca_30/misc properties";
constexpr char DevReqs10[] = "SYCL/igca_10/device requirements";
constexpr char DevReqs20[] = "SYCL/igca_20/device requirements";

// "aspects" values, encoded like SYCLDeviceRequirements: sycl::aspect enum
// values as 32-bit integers.
const std::vector<uint32_t> Fp64 = {6};
const std::vector<uint32_t> Fp16 = {5};

std::string serialize(const PropertySetRegistry &R) {
  std::string S;
  raw_string_ostream OS(S);
  R.write(OS);
  return S;
}

// Compares serialized forms, so that both the set order and the key order
// within each set are checked.
void expectFolded(ArrayRef<PerTargetPropertySets> PropsPerTarget,
                  const PropertySetRegistry &Expected) {
  EXPECT_EQ(serialize(foldPerTargetProperties(PropsPerTarget)),
            serialize(Expected));
}

TEST(PerTargetProperties, PerTargetSetName) {
  // Everything after the namespace is kept verbatim, spaces included.
  EXPECT_EQ(getPerTargetSetName("igca_10", Reg::SYCL_DEVICE_REQUIREMENTS),
            "SYCL/igca_10/device requirements");
  EXPECT_EQ(getPerTargetSetName("igca_20", Reg::SYCL_KERNEL_PARAM_OPT_INFO),
            "SYCL/igca_20/kernel param opt");
  EXPECT_EQ(
      getPerTargetSetName("igca_30", Reg::SYCL_SPEC_CONSTANTS_DEFAULT_VALUES),
      "SYCL/igca_30/specialization constants default values");
  // Namespaces other than SYCL are treated the same way.
  EXPECT_EQ(getPerTargetSetName("igca_10", Reg::SYCLBIN_GLOBAL_METADATA),
            "SYCLBIN/igca_10/global metadata");
  // The target name is copied verbatim, whatever it looks like.
  EXPECT_EQ(getPerTargetSetName("igca_10r", Reg::SYCL_MISC_PROP),
            "SYCL/igca_10r/misc properties");
  EXPECT_EQ(getPerTargetSetName("igca_20ca", Reg::SYCL_MISC_PROP),
            "SYCL/igca_20ca/misc properties");
}

TEST(PerTargetProperties, UniformPropertiesStayFlat) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  B.add(Misc, "optLevel", 2u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  // Both targets agree, so the output is what a single target would produce.
  expectFolded(PropsPerTarget, A);
}

TEST(PerTargetProperties, DivergingPropertiesGoPerTarget) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  B.add(Misc, "optLevel", 3u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  Reg Expected;
  Expected.add(Misc10, "optLevel", 2u);
  Expected.add(Misc20, "optLevel", 3u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, UniformAndDivergingPropertiesSplitApart) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  A.add(Misc, "isEsimdImage", 1u);
  B.add(Misc, "optLevel", 3u);
  B.add(Misc, "isEsimdImage", 1u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  // optLevel differs so it is stored per target; isEsimdImage agrees so it
  // stays in the flat set.
  Reg Expected;
  Expected.add(Misc, "isEsimdImage", 1u);
  Expected.add(Misc10, "optLevel", 2u);
  Expected.add(Misc20, "optLevel", 3u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, EqualByteArraysStayFlat) {
  Reg A, B;
  A.add(DevReqs, "aspects", Fp64);
  B.add(DevReqs, "aspects", Fp64);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  expectFolded(PropsPerTarget, A);
}

TEST(PerTargetProperties, DifferentByteArraysGoPerTarget) {
  Reg A, B;
  A.add(DevReqs, "aspects", Fp64);
  B.add(DevReqs, "aspects", Fp16);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  Reg Expected;
  Expected.add(DevReqs10, "aspects", Fp64);
  Expected.add(DevReqs20, "aspects", Fp16);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, OneDissenterOfThreeSendsAllPerTarget) {
  Reg A, B, C;
  A.add(Misc, "optLevel", 2u);
  B.add(Misc, "optLevel", 2u);
  C.add(Misc, "optLevel", 3u);
  PerTargetPropertySets PropsPerTarget[] = {
      {"igca_10", &A}, {"igca_20", &B}, {"igca_30", &C}};
  // A majority does not make a property flat: if it did, igca_30 would read
  // both the flat value and its own.
  Reg Expected;
  Expected.add(Misc10, "optLevel", 2u);
  Expected.add(Misc20, "optLevel", 2u);
  Expected.add(Misc30, "optLevel", 3u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, MissingKeyInPresentSetIsNotUniform) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  A.add(Misc, "isEsimdImage", 1u);
  B.add(Misc, "isEsimdImage", 1u); // has the set, but not optLevel
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  // "Absent" is meaningful, so optLevel must not be flattened into a value
  // that would then apply to igca_20 as well.
  Reg Expected;
  Expected.add(Misc, "isEsimdImage", 1u);
  Expected.add(Misc10, "optLevel", 2u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, MissingSetIsNotUniform) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  B.add(DevReqs, "aspects", Fp64); // lacks the misc set entirely
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  // A target that lacks the whole set is treated like one that has the set
  // without the key, and that applies in both directions.
  Reg Expected;
  Expected.add(Misc10, "optLevel", 2u);
  Expected.add(DevReqs20, "aspects", Fp64);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, EmptyTargetIsNotUniform) {
  Reg A, B; // B has no properties at all
  A.add(Misc, "optLevel", 2u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  Reg Expected;
  Expected.add(Misc10, "optLevel", 2u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, SetsAreFoldedIndependently) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  A.add(DevReqs, "aspects", Fp64);
  A.add(KernelNames, "_ZTS6Kernel", 1u);
  B.add(Misc, "optLevel", 2u);
  B.add(DevReqs, "aspects", Fp16);
  B.add(KernelNames, "_ZTS6Kernel", 1u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_20", &B}};
  // Only the device requirements diverge. Sets come out in first-seen order,
  // and a set that splits is replaced in place by its per-target sets.
  Reg Expected;
  Expected.add(Misc, "optLevel", 2u);
  Expected.add(DevReqs10, "aspects", Fp64);
  Expected.add(DevReqs20, "aspects", Fp16);
  Expected.add(KernelNames, "_ZTS6Kernel", 1u);
  expectFolded(PropsPerTarget, Expected);
}

TEST(PerTargetProperties, SingleTargetIsUnchanged) {
  Reg A;
  A.add(Misc, "optLevel", 2u);
  A.add(DevReqs, "aspects", Fp64);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}};
  expectFolded(PropsPerTarget, A);
}

TEST(PerTargetProperties, NoInputsGivesEmptyRegistry) {
  EXPECT_EQ(serialize(foldPerTargetProperties({})), "");
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG)
TEST(PerTargetProperties, DuplicateTargetAsserts) {
  Reg A, B;
  A.add(Misc, "optLevel", 2u);
  B.add(Misc, "optLevel", 3u);
  PerTargetPropertySets PropsPerTarget[] = {{"igca_10", &A}, {"igca_10", &B}};
  EXPECT_DEATH(foldPerTargetProperties(PropsPerTarget),
               "each IGCA target must appear at most once");
}
#endif

} // namespace
