//==---- PerTargetPropertySets.cpp --- Per-IGCA-target property set tests --==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/device_binary_image.hpp>
#include <helpers/MockDeviceImage.hpp>

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

using namespace sycl::detail;
using namespace sycl::unittest;

namespace {

// The set names, property names and values below are only examples for
// exercising the parser. They are not guaranteed to match how real properties
// are produced or which values they can take.
constexpr char DevReqs[] = __SYCL_PROPERTY_SET_SYCL_DEVICE_REQUIREMENTS;
constexpr char Misc[] = __SYCL_PROPERTY_SET_SYCL_MISC_PROP;
constexpr char DevReqs10[] = "SYCL/igca_10/device requirements";
constexpr char DevReqs20[] = "SYCL/igca_20/device requirements";
constexpr char Misc20[] = "SYCL/igca_20/misc properties";

MockProperty makeUint32Prop(const std::string &Name, uint32_t Value) {
  std::vector<char> Data(sizeof(Value));
  std::memcpy(Data.data(), &Value, sizeof(Value));
  return {Name, Data, SYCL_PROPERTY_TYPE_UINT32};
}

void addIgcaMarker(MockPropertySet &Props) {
  Props.insert(__SYCL_PROPERTY_SET_SYCL_IGCA_METADATA,
               makeUint32Prop("isIgcaModule", 1));
}

// Owns a mock image together with the runtime wrapper built over it.
class TestImage {
public:
  explicit TestImage(MockPropertySet Props)
      : Mock{std::vector<MockOffloadEntry>{}, std::move(Props)},
        Native{Mock.convertToNativeType()}, Img{&Native} {}
  const RTDeviceBinaryImage &get() const { return Img; }

private:
  MockDeviceImage Mock;
  sycl_device_binary_struct Native;
  RTDeviceBinaryImage Img;
};

uint32_t valueOf(sycl_device_binary_property Prop) {
  return DeviceBinaryProperty(Prop).asUint32();
}

// Builds an --offload-arch image where igca_10 and igca_20 require different
// values of "reqd" and igca_20 has its own "optLevel", while "flatReq" and
// "isEsimdImage" are shared by both targets.
MockPropertySet makeIgcaProps() {
  MockPropertySet Props;
  addIgcaMarker(Props);
  Props.insert(DevReqs, makeUint32Prop("flatReq", 7));
  Props.insert(DevReqs10, makeUint32Prop("reqd", 1));
  Props.insert(DevReqs20, makeUint32Prop("reqd", 2));
  Props.insert(Misc, makeUint32Prop("isEsimdImage", 0));
  Props.insert(Misc20, makeUint32Prop("optLevel", 3));
  return Props;
}

TEST(PerTargetPropertySets, SplitPerTargetSetName) {
  auto Name = splitPerTargetSetName("SYCL/igca_10/device requirements");
  ASSERT_TRUE(Name.has_value());
  EXPECT_EQ(Name->Target, "igca_10");
  EXPECT_EQ(Name->BaseName, "SYCL/device requirements");

  // Other namespaces and suffixed targets are split the same way.
  Name = splitPerTargetSetName("SYCLBIN/igca_20ca/global metadata");
  ASSERT_TRUE(Name.has_value());
  EXPECT_EQ(Name->Target, "igca_20ca");
  EXPECT_EQ(Name->BaseName, "SYCLBIN/global metadata");

  // Flat set names, and names whose middle component is not an IGCA target,
  // are not per-target set names.
  EXPECT_FALSE(splitPerTargetSetName("SYCL/device requirements"));
  EXPECT_FALSE(splitPerTargetSetName("SYCL/other/device requirements"));
  EXPECT_FALSE(splitPerTargetSetName("SYCL/igca_/device requirements"));
  EXPECT_FALSE(splitPerTargetSetName("no namespace"));
}

TEST(PerTargetPropertySets, ParsesPerTargetSets) {
  TestImage Image{makeIgcaProps()};
  const RTDeviceBinaryImage &Img = Image.get();
  ASSERT_TRUE(Img.isIgcaModule());

  const auto &Sets = Img.getPerTargetPropertySets();
  ASSERT_EQ(Sets.size(), 3u);
  EXPECT_EQ(Sets[0].Name.Target, "igca_10");
  EXPECT_EQ(Sets[0].Name.BaseName, DevReqs);
  EXPECT_EQ(Sets[1].Name.Target, "igca_20");
  EXPECT_EQ(Sets[1].Name.BaseName, DevReqs);
  EXPECT_EQ(Sets[2].Name.Target, "igca_20");
  EXPECT_EQ(Sets[2].Name.BaseName, Misc);

  auto Range = Img.getPerTargetPropertySet(DevReqs, "igca_20");
  ASSERT_EQ(Range.size(), 1u);
  EXPECT_STREQ((*Range.begin())->Name, "reqd");
  EXPECT_EQ(valueOf(*Range.begin()), 2u);

  // igca_10 has no misc properties of its own, and igca_30 is not in the
  // image at all.
  EXPECT_TRUE(Img.getPerTargetPropertySet(Misc, "igca_10").empty());
  EXPECT_TRUE(Img.getPerTargetPropertySet(DevReqs, "igca_30").empty());
}

TEST(PerTargetPropertySets, FlatGettersAreUnchanged) {
  TestImage Image{makeIgcaProps()};
  const RTDeviceBinaryImage &Img = Image.get();
  // The flat getters still return only the flat sets.
  ASSERT_EQ(Img.getDeviceRequirements().size(), 1u);
  EXPECT_STREQ((*Img.getDeviceRequirements().begin())->Name, "flatReq");
  ASSERT_EQ(Img.getMiscProperties().size(), 1u);
  EXPECT_STREQ((*Img.getMiscProperties().begin())->Name, "isEsimdImage");
}

TEST(PerTargetPropertySets, EffectiveLookup) {
  TestImage Image{makeIgcaProps()};
  const RTDeviceBinaryImage &Img = Image.get();

  // A per-target property is found for its own target only.
  auto Prop = Img.getProperty(DevReqs, "reqd", "igca_10");
  ASSERT_NE(Prop, nullptr);
  EXPECT_EQ(valueOf(Prop), 1u);
  Prop = Img.getProperty(DevReqs, "reqd", "igca_20");
  ASSERT_NE(Prop, nullptr);
  EXPECT_EQ(valueOf(Prop), 2u);
  EXPECT_EQ(Img.getProperty(DevReqs, "reqd", "igca_30"), nullptr);

  // A flat property applies to every target, including ones that have
  // per-target variants of the same set.
  Prop = Img.getProperty(DevReqs, "flatReq", "igca_20");
  ASSERT_NE(Prop, nullptr);
  EXPECT_EQ(valueOf(Prop), 7u);

  // optLevel exists for igca_20 only, so igca_10 does not see it.
  Prop = Img.getProperty(Misc, "optLevel", "igca_20");
  ASSERT_NE(Prop, nullptr);
  EXPECT_EQ(valueOf(Prop), 3u);
  EXPECT_EQ(Img.getProperty(Misc, "optLevel", "igca_10"), nullptr);

  EXPECT_EQ(Img.getProperty(DevReqs, "missing", "igca_10"), nullptr);
  EXPECT_EQ(Img.getProperty("SYCL/missing set", "reqd", "igca_10"), nullptr);
}

TEST(PerTargetPropertySets, IgnoredWithoutIgcaMarker) {
  // The same sets, but without the --offload-arch marker.
  MockPropertySet Props;
  Props.insert(DevReqs, makeUint32Prop("flatReq", 7));
  Props.insert(DevReqs10, makeUint32Prop("reqd", 1));
  TestImage Image{std::move(Props)};
  const RTDeviceBinaryImage &Img = Image.get();

  EXPECT_FALSE(Img.isIgcaModule());
  EXPECT_TRUE(Img.getPerTargetPropertySets().empty());
  EXPECT_TRUE(Img.getPerTargetPropertySet(DevReqs, "igca_10").empty());
  // Only the flat set is consulted.
  EXPECT_EQ(Img.getProperty(DevReqs, "reqd", "igca_10"), nullptr);
  EXPECT_NE(Img.getProperty(DevReqs, "flatReq", "igca_10"), nullptr);
}

} // namespace
