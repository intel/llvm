//===- llvm/unittest/Support/PropertySetIO.cpp - Property set I/O tests ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/PropertySetIO.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::util;

namespace {

TEST(PropertySet, IntValuesIO) {
  // '1' in '1|20' means 'integer property'
  auto Content = "[Staff/Ages]\n"
                 "person1=1|20\n"
                 "person2=1|25\n"
                 "[Staff/Experience]\n"
                 "person1=1|1\n"
                 "person2=1|2\n"
                 "person3=1|12\n";
  auto MemBuf = MemoryBuffer::getMemBuffer(Content);
  // Parse a property set registry
  auto PropSetsPtr = PropertySetRegistry::read(MemBuf.get());

  if (!PropSetsPtr)
    FAIL() << "PropertySetRegistry::read failed\n";

  std::string Serialized;
  {
    llvm::raw_string_ostream OS(Serialized);
    // Serialize
    PropSetsPtr->get()->write(OS);
  }
  // Check that the original and the serialized version are equal
  ASSERT_EQ(Serialized, Content);
}

TEST(PropertySet, ByteArrayValuesIO) {
  // '2' in '2|...' means 'byte array property', Base64-encoded
  // encodes the following byte arrays:
  //   { 8, 0, 0, 0, 0, 0, 0, 0, 0x1 };
  //   { 40, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0x7F, 0xFF, 0x70 };
  // first 8 bytes are the size in bits (40) of what follows (5 bytes).

  auto Content = "[Opt/Param]\n"
                 "kernel1=2|IAAAAAAAAAQA\n"
                 "kernel2=2|oAAAAAAAAAw///3/wB\n";
  auto MemBuf = MemoryBuffer::getMemBuffer(Content);
  // Parse a property set registry
  auto PropSetsPtr = PropertySetRegistry::read(MemBuf.get());

  if (!PropSetsPtr)
    FAIL() << "PropertySetRegistry::read failed\n";

  std::string Serialized;
  {
    llvm::raw_string_ostream OS(Serialized);
    // Serialize
    PropSetsPtr->get()->write(OS);
  }
  // Check that the original and the serialized version are equal
  ASSERT_EQ(Serialized, Content);
}

TEST(PropertySet, EmptyByteArrayValue) {
  // An empty container has a null data pointer, which must not be passed to
  // memcpy.
  PropertyValue Prop{std::vector<char>{}};
  ASSERT_EQ(Prop.getType(), PropertyValue::BYTE_ARRAY);
  ASSERT_EQ(Prop.getByteArraySize(), 0u);
}

TEST(PropertySet, ValueEquality) {
  std::vector<uint8_t> Bytes1 = {1, 2, 3};
  std::vector<uint8_t> Bytes2 = {1, 2, 4};
  std::vector<uint8_t> Bytes3 = {1, 2};

  EXPECT_EQ(PropertyValue(uint32_t(1)), PropertyValue(uint32_t(1)));
  EXPECT_NE(PropertyValue(uint32_t(1)), PropertyValue(uint32_t(2)));

  EXPECT_EQ(PropertyValue(Bytes1), PropertyValue(Bytes1));
  // Same size, different contents.
  EXPECT_NE(PropertyValue(Bytes1), PropertyValue(Bytes2));
  // One is a prefix of the other.
  EXPECT_NE(PropertyValue(Bytes1), PropertyValue(Bytes3));
  EXPECT_EQ(PropertyValue(std::vector<uint8_t>{}),
            PropertyValue(std::vector<uint8_t>{}));

  // A UINT32 and a 4-byte array are never equal, even with the same bytes.
  std::vector<uint8_t> FourBytes = {1, 0, 0, 0};
  EXPECT_NE(PropertyValue(uint32_t(1)), PropertyValue(FourBytes));

  EXPECT_EQ(PropertyValue(), PropertyValue());
  EXPECT_NE(PropertyValue(), PropertyValue(uint32_t(0)));
}
} // namespace
