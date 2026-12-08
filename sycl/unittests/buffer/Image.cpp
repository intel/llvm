//==-------- buffer_location.cpp --- check buffer_location property --------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include <helpers/UrMock.hpp>

#include <sycl/sycl.hpp>

#include <gtest/gtest.h>

TEST(ImageTest, ImageGetSize) {
  constexpr size_t ElementsCount = 4;
  constexpr size_t ChannelsCount = 4;
  sycl::image<1> Image(sycl::image_channel_order::rgba,
                       sycl::image_channel_type::fp32, sycl::range<1>(ElementsCount));

  EXPECT_EQ(ElementsCount * ChannelsCount * sizeof(float), Image.get_size());
}

TEST(ImageTest, ImageRejectsSRGBChannelType) {
  // sRGB as a channel type is bindless-only; sycl::image uses the
  // ext_oneapi_srgba channel order instead.
  try {
    sycl::image<2> Image(sycl::image_channel_order::rgba,
                         sycl::image_channel_type::ext_oneapi_unorm_int8_srgb,
                         sycl::range<2>(4, 4));
    FAIL() << "Expected sycl::exception";
  } catch (const sycl::exception &E) {
    EXPECT_EQ(E.code(), sycl::errc::invalid);
  }
}

TEST(ImageTest, InteropImageRejectsSRGBChannelType) {
  sycl::unittest::UrMock<sycl::backend::ext_oneapi_level_zero> Mock;
  sycl::context Ctx{sycl::platform{}};

  // sRGB as a channel type is bindless-only, also for interop images.
  sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::image<2>>
      Input{mock::createDummyHandle<ze_image_handle_t>(),
            sycl::image_channel_order::rgba,
            sycl::image_channel_type::ext_oneapi_unorm_int8_srgb,
            sycl::range<2>(4, 4),
            sycl::ext::oneapi::level_zero::ownership::keep};
  try {
    sycl::make_image<sycl::backend::ext_oneapi_level_zero, 2>(Input, Ctx,
                                                              sycl::event{});
    FAIL() << "Expected sycl::exception";
  } catch (const sycl::exception &E) {
    EXPECT_EQ(E.code(), sycl::errc::invalid);
  }
}
