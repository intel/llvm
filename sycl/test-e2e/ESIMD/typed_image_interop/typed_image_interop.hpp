// Shared by the tests of the typed RGBA gathers and scatters on Level Zero
// images imported from textures of a graphics API and made into SYCL images
// with make_image:
// - The Level Zero images have the format of the data, with the missing
//   channels swizzled to 0 (alpha to 1). The SYCL images are rgba and fp32, as
//   the typed messages don't use their channel order and type.
// - An ESIMD kernel reads 16 pixels of two images per work-item through float4
//   image accessors with the R, GR, BGR or ABGR channel mask, and another one
//   writes every channel of a third image, masking the pixels past the width.
//   The first has 6 read accessors, the first 5 of the first image, as when a
//   kernel binds its unset images to the first one.
// - The kernels run for 2 frames on the same images, which the graphics API
//   fills before they are imported and again for the second frame, and reads
//   after each.
// - A run covers every format (float, half, unorm8, snorm8, unorm16 and
//   snorm16 with 1, 2 and 4 channels, and rgb10a2) with every number of its
//   channels used: the others are not read, and written as 0, alpha as 1.
// A test defines ESIMD_TYPED_IMAGE_LSC to use the APIs of Xe2 and later. The
// legacy APIs don't support formats under 4 bytes per pixel (8-bit with 1 and 2
// channels, and 16-bit with 1), which only the LSC tests cover.
//
// Options: --shader-states (D3D12: share the textures in the
// NON_PIXEL_SHADER_RESOURCE and UNORDERED_ACCESS states, not COMMON), --named
// (D3D12: import the textures by name, not by handle), WxH.

#pragma once

#include <sycl/accessor_image.hpp>
#include <sycl/backend.hpp>
#include <sycl/bit_cast.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/half_type.hpp>
#include <sycl/image.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/usm.hpp>

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace esimd = sycl::ext::intel::esimd;
namespace esimdx = sycl::ext::intel::experimental::esimd;
using esimd::rgba_channel_mask;
using esimd::simd;
using esimd::simd_mask;
constexpr auto L0 = sycl::backend::ext_oneapi_level_zero;

enum class Encoding { Float, UNorm, SNorm };

// The formats are indexed by id in the format tables of the graphics APIs
inline const char *formatNames[] = {"float",   "half",    "unorm8", "snorm8",
                                    "unorm16", "snorm16", "rgb10a2"};
inline const std::pair<Encoding, int> formatEncodings[] = {
    {Encoding::Float, 32}, {Encoding::Float, 16}, {Encoding::UNorm, 8},
    {Encoding::SNorm, 8},  {Encoding::UNorm, 16}, {Encoding::SNorm, 16},
    {Encoding::UNorm, 10}};

struct Format {
  int id;
  Encoding encoding;
  // Per channel. 10 is the 32-bit packed RGB10A2, whose alpha has 2 bits, with
  // red in the lowest bits.
  int bits;
  int channels;

  bool packed() const { return bits == 10; }
  int channelBits(int c) const { return packed() && c == 3 ? 2 : bits; }
  size_t pixelBytes() const {
    return packed() ? 4 : size_t(channels) * bits / 8;
  }
  uint32_t mask(int c) const {
    return channelBits(c) == 32 ? ~0u : (1u << channelBits(c)) - 1;
  }
  // Raw value of 1.0 in the normalized encodings
  int normMax(int c) const {
    return (1 << (channelBits(c) - (encoding == Encoding::SNorm))) - 1;
  }
  // Index of the channel count in the format tables
  int channelIndex() const { return channels == 1 ? 0 : channels == 2 ? 1 : 2; }
};

struct Options {
  bool shaderStates = false;
  bool named = false;
  int width = 97, height = 61;
  // Set by main before each call of runTest
  std::optional<Format> format;
  int usedChannels = 0;
};

inline uint32_t encodeFloat(const Format &f, float v) {
  return f.bits == 32 ? sycl::bit_cast<uint32_t>(v)
                      : sycl::bit_cast<uint16_t>(sycl::half(v));
}

// Value a typed read returns for a raw channel value
inline float decode(const Format &f, int c, uint32_t raw) {
  switch (f.encoding) {
  case Encoding::Float:
    return f.bits == 16 ? float(sycl::bit_cast<sycl::half>(uint16_t(raw)))
                        : sycl::bit_cast<float>(raw);
  case Encoding::UNorm:
    return float(double(raw) / f.normMax(c));
  case Encoding::SNorm: {
    const int v = f.bits == 8 ? int8_t(raw) : int16_t(raw);
    return float(std::max(double(v) / f.normMax(c), /*b=*/-1.0));
  }
  }
  return 0.f;
}

// Raw channel value for a random number
inline uint32_t rawValue(const Format &f, int c, uint32_t h) {
  switch (f.encoding) {
  case Encoding::Float: // exactly representable as half
    return encodeFloat(f, float(int(h % 2001) - 1000) / 8.f);
  case Encoding::UNorm:
    return h % (f.normMax(c) + 1);
  case Encoding::SNorm: // excludes the most negative value, also read as -1
    return (h % (2 * f.normMax(c) + 1) - f.normMax(c)) & f.mask(c);
  }
  return 0;
}

// Raw channel values of the contents of an image, by pixel then channel, which
// differ by salt. Every other 32x32 tile is constant (compressible), the others
// are noise. The generator is seeded with salt, so every run has the same
// values.
inline std::vector<uint32_t> pattern(const Options &o, uint32_t salt) {
  const Format &f = *o.format;
  std::mt19937 rng(salt);
  const int tilesX = (o.width + 31) / 32;
  std::vector<uint32_t> tiles(size_t(tilesX) * ((o.height + 31) / 32) *
                              f.channels);
  for (uint32_t &t : tiles)
    t = rng();
  std::vector<uint32_t> values(size_t(o.width) * o.height * f.channels);
  for (int y = 0; y < o.height; ++y)
    for (int x = 0; x < o.width; ++x)
      for (int c = 0; c < f.channels; ++c) {
        const bool constTile = (x / 32 + y / 32) % 2 == 0;
        const uint32_t h =
            constTile
                ? tiles[(size_t(y / 32) * tilesX + x / 32) * f.channels + c]
                : uint32_t(rng());
        values[(size_t(y) * o.width + x) * f.channels + c] = rawValue(f, c, h);
      }
  return values;
}

// Raw value after the kernel wrote it: 1 - v if unorm, else -v
inline uint32_t transformedValue(const Format &f, int c, uint32_t raw) {
  switch (f.encoding) {
  case Encoding::Float:
    return encodeFloat(f, -decode(f, c, raw));
  case Encoding::UNorm:
    return uint32_t(f.normMax(c)) - raw;
  case Encoding::SNorm:
    return (0u - raw) & f.mask(c);
  }
  return 0;
}

// Copies raw channel values, by pixel then channel, to or from rows of tightly
// packed pixels rowPitch bytes apart
inline void copyPixels(const Options &o, uint32_t *values, uint8_t *rows,
                       size_t rowPitch, bool toRows) {
  const Format &f = *o.format;
  for (int y = 0; y < o.height; ++y)
    for (int x = 0; x < o.width; ++x) {
      uint8_t *pixel = rows + y * rowPitch + x * f.pixelBytes();
      uint32_t *value = values + (size_t(y) * o.width + x) * f.channels;
      if (!f.packed()) {
        const size_t size = f.bits / 8;
        for (int c = 0; c < f.channels; ++c)
          toRows ? std::memcpy(pixel + c * size, &value[c], size)
                 : std::memcpy(&value[c], pixel + c * size, size);
        continue;
      }
      uint32_t word = 0;
      if (!toRows)
        std::memcpy(&word, pixel, /*count=*/4);
      for (int c = 0; c < f.channels; ++c)
        if (toRows)
          word |= value[c] << (c * f.bits);
        else
          value[c] = (word >> (c * f.bits)) & f.mask(c);
      if (toRows)
        std::memcpy(pixel, &word, /*count=*/4);
    }
}

// Writes the pattern to rows of tightly packed pixels rowPitch bytes apart
inline void packPattern(const Options &o, uint32_t salt, uint8_t *dst,
                        size_t rowPitch) {
  std::vector<uint32_t> values = pattern(o, salt);
  copyPixels(o, values.data(), dst, rowPitch, /*toRows=*/true);
}

// Returns the raw channel values of rows of tightly packed pixels
inline std::vector<uint32_t> unpack(const Options &o, uint8_t *src,
                                    size_t rowPitch) {
  std::vector<uint32_t> values(size_t(o.width) * o.height * o.format->channels);
  copyPixels(o, values.data(), src, rowPitch, /*toRows=*/false);
  return values;
}

inline void zeCheck(ze_result_t result, const char *what) {
  if (result != ZE_RESULT_SUCCESS)
    throw std::runtime_error(std::string(what) +
                             " failed: " + std::to_string(result));
}

// Level Zero image imported from external memory, made into a SYCL image that
// doesn't own it
struct ZeTexture {
  ze_image_handle_t zeImage = nullptr;
  std::optional<sycl::image<2>> image; // destroyed before the Level Zero image

  // importDesc points to the descriptor of the external memory of a texture
  // with the same format and size
  ZeTexture(sycl::queue &q, const Options &o, const void *importDesc) {
    static const ze_image_format_layout_t layouts[][3] = {
        {ZE_IMAGE_FORMAT_LAYOUT_32, ZE_IMAGE_FORMAT_LAYOUT_32_32,
         ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32},
        {ZE_IMAGE_FORMAT_LAYOUT_16, ZE_IMAGE_FORMAT_LAYOUT_16_16,
         ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16},
        {ZE_IMAGE_FORMAT_LAYOUT_8, ZE_IMAGE_FORMAT_LAYOUT_8_8,
         ZE_IMAGE_FORMAT_LAYOUT_8_8_8_8}};
    const Format &f = *o.format;
    ze_image_desc_t desc{ZE_STRUCTURE_TYPE_IMAGE_DESC, importDesc,
                         ZE_IMAGE_FLAG_KERNEL_WRITE, ZE_IMAGE_TYPE_2D};
    desc.format.layout = f.packed()
                             ? ZE_IMAGE_FORMAT_LAYOUT_10_10_10_2
                             : layouts[f.bits == 32   ? 0
                                       : f.bits == 16 ? 1
                                                      : 2][f.channelIndex()];
    desc.format.type =
        f.encoding == Encoding::UNorm   ? ZE_IMAGE_FORMAT_TYPE_UNORM
        : f.encoding == Encoding::SNorm ? ZE_IMAGE_FORMAT_TYPE_SNORM
                                        : ZE_IMAGE_FORMAT_TYPE_FLOAT;
    // Missing channels are read as 0, except alpha as 1
    desc.format.x = ZE_IMAGE_FORMAT_SWIZZLE_R;
    desc.format.y =
        f.channels > 1 ? ZE_IMAGE_FORMAT_SWIZZLE_G : ZE_IMAGE_FORMAT_SWIZZLE_0;
    desc.format.z =
        f.channels > 2 ? ZE_IMAGE_FORMAT_SWIZZLE_B : ZE_IMAGE_FORMAT_SWIZZLE_0;
    desc.format.w =
        f.channels > 3 ? ZE_IMAGE_FORMAT_SWIZZLE_A : ZE_IMAGE_FORMAT_SWIZZLE_1;
    desc.width = o.width;
    desc.height = o.height;
    desc.depth = 1;
    zeCheck(zeImageCreate(sycl::get_native<L0>(q.get_context()),
                          sycl::get_native<L0>(q.get_device()), &desc,
                          &zeImage),
            "zeImageCreate");
    try {
      // The channel order and type are not those of the Level Zero image
      image = sycl::make_image<L0, 2>(
          {zeImage, sycl::image_channel_order::rgba,
           sycl::image_channel_type::fp32, sycl::range<2>(o.width, o.height),
           sycl::ext::oneapi::level_zero::ownership::keep},
          q.get_context());
    } catch (...) {
      zeImageDestroy(zeImage);
      throw;
    }
  }
  ZeTexture(const ZeTexture &) = delete;

  ~ZeTexture() {
    image.reset(); // waits for the commands accessing the image
    zeImageDestroy(zeImage);
  }
};

constexpr int N = 16; // pixels per message

template <rgba_channel_mask M, typename Acc>
simd<float, N * esimd::get_num_channels_enabled(M)>
gather(const Acc &acc, simd<uint32_t, N> u, simd<uint32_t, N> v,
       simd_mask<N> mask) SYCL_ESIMD_FUNCTION {
#ifdef ESIMD_TYPED_IMAGE_LSC
  return esimdx::lsc_gather_rgba_typed<float, N, M>(acc, u, v, /*r=*/0,
                                                    /*lod=*/0, mask);
#else
  return esimdx::gather_rgba_typed<float, N, M>(acc, u, v, /*r=*/0, mask);
#endif
}

template <typename Acc>
void scatter(const Acc &acc, simd<uint32_t, N> u, simd<uint32_t, N> v,
             simd<float, N * 4> data, simd_mask<N> mask) SYCL_ESIMD_FUNCTION {
#ifdef ESIMD_TYPED_IMAGE_LSC
  esimdx::lsc_scatter_rgba_typed<float, N>(acc, u, v, /*r=*/0, /*lod=*/0, data,
                                           mask);
#else
  esimdx::scatter_rgba_typed<float, N>(acc, u, v, /*r=*/0, data, mask);
#endif
}

// Kernels of C channels: the first has only read accessors, and the second,
// which depends on its event, only a write accessor.
// - ReadKernel reads C channels of N pixels of src and of aux per work-item
//   into fetched: per pixel, C floats of src, then C floats of aux. src is read
//   through one of its 5 accessors by row, unmasked at columns clamped to the
//   width.
// - WriteKernel writes writeOffset - v, or -v if the offset is 0, to dst, where
//   v is the pixel of aux in fetched, and the other channels as 0, alpha as 1.
template <int C> class ReadKernel;
template <int C> class WriteKernel;

// Submitted through a kernel bundle, with the read accessors in an array
template <int C>
void readWrite(sycl::queue &q, sycl::image<2> &src, sycl::image<2> &aux,
               sycl::image<2> &dst, int width, int height, float writeOffset,
               float *fetched) {
  constexpr rgba_channel_mask M = C == 1   ? rgba_channel_mask::R
                                  : C == 2 ? rgba_channel_mask::GR
                                  : C == 3 ? rgba_channel_mask::BGR
                                           : rgba_channel_mask::ABGR;
  const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      q.get_context(), {q.get_device()},
      {sycl::get_kernel_id<ReadKernel<C>>(),
       sycl::get_kernel_id<WriteKernel<C>>()});
  const sycl::nd_range<2> range({size_t(height), size_t((width + N - 1) / N)},
                                /*localSize=*/{1, 1});
  const sycl::event readEvent = q.submit([&](sycl::handler &cgh) {
    cgh.use_kernel_bundle(bundle);
    using ReadAccessor =
        sycl::accessor<sycl::float4, 2, sycl::access::mode::read,
                       sycl::access::target::image>;
    auto read = [&](sycl::image<2> &image) {
      return image.get_access<sycl::float4, sycl::access::mode::read>(cgh);
    };
    ReadAccessor reads[6] = {read(src), read(src), read(src),
                             read(src), read(src), read(aux)};
    cgh.parallel_for<ReadKernel<C>>(
        range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const simd<uint32_t, N> u(
              uint32_t(it.get_global_id(/*Dimension=*/1) * N),
              /*Step=*/1);
          const simd<uint32_t, N> v(
              static_cast<uint32_t>(it.get_global_id(/*Dimension=*/0)));
          const simd_mask<N> mask = u < uint32_t(width);
          const simd<uint32_t, N> offset =
              (v * uint32_t(width) + u) * uint32_t(2 * C * 4); // in fetched

          simd<float, N * C> value;
          // Called with constants, as the index of an accessor must be
          auto readSrc = [&](int i) SYCL_ESIMD_FUNCTION {
            if (it.get_global_id(/*Dimension=*/0) % 5 == i)
              value = gather<M>(reads[i], esimd::min(u, uint32_t(width - 1)), v,
                                simd_mask<N>(/*Val=*/1));
          };
          readSrc(/*i=*/0), readSrc(/*i=*/1), readSrc(/*i=*/2),
              readSrc(/*i=*/3), readSrc(/*i=*/4);
          auto store = [&](int first) SYCL_ESIMD_FUNCTION {
            for (int c = 0; c < C; ++c)
              esimd::scatter<float, N>(
                  fetched, offset + uint32_t((first + c) * 4),
                  value.template select<N, 1>(c * N).read(), mask);
          };
          store(/*first=*/0);
          value = gather<M>(reads[5], u, v, mask);
          store(C);
        });
  });
  q.submit([&](sycl::handler &cgh) {
    cgh.use_kernel_bundle(bundle);
    cgh.depends_on(readEvent);
    auto dstAcc = dst.get_access<sycl::float4, sycl::access::mode::write>(cgh);
    cgh.parallel_for<WriteKernel<C>>(
        range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const simd<uint32_t, N> u(
              uint32_t(it.get_global_id(/*Dimension=*/1) * N),
              /*Step=*/1);
          const simd<uint32_t, N> v(
              static_cast<uint32_t>(it.get_global_id(/*Dimension=*/0)));
          const simd_mask<N> mask = u < uint32_t(width);
          const simd<uint32_t, N> offset =
              (v * uint32_t(width) + u) * uint32_t(2 * C * 4); // in fetched

          simd<float, N * 4> data = 0.f;
          for (int c = 0; c < C; ++c) {
            const simd<float, N> value = esimd::gather<float, N>(
                fetched, offset + uint32_t((C + c) * 4), mask);
#ifdef TRIGGER_BUG_GSD_14626
            // IGC miscompiles ?: on the scalar condition when the result is
            // assigned to a select: the condition sets 1 flag bit but
            // predicates all N lanes, so lanes 1..N-1 can be wrong. GSD-14626.
            // Multiplied instead of subtracted from 0 to negate zeros as well.
            data.template select<N, 1>(c * N) =
                writeOffset != 0.f ? writeOffset - value : value * -1.f;
#else
            // Selected with a per-lane mask, not with ?: on the scalar
            // condition, to avoid GSD-14626.
            // Multiplied instead of subtracted from 0 to negate zeros as well.
            simd<float, N> written = value * -1.f;
            written.merge(writeOffset - value,
                          simd_mask<N>(writeOffset != 0.f));
            data.template select<N, 1>(c * N) = written;
#endif
          }
          if constexpr (C < 4)
            data.template select<N, 1>(3 * N) = 1.f;
          scatter(dstAcc, u, v, data, mask);
        });
  });
}

// Runs the kernels for 2 frames on the same images and checks the values they
// read of src, and the raw values they wrote, which readDst returns with the
// graphics API. fill writes the contents of salt to src and of salt + 1 to aux
// with the graphics API: the test calls it with 0 before it imports the images.
// fill and readDst return after the graphics API completed, so SYCL starts
// after it. Returns the number of mismatching values.
inline size_t
readWriteAndCheck(sycl::queue &q, const Options &o, sycl::image<2> &src,
                  sycl::image<2> &aux, sycl::image<2> &dst,
                  const std::function<void(uint32_t)> &fill,
                  const std::function<std::vector<uint32_t>()> &readDst) {
  using Kernel = void (*)(sycl::queue &, sycl::image<2> &, sycl::image<2> &,
                          sycl::image<2> &, int, int, float, float *);
  static const Kernel kernels[] = {readWrite<1>, readWrite<2>, readWrite<3>,
                                   readWrite<4>};
  const Format &format = *o.format;
  const int usedChannels = o.usedChannels;
  const size_t numValues = size_t(o.width) * o.height * 2 * usedChannels;
  float *fetched = sycl::malloc_shared<float>(numValues, q);
  size_t errors = 0;
  for (uint32_t salt : {0u, 2u}) {
    if (salt)
      fill(salt);
    std::fill(fetched, fetched + numValues, /*value=*/-12345.f);
    kernels[usedChannels - 1](q, src, aux, dst, o.width, o.height,
                              format.encoding == Encoding::UNorm ? 1.f : 0.f,
                              fetched);
    q.wait_and_throw(); // the graphics API starts after the kernel completed
    const std::vector<uint32_t> dstValues = readDst();
    const std::vector<uint32_t> srcValues = pattern(o, salt),
                                auxValues = pattern(o, salt + 1);

    for (int y = 0; y < o.height; ++y)
      for (int x = 0; x < o.width; ++x)
        for (int channel = 0; channel < format.channels; ++channel) {
          const size_t pixel = size_t(y) * o.width + x;
          float read = 0.f, expectedRead = 0.f;
          // Unused channels are written as 0, alpha as 1
          uint32_t expectedWrite = channel != 3 ? 0
                                   : format.encoding == Encoding::Float
                                       ? encodeFloat(format, /*v=*/1.f)
                                       : uint32_t(format.normMax(channel));
          if (channel < usedChannels) {
            read = fetched[pixel * 2 * usedChannels + channel];
            expectedRead = decode(format, channel,
                                  srcValues[pixel * format.channels + channel]);
            expectedWrite = transformedValue(
                format, channel, auxValues[pixel * format.channels + channel]);
          }
          const uint32_t written = dstValues[pixel * format.channels + channel];
          if (!(std::fabs(read - expectedRead) <=
                std::fabs(expectedRead) * 1e-6f) ||
              written != expectedWrite) {
            if (errors++ < 10)
              std::cerr << "Mismatch at salt:" << salt << " x:" << x
                        << " y:" << y << " channel:" << channel
                        << " | read: " << read << " expected: " << expectedRead
                        << " | written: 0x" << std::hex << written
                        << " expected: 0x" << expectedWrite << std::dec << "\n";
          }
        }
  }
  sycl::free(fetched, q);
  return errors;
}

// Defined by the test. Returns the number of errors.
size_t runTest(const Options &o);

int main(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--shader-states")
      o.shaderStates = true;
    else if (arg == "--named")
      o.named = true;
    else if (sscanf(argv[i], "%dx%d", &o.width, &o.height) != 2 ||
             o.width < 1 || o.height < 1) {
      std::cerr << "Invalid argument: " << arg << "\n";
      return 1;
    }
  }

  size_t errors = 0;
  try {
    // Required if the test is linked statically with the Level Zero loader
    zeCheck(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
    for (int id = 0; id < 7; ++id)
      for (int channels : {1, 2, 4}) {
        const auto [encoding, bits] = formatEncodings[id];
        if (bits == 10 && channels != 4)
          continue; // rgb10a2 has 4 channels
        o.format = Format{id, encoding, bits, channels};
#ifndef ESIMD_TYPED_IMAGE_LSC
        if (o.format->pixelBytes() < 4)
          continue;
#endif
        for (o.usedChannels = 1; o.usedChannels <= channels; ++o.usedChannels) {
          std::cout << "Type: " << formatNames[id] << " | Size: " << o.width
                    << "x" << o.height << " | Channels: " << channels
                    << " | Used: " << o.usedChannels
                    << (o.shaderStates ? " | Shader states" : "")
                    << (o.named ? " | Named" : "") << std::endl;
          errors += runTest(o);
        }
      }
  } catch (std::exception &e) {
    std::cerr << "Exception: " << e.what() << "\n";
    ++errors;
  }
  if (errors) {
    std::cerr << "FAILURE! " << errors << " errors\n";
    return 1;
  }
  std::cout << "Test passed\n";
  return 0;
}
