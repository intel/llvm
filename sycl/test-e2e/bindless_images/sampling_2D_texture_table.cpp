// REQUIRES: aspect-ext_oneapi_bindless_images

// Crashes on DG2 on Linux.
// XFAIL: linux && run-mode && gpu-intel-dg2
// XFAIL-TRACKER: GSD-14581

// RUN: %{build} -D_CRT_SECURE_NO_WARNINGS=1 -o %t.out
// RUN: %{run} %t.out 97x61
// RUN: %{run} %t.out 1x1
// RUN: %{run} %t.out 1920x1080
// RUN: %{run} %t.out 8191x3
// RUN: %{run} %t.out 5x4099

// Samples 2D images of unorm_int8, unorm_int16, fp16 and fp32 with 1 and 4
// channels, with normalized coordinates and every address and filter mode:
// - The images are allocated with alloc_image_mem from a descriptor of a 3D
//   range with a depth of 0, and copied to from tightly packed rows.
// - Each image has a sampled handle per sampler. A kernel constructs the
//   handles from raw handles in device memory and samples them in a noinline
//   function: 1 channel as float (also fp16), 4 channels as a user-defined
//   type with a sycl::vec<float, 4> hint. Neighboring work-items sample
//   different handles.
// - The images are overwritten while the handles exist, with a descriptor set
//   field by field, and sampled again, neighboring work-items sampling the same
//   handle.
// - The image memory is overwritten and freed through handles rebuilt from raw
//   handles, and so are the sampled handles destroyed.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/bindless_images.hpp>
#include <sycl/half_type.hpp>
#include <sycl/usm.hpp>
#include <sycl/vector.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace syclexp = sycl::ext::oneapi::experimental;
using sycl::addressing_mode;
using sycl::filtering_mode;
using sycl::image_channel_type;

struct alignas(16) MyFloat4 {
  float v[4];
};

struct Entry { // of the table in device memory
  uint64_t handle;
  int channels;
};

// 1 channel is returned as (f, 0, 0, 0)
__attribute__((noinline)) MyFloat4 sample(const Entry &e, sycl::float2 uv) {
  syclexp::sampled_image_handle img(
      (syclexp::sampled_image_handle::raw_image_handle_type)e.handle);
  if (e.channels == 1)
    return {syclexp::sample_image<float>(img, uv), 0, 0, 0};
  return syclexp::sample_image<MyFloat4, sycl::vec<float, 4>>(img, uv);
}

struct Format {
  const char *name;
  image_channel_type type;
  int bytes;
  float tolerance, relTolerance; // of a value read, for rounding to the format
};
static const Format formats[] = {
    {"unorm_int8", image_channel_type::unorm_int8, 1, 1 / 255.f, 0},
    {"unorm_int16", image_channel_type::unorm_int16, 2, 2 / 65535.f, 0},
    {"fp16", image_channel_type::fp16, 2, 0x1p-14f, 0x1p-10f},
    {"fp32", image_channel_type::fp32, 4, 0x1p-24f, 0x1p-18f}};
static const addressing_mode modes[] = {
    addressing_mode::repeat, addressing_mode::clamp_to_edge,
    addressing_mode::clamp, addressing_mode::mirrored_repeat};
static const char *modeNames[] = {"repeat", "clamp_to_edge", "clamp",
                                  "mirrored_repeat"};
static const filtering_mode filters[] = {filtering_mode::nearest,
                                         filtering_mode::linear};
static const char *filterNames[] = {"nearest", "linear"};

struct Image {
  const Format *format;
  int channels;
  std::vector<unsigned char> bytes; // tightly packed rows
  std::vector<float> texels;
  syclexp::image_mem_handle::raw_handle_type mem; // rebuilt into handles
};

struct Handle {
  int image, mode, filter;
};

static size_t W, H;

static void fill(Image &img, std::mt19937 &rng) {
  const size_t n = W * H * img.channels, b = img.format->bytes;
  img.bytes.resize(n * b);
  img.texels.resize(n);
  std::uniform_real_distribution<float> wide(/*a=*/-4.f,
                                             /*b=*/16.f); // also out of [0, 1]
  for (size_t i = 0; i < n; ++i) {
    unsigned char *p = &img.bytes[i * b];
    float &t = img.texels[i];
    if (img.format->type == image_channel_type::unorm_int8) {
      *p = rng();
      t = *p / 255.f;
    } else if (img.format->type == image_channel_type::unorm_int16) {
      uint16_t v = rng();
      std::memcpy(p, &v, /*count=*/2);
      t = v / 65535.f;
    } else if (img.format->type == image_channel_type::fp16) {
      sycl::half v = wide(rng);
      std::memcpy(p, &v, /*count=*/2);
      t = v;
    } else {
      t = wide(rng);
      std::memcpy(p, &t, /*count=*/4);
    }
  }
}

// Texel at index (i, j) of the unbounded image, which is the same as with the
// formulas of the OpenCL C specification
static float texel(const Image &img, addressing_mode m, long i, long j, int c) {
  auto wrap = [m](long i, long n) {
    if (m == addressing_mode::repeat)
      return (i % n + n) % n;
    if (m == addressing_mode::mirrored_repeat) {
      i = (i % (2 * n) + 2 * n) % (2 * n);
      return i < n ? i : 2 * n - 1 - i;
    }
    if (m == addressing_mode::clamp_to_edge)
      return std::clamp(i, /*lo=*/0L, /*hi=*/n - 1);
    return i < 0 || i >= n ? -1 : i; // clamp: -1 for the border color
  };
  i = wrap(i, W);
  j = wrap(j, H);
  return i < 0 || j < 0 ? 0.f : img.texels[(j * W + i) * img.channels + c];
}

// Expected channel c at (u, v), and the error allowed
static float expected(const Image &img, const Handle &h, float u, float v,
                      int c, float &tolerance) {
  const addressing_mode m = modes[h.mode];
  double x = double(u) * W, y = double(v) * H;
  float value, spread = 0;
  if (filters[h.filter] == filtering_mode::nearest) {
    value = texel(img, m, std::floor(x), std::floor(y), c);
  } else {
    x -= 0.5f;
    y -= 0.5f;
    const long i = std::floor(x), j = std::floor(y);
    const float a = float(x - i), b = float(y - j);
    const float t[4] = {texel(img, m, i, j, c), texel(img, m, i + 1, j, c),
                        texel(img, m, i, j + 1, c),
                        texel(img, m, i + 1, j + 1, c)};
    value = (1 - a) * (1 - b) * t[0] + a * (1 - b) * t[1] + (1 - a) * b * t[2] +
            a * b * t[3];
    spread = *std::max_element(t, t + 4) - *std::min_element(t, t + 4);
  }
  // Linear filtering weights may have only 8 fractional bits, as on CUDA.
  // Twice that is allowed, of the spread of the texels blended.
  tolerance = spread / 128 + img.format->tolerance +
              std::fabs(value) * img.format->relTolerance;
  return value;
}

// Normalized coordinate in [-1.5, 2.5), to wrap or clamp on both sides. For
// nearest filtering, at least 0.2 texels away from the texel edges, where
// either texel may be picked.
static float coord(size_t n, bool nearest, std::mt19937 &rng) {
  std::uniform_real_distribution<float> unit(/*a=*/0.f, /*b=*/1.f);
  const float s = -1.5f + 4 * unit(rng);
  return nearest ? (std::floor(s * n) + 0.2f + 0.6f * unit(rng)) / n : s;
}

int main(int argc, char **argv) {
  if (argc < 2 || sscanf(argv[1], "%zux%zu", &W, &H) != 2)
    return 1;
  sycl::queue q;
  const sycl::device dev = q.get_device();
  if (W > dev.get_info<sycl::info::device::image2d_max_width>() ||
      H > dev.get_info<sycl::info::device::image2d_max_height>()) {
    puts("Skipped: larger than the maximum 2D image size");
    return 0;
  }

  std::mt19937 rng(W * 7919 + H);
  std::vector<Image> images;
  std::vector<Handle> handles;
  std::vector<Entry> entries;
  for (const Format &f : formats)
    for (int channels : {1, 4}) {
      Image &img = images.emplace_back(Image{&f, channels, {}, {}, {}});
      fill(img, rng);
      syclexp::image_descriptor desc({W, H, 0}, channels, f.type);
      const syclexp::image_mem_handle mem = syclexp::alloc_image_mem(desc, q);
      if (!mem.raw_handle)
        return 1;
      img.mem = mem.raw_handle;
      q.ext_oneapi_copy(img.bytes.data(), mem, desc);
      q.wait_and_throw();
      for (int m = 0; m < 4; ++m)
        for (int fi = 0; fi < 2; ++fi) {
          syclexp::bindless_image_sampler sampler(
              modes[m], sycl::coordinate_normalization_mode::normalized,
              filters[fi]);
          handles.push_back({int(images.size()) - 1, m, fi});
          entries.push_back(
              {(uint64_t)syclexp::create_image(mem, sampler, desc, q)
                   .raw_handle,
               channels});
        }
    }

  constexpr size_t S = 512; // samples per handle
  const size_t numHandles = entries.size(), n = numHandles * S;
  Entry *table = sycl::malloc_device<Entry>(numHandles, q);
  q.copy(entries.data(), table, numHandles).wait();
  std::vector<sycl::float2> uv(n);
  std::vector<MyFloat4> out(n);
  for (size_t k = 0; k < n; ++k) {
    const bool nearest = handles[k / S].filter == 0;
    uv[k] = {coord(W, nearest, rng), coord(H, nearest, rng)};
  }
  sycl::float2 *devUv = sycl::malloc_device<sycl::float2>(n, q);
  MyFloat4 *devOut = sycl::malloc_device<MyFloat4>(n, q);
  q.copy(uv.data(), devUv, n).wait();

  // If interleaved, neighboring work-items sample different handles
  auto check = [&](bool interleaved, const char *pass) {
    q.parallel_for(n, [=](sycl::id<1> id) {
       const size_t k =
           interleaved ? id[0] % numHandles * S + id[0] / numHandles : id[0];
       devOut[k] = sample(table[k / S], devUv[k]);
     }).wait_and_throw();
    q.copy(devOut, out.data(), n).wait();
    size_t errors = 0;
    for (size_t k = 0; k < n; ++k) {
      const Handle &h = handles[k / S];
      const Image &img = images[h.image];
      for (int c = 0; c < img.channels; ++c) {
        float tolerance;
        const float e = expected(img, h, uv[k].x(), uv[k].y(), c, tolerance);
        const float got = out[k].v[c];
        if (!(std::fabs(got - e) <= tolerance) && errors++ < 10)
          printf("%s: %s x%d %s %s (%a, %a) channel %d: expected %.9g "
                 "(+-%.3g), got %.9g\n",
                 pass, img.format->name, img.channels, modeNames[h.mode],
                 filterNames[h.filter], uv[k].x(), uv[k].y(), c, e, tolerance,
                 got);
      }
    }
    if (errors)
      printf("%s: %zu errors\n", pass, errors);
    return errors == 0;
  };
  bool ok = check(/*interleaved=*/true, "interleaved");

  for (Image &img : images) {
    fill(img, rng);
    syclexp::image_descriptor desc;
    desc.width = W;
    desc.height = H;
    desc.num_channels = img.channels;
    desc.channel_type = img.format->type;
    desc.verify();
    q.ext_oneapi_copy(img.bytes.data(), syclexp::image_mem_handle{img.mem},
                      desc);
  }
  q.wait_and_throw();
  ok &= check(/*interleaved=*/false, "overwritten");

  for (const Entry &e : entries) {
    syclexp::sampled_image_handle handle(
        (syclexp::sampled_image_handle::raw_image_handle_type)e.handle);
    syclexp::destroy_image_handle(handle, q);
  }
  for (const Image &img : images)
    syclexp::free_image_mem(syclexp::image_mem_handle{img.mem},
                            syclexp::image_type::standard, q);
  sycl::free(table, q);
  sycl::free(devUv, q);
  sycl::free(devOut, q);
  puts(ok ? "Test passed" : "Test failed");
  return !ok;
}
