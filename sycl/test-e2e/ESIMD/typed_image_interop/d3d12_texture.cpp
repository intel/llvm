// The gather4.typed/scatter4.typed messages exist only before Xe2.
// REQUIRES: aspect-ext_intel_legacy_image
// REQUIRES: gpu-intel-gen12 || gpu-intel-dg2
// REQUIRES: windows, level_zero, level_zero_dev_kit
// RUN: %{build} %level_zero_options %link-directx -o %t.exe

// Checks gather_rgba_typed and scatter_rgba_typed on D3D12 textures imported
// with Level Zero and made into SYCL images with make_image, in every format
// with every number of channels used (see typed_image_interop.hpp). 97x61 and
// 1x1 are too small to be compressed, and 1366 isn't a multiple of the tile
// width.

// RUN: %{run} %t.exe 97x61
// RUN: %{run} %t.exe --shader-states 1x1
// RUN: %{run} %t.exe 1366x768
// RUN: %{run} %t.exe --shader-states 1920x1080

#include "d3d12_texture.hpp"
