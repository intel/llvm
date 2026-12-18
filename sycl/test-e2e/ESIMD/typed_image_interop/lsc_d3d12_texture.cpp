// The LSC typed-surface "quad" messages are supported on Xe2 and later.
// REQUIRES: aspect-ext_intel_legacy_image
// REQUIRES: aspect-ext_intel_device_info_luid
// REQUIRES: arch-intel_gpu_bmg_g21 || arch-intel_gpu_bmg_g31 || arch-intel_gpu_lnl_m || arch-intel_gpu_ptl_u || arch-intel_gpu_ptl_h || arch-intel_gpu_wcl || arch-intel_gpu_nvl_u || arch-intel_gpu_nvl_s || arch-intel_gpu_nvl_p || arch-intel_gpu_cri
// REQUIRES: windows, level_zero, level_zero_dev_kit

// RUN: %{build} %level_zero_options %link-directx -o %t.exe

// Checks lsc_gather_rgba_typed and lsc_scatter_rgba_typed on D3D12 textures
// imported with Level Zero and made into SYCL images with make_image, in every
// format with every number of channels used (see typed_image_interop.hpp).
// 97x61 and 1x1 are too small to be compressed, and 1366 isn't a multiple of
// the tile width.

// RUN: %{run} %t.exe 97x61
// RUN: %{run} %t.exe --shader-states 1x1
// RUN: %{run} %t.exe 1366x768
// RUN: %{run} %t.exe --shader-states 1920x1080

#define ESIMD_TYPED_IMAGE_LSC
#include "d3d12_texture.hpp"
