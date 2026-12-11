// The LSC typed-surface "quad" messages are supported on Xe2 and later.
// REQUIRES: aspect-ext_intel_legacy_image
// REQUIRES: aspect-ext_intel_device_info_luid
// UNSUPPORTED: gpu-intel-gen12 || gpu-intel-dg2
// UNSUPPORTED-INTENDED: The LSC typed-surface messages require Xe2 or later.
// REQUIRES: windows, level_zero, level_zero_dev_kit

// Memory import by name is not implemented in the L0 driver yet.
// UNSUPPORTED: windows
// UNSUPPORTED-TRACKER: GSD-13599

// RUN: %{build} %level_zero_options %link-directx -o %t.exe
// RUN: %{run} %t.exe --named 97x61

// Same as lsc_d3d12_texture.cpp, with the textures imported by name.

#define ESIMD_TYPED_IMAGE_LSC
#include "d3d12_texture.hpp"
