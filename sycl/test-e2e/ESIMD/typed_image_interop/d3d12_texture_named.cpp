// The gather4.typed/scatter4.typed messages exist only before Xe2.
// REQUIRES: aspect-ext_intel_legacy_image
// REQUIRES: aspect-ext_intel_device_info_luid
// REQUIRES: gpu-intel-gen12 || gpu-intel-dg2
// REQUIRES: windows, level_zero, level_zero_dev_kit

// Memory import by name is not implemented in the L0 driver yet.
// UNSUPPORTED: windows
// UNSUPPORTED-TRACKER: GSD-13599

// RUN: %{build} %level_zero_options %link-directx -o %t.exe
// RUN: %{run} %t.exe --named 97x61

// Same as d3d12_texture.cpp, with the textures imported by name.

#include "d3d12_texture.hpp"
