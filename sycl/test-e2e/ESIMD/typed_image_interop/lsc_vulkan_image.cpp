// The LSC typed-surface "quad" messages are supported on Xe2 and later.
// REQUIRES: aspect-ext_intel_legacy_image
// UNSUPPORTED: gpu-intel-gen12 || gpu-intel-dg2
// UNSUPPORTED-INTENDED: The LSC typed-surface messages require Xe2 or later.
// REQUIRES: windows, vulkan, level_zero, level_zero_dev_kit

// RUN: %{build} %level_zero_options %link-vulkan -o %t.out

// Checks lsc_gather_rgba_typed and lsc_scatter_rgba_typed on Vulkan images
// imported with Level Zero and made into SYCL images with make_image, in every
// format with every number of channels used (see typed_image_interop.hpp).

// RUN: %{run} %t.out 97x61
// RUN: %{run} %t.out 1x1
// RUN: %{run} %t.out 1920x1080

#define ESIMD_TYPED_IMAGE_LSC
#include "vulkan_image.hpp"
