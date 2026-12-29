// The gather4.typed/scatter4.typed messages exist only before Xe2.
// REQUIRES: aspect-ext_intel_legacy_image
// REQUIRES: gpu-intel-gen12 || gpu-intel-dg2
// REQUIRES: windows, vulkan, level_zero, level_zero_dev_kit

// Wrong values are written: the test hits the IGC bug of GSD-14626 on purpose.
// XFAIL: windows && run-mode && (gpu-intel-dg2 || gpu-intel-gen12)
// XFAIL-TRACKER: GSD-14626

// RUN: %{build} %level_zero_options %link-vulkan -o %t.out

// Checks gather_rgba_typed and scatter_rgba_typed on Vulkan images imported
// with Level Zero and made into SYCL images with make_image, in every format of
// at least 4 bytes per pixel with every number of channels used (see
// typed_image_interop.hpp).

// RUN: %{run} %t.out 97x61
// RUN: %{run} %t.out 1x1
// RUN: %{run} %t.out 1920x1080

#define TRIGGER_BUG_GSD_14626
#include "vulkan_image.hpp"
