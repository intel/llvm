// REQUIRES: aspect-ext_oneapi_bindless_images
// REQUIRES: aspect-ext_oneapi_external_memory_import
// REQUIRES: aspect-ext_oneapi_external_semaphore_import
// REQUIRES: aspect-ext_intel_device_info_luid
// REQUIRES: windows

// UNSUPPORTED: gpu-nvidia-compute-only
// UNSUPPORTED-INTENDED: DX interop needs a DXGI adapter for the SYCL device.

// RUN: %{build} %link-directx -o %t.out
// RUN: %{run} %t.out

#define TEST_SEMAPHORE_IMPORT
#include "read_write_unsampled.cpp"
#include <sycl/half_type.hpp>
