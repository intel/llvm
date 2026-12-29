// REQUIRES: aspect-usm_shared_allocations, ocloc, level_zero

// -- Test for linking two SYCLBIN kernel_bundle with the fast_link property,
// -- where one or both object-state SYCLBINs hold only AOT image(s) for the
// -- Intel GPU(s) under test. Native-AOT cross-image linking is only
// -- implemented for Level Zero (see link_object_aot.cpp).

// fast_link builds each AOT image on its own without allowing unresolved
// symbols, so the import cannot be resolved.
// XFAIL: run-mode
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/24202

// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export_aot.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import_aot.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import.syclbin
// RUN: %{build} -o %t.out

// RUN: %{run} %t.out %t.export_aot.syclbin %t.import_aot.syclbin
// RUN: %{run} %t.out %t.export.syclbin %t.import_aot.syclbin
// RUN: %{run} %t.out %t.export_aot.syclbin %t.import.syclbin

#define SYCLBIN_OBJECT_STATE
#define SYCLBIN_USE_FAST_LINK

#include "Inputs/link.hpp"
