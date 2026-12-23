// REQUIRES: aspect-usm_shared_allocations, ocloc, level_zero

// -- Test for linking two SYCLBIN kernel_bundle with the fast_link property,
// -- where one or both object-state SYCLBINs hold AOT image(s) for the Intel
// -- GPU(s) under test, either alone or next to a JIT (spir64) image.
// Native-AOT
// -- cross-image linking is only implemented for Level Zero (see
// -- link_object_aot.cpp). When both SYCLBINs hold a JIT and an AOT image,
// -- fast_link must use the AOT images: each is built from its native binary
// -- with unresolved symbols allowed, the two are dynamically linked, and
// -- TestKernel1 is created from the importing program. The exporting bundle is
// -- passed to link first, so its program is created first.

// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export_aot.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import_aot.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export_mixed.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,%{gpu_aot_target} -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import_mixed.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import.syclbin
// RUN: %{build} -o %t.out

// RUN: %{run} %t.out %t.export_aot.syclbin %t.import_aot.syclbin
// RUN: %{run} %t.out %t.export.syclbin %t.import_aot.syclbin
// RUN: %{run} %t.out %t.export_aot.syclbin %t.import.syclbin
// RUN: %{run} %t.out %t.export.syclbin %t.import_mixed.syclbin
// RUN: %{run} %t.out %t.export_mixed.syclbin %t.import.syclbin
// RUN: env SYCL_UR_TRACE=2 %{run} %t.out %t.export_mixed.syclbin %t.import_mixed.syclbin | FileCheck %s

// UR handles are printed as 0x-prefixed lowercase hex on Linux and as
// unprefixed uppercase hex on Windows; (0x)?[0-9a-fA-F]+ matches either.

// CHECK: <--- urProgramCreateWithBinary({{.*}}.phProgram = {{(0x)?[0-9a-fA-F]+}} ([[EXPORT:(0x)?[0-9a-fA-F]+]])
// CHECK: <--- urProgramBuildExp(.hProgram = [[EXPORT]], {{.*}}.flags = UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS,
// CHECK: <--- urProgramCreateWithBinary({{.*}}.phProgram = {{(0x)?[0-9a-fA-F]+}} ([[IMPORT:(0x)?[0-9a-fA-F]+]])
// CHECK: <--- urProgramBuildExp(.hProgram = [[IMPORT]], {{.*}}.flags = UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS,
// CHECK: <--- urProgramDynamicLinkExp({{.*}}.count = 2, .phPrograms = {{(0x)?[0-9a-fA-F]+}} {[[EXPORT]], [[IMPORT]]})
// CHECK: <--- urKernelCreate(.hProgram = [[IMPORT]], {{.*}}(__sycl_kernel_TestKernel1)

#define SYCLBIN_OBJECT_STATE
#define SYCLBIN_USE_FAST_LINK

#include "Inputs/link.hpp"
