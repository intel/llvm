// REQUIRES: aspect-usm_shared_allocations, ocloc, target-spir

// -- Test for linking two SYCLBIN kernel_bundle with the fast_link property,
// -- where both object-state SYCLBINs hold a JIT (spir64) image and an AOT
// image
// -- for an Intel GPU other than the device under test. fast_link must fall
// -- back to the JIT images: the two are statically linked and TestKernel1 is
// -- created from the linked program. OpenCL does not support urProgramLinkExp,
// -- so the runtime retries with urProgramLink. The order of the linked
// -- programs depends on image addresses (#24219), so it is not checked.
// -- The AOT target is picked at run time, since build-only mode does not know
// -- the device: PVC devices use the BMG SYCLBINs, all others the PVC ones.

// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,intel_gpu_pvc -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export_pvc.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,intel_gpu_pvc -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import_pvc.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,intel_gpu_bmg_g21 -fsycl-allow-device-image-dependencies %S/Inputs/exporting_function.cpp -o %t.export_bmg.syclbin
// RUN: %clangxx --offload-new-driver -fsyclbin=object -fsycl-targets=spir64,intel_gpu_bmg_g21 -fsycl-allow-device-image-dependencies %S/Inputs/importing_kernel.cpp -o %t.import_bmg.syclbin
// RUN: %{build} -o %t.out

// RUN: %if arch-intel_gpu_pvc || arch-intel_gpu_pvc_vg %{ env SYCL_UR_TRACE=2 %{run} %t.out %t.export_bmg.syclbin %t.import_bmg.syclbin | FileCheck %s %} %else %{ env SYCL_UR_TRACE=2 %{run} %t.out %t.export_pvc.syclbin %t.import_pvc.syclbin | FileCheck %s %}

// UR handles are printed as 0x-prefixed lowercase hex on Linux and as
// unprefixed uppercase hex on Windows; (0x)?[0-9a-fA-F]+ matches either.

// CHECK: <--- urProgramLink{{(Exp)?}}({{.*}}.count = 2, .phPrograms = {{(0x)?[0-9a-fA-F]+ [{](0x)?[0-9a-fA-F]+, (0x)?[0-9a-fA-F]+[}]}}, {{.*}}.phProgram = {{(0x)?[0-9a-fA-F]+}} ([[LINKED:(0x)?[0-9a-fA-F]+]])) -> UR_RESULT_SUCCESS;
// CHECK: <--- urKernelCreate(.hProgram = [[LINKED]], {{.*}}(__sycl_kernel_TestKernel1)

#define SYCLBIN_OBJECT_STATE
#define SYCLBIN_USE_FAST_LINK

#include "Inputs/link.hpp"
