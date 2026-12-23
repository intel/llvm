// REQUIRES: x86-registered-target

/// Check the SPIR-V extensions that the driver enables for an IGCA target when
/// it generates SPIR-V itself: exactly the extensions that the IGCA
/// specification allows at the target and the SPIR-V producer implements. The
/// default extensions used without an IGCA target do not apply. The
/// clang-linker-wrapper side is tested under OffloadTools/clang-linker-wrapper.

/// llvm-spirv: the core feature set allows only the extensions that every
/// device at the target supports. The extensions that not every llvm-spirv in
/// use implements yet are optional.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=igca_20 \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TRANS-IGCA20
// TRANS-IGCA20: llvm-spirv{{.*}} "-spirv-ext=-all,+SPV_EXT_optnone,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_cache_controls,+SPV_INTEL_device_barrier,+SPV_INTEL_fp_fast_math_mode,+SPV_INTEL_fp_max_error,+SPV_INTEL_global_variable_host_access,+SPV_INTEL_kernel_attributes,+SPV_INTEL_long_composites,+SPV_INTEL_maximum_registers,+SPV_INTEL_memory_access_aliasing{{(,\+SPV_INTEL_pause)?}},+SPV_INTEL_predicated_io,+SPV_INTEL_rounded_divide_sqrt,+SPV_INTEL_split_barrier,+SPV_INTEL_subgroup_buffer_prefetch,+SPV_INTEL_subgroups,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_variable_length_array,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_integer_dot_product,+SPV_KHR_linkonce_odr,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_non_semantic_info,+SPV_KHR_shader_clock,+SPV_KHR_subgroup_rotate,+SPV_KHR_uniform_group_instructions"
// TRANS-IGCA20-SAME: "--spirv-igca-target=igca_20"

/// llvm-spirv: the "ca" suffix adds the extensions specific to igca_20 devices.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=igca_20ca \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TRANS-IGCA20CA
// TRANS-IGCA20CA: llvm-spirv{{.*}} "-spirv-ext=-all,{{.*}}+SPV_INTEL_2d_block_io,{{.*}},+SPV_KHR_bfloat16,{{.*}}" "--spirv-igca-target=igca_20ca"

/// SPIR-V backend: it enables no extension by default and cannot disable one,
/// so the list has no "-all". The extensions that the backend does not
/// implement, e.g. SPV_INTEL_pause, are left out, and so are the default ones
/// that the target does not allow, e.g. SPV_INTEL_function_pointers.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=igca_20 \
// RUN:   -fsycl-use-spirv-backend-for-spirv-gen \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-IGCA20
// BE-IGCA20: llc{{.*}} "--translator-compatibility-mode" "-spirv-ext=+SPV_EXT_optnone,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_cache_controls,+SPV_INTEL_device_barrier,+SPV_INTEL_fp_max_error,+SPV_INTEL_global_variable_host_access,+SPV_INTEL_kernel_attributes,+SPV_INTEL_long_composites,+SPV_INTEL_memory_access_aliasing,+SPV_INTEL_predicated_io,+SPV_INTEL_rounded_divide_sqrt,+SPV_INTEL_split_barrier,+SPV_INTEL_subgroups,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_variable_length_array,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_integer_dot_product,+SPV_KHR_linkonce_odr,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_non_semantic_info,+SPV_KHR_shader_clock,+SPV_KHR_subgroup_rotate,+SPV_KHR_uniform_group_instructions"

/// SPIR-V backend: igca_60 allows the extensions introduced at igca_60, except
/// the ones that the backend does not implement, e.g. SPV_EXT_float8.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=igca_60r \
// RUN:   -fsycl-use-spirv-backend-for-spirv-gen \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-IGCA60 \
// RUN:     --implicit-check-not=SPV_EXT_float8 --implicit-check-not=SPV_INTEL_pause
// BE-IGCA60: llc{{.*}} "-spirv-ext=+SPV_EXT_bfloat16_arithmetic,{{.*}},+SPV_EXT_shader_atomic_float16_add,{{.*}},+SPV_INTEL_16bit_atomics,+SPV_INTEL_2d_block_io,{{.*}},+SPV_INTEL_int4,{{.*}},+SPV_KHR_bfloat16,{{.*}}"

/// SPIR-V backend: llc accepts the extensions that the driver enables for an
/// IGCA target. Every extension of the IGCA grammar is enabled at igca_60r or
/// igca_20ca, so a new extension that the backend does not implement fails
/// here and has to be added to SPIRVBackendUnknownIGCAExtensions in
/// clang/lib/Driver/ToolChains/Clang.cpp.
// RUN: %if spirv-registered-target %{ \
// RUN:   %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:     -fsycl -fsycl-targets=spir64 --offload-arch=igca_60r \
// RUN:     -fsycl-use-spirv-backend-for-spirv-gen \
// RUN:     -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | sed -n 's/.*"\(-spirv-ext=[^"]*\)".*/\1/p' > %t.igca_60r.rsp %}
// RUN: %if spirv-registered-target %{ \
// RUN:   FileCheck %s --check-prefix=RSP --input-file=%t.igca_60r.rsp %}
// RUN: %if spirv-registered-target %{ \
// RUN:   llc -mtriple=spirv64v1.6-unknown-unknown -filetype=obj -o /dev/null \
// RUN:     @%t.igca_60r.rsp < /dev/null %}
// RUN: %if spirv-registered-target %{ \
// RUN:   %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:     -fsycl -fsycl-targets=spir64 --offload-arch=igca_20ca \
// RUN:     -fsycl-use-spirv-backend-for-spirv-gen \
// RUN:     -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | sed -n 's/.*"\(-spirv-ext=[^"]*\)".*/\1/p' > %t.igca_20ca.rsp %}
// RUN: %if spirv-registered-target %{ \
// RUN:   FileCheck %s --check-prefix=RSP --input-file=%t.igca_20ca.rsp %}
// RUN: %if spirv-registered-target %{ \
// RUN:   llc -mtriple=spirv64v1.6-unknown-unknown -filetype=obj -o /dev/null \
// RUN:     @%t.igca_20ca.rsp < /dev/null %}

/// SPIR-V backend: the extensions that the driver leaves out are still unknown
/// to llc. Once the backend implements one, remove it from
/// SPIRVBackendUnknownIGCAExtensions and from here.
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_EXT_float8 < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_EXT_ocp_microscaling_types < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_fp_conversions < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_fp_fast_math_mode < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_maximum_registers < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_pause < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_subgroup_bitcast_shuffle < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RUN: %if spirv-registered-target %{ \
// RUN:   not llc -mtriple=spirv64v1.6-unknown-unknown -o /dev/null \
// RUN:     --spirv-ext=+SPV_INTEL_subgroup_buffer_prefetch < /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-UNKNOWN %}
// RSP: -spirv-ext=+SPV_
// BE-UNKNOWN: Unknown SPIR-V extension

/// Without an IGCA target, the default extensions apply.
// RUN: %clangxx -### --offload-new-driver -ccc-install-dir %S/Inputs/SYCL/bin \
// RUN:   -fsycl -fsycl-targets=spir64 --offload-arch=pvc \
// RUN:   -fsycl-use-spirv-backend-for-spirv-gen \
// RUN:   -fsycl-device-only -fsycl-device-obj=spirv -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=BE-DEFAULT
// BE-DEFAULT: llc{{.*}} "-spirv-ext=+SPV_EXT_relaxed_printf_string_address_space,{{.*}}+SPV_INTEL_function_pointers

void foo() {}
