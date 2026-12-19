// REQUIRES: system-linux, x86-registered-target, spirv-to-ir-wrapper, sycl-post-link

// Test the SPIR-V extensions enabled for an IGCA target: exactly the extensions
// that the IGCA specification allows at the target and llvm-spirv knows. The
// default extensions used without an IGCA target do not apply. The extensions
// which not every llvm-spirv in use implements yet are optional.

// RUN: %clang_cc1 -triple spir64-unknown-unknown -emit-llvm-bc -o %t.device.bc %s

// The core feature set allows only the extensions every device at the target
// supports.
// RUN: llvm-offload-binary -o %t.igca_20.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_20
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_20.o \
// RUN:   -fembed-offload-object=%t.igca_20.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_20.o 2>&1 | FileCheck %s --check-prefix=IGCA20
// IGCA20: llvm-spirv{{.*}} -spirv-ext=-all,+SPV_EXT_optnone,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_cache_controls,+SPV_INTEL_device_barrier,+SPV_INTEL_fp_fast_math_mode,+SPV_INTEL_fp_max_error,+SPV_INTEL_global_variable_host_access,+SPV_INTEL_kernel_attributes,+SPV_INTEL_long_composites,+SPV_INTEL_maximum_registers,+SPV_INTEL_memory_access_aliasing{{(,\+SPV_INTEL_pause)?}},+SPV_INTEL_predicated_io,+SPV_INTEL_rounded_divide_sqrt,+SPV_INTEL_split_barrier,+SPV_INTEL_subgroup_buffer_prefetch,+SPV_INTEL_subgroups,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_variable_length_array,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_integer_dot_product,+SPV_KHR_linkonce_odr,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_non_semantic_info,+SPV_KHR_shader_clock,+SPV_KHR_subgroup_rotate,+SPV_KHR_uniform_group_instructions --spirv-igca-target={{[^ ]+}} -o

// The compute feature set adds nothing at igca_20: the table has no
// compute-only extensions there. The device-specific extensions of igca_20 are
// not allowed either.
// RUN: llvm-offload-binary -o %t.igca_20c.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_20c
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_20c.o \
// RUN:   -fembed-offload-object=%t.igca_20c.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_20c.o 2>&1 | FileCheck %s --check-prefix=IGCA20

// The "ca" suffix adds the extensions specific to igca_20 devices.
// RUN: llvm-offload-binary -o %t.igca_20ca.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_20ca
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_20ca.o \
// RUN:   -fembed-offload-object=%t.igca_20ca.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_20ca.o 2>&1 | FileCheck %s --check-prefix=IGCA20CA
// IGCA20CA: llvm-spirv{{.*}} -spirv-ext=-all{{(,\+SPV_EXT_bfloat16_arithmetic)?}},+SPV_EXT_optnone,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_INTEL_2d_block_io,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_cache_controls,+SPV_INTEL_device_barrier,+SPV_INTEL_fp_fast_math_mode,+SPV_INTEL_fp_max_error,+SPV_INTEL_global_variable_host_access,+SPV_INTEL_kernel_attributes,+SPV_INTEL_long_composites,+SPV_INTEL_maximum_registers,+SPV_INTEL_memory_access_aliasing{{(,\+SPV_INTEL_pause)?}},+SPV_INTEL_predicated_io,+SPV_INTEL_rounded_divide_sqrt,+SPV_INTEL_split_barrier,+SPV_INTEL_subgroup_bitcast_shuffle,+SPV_INTEL_subgroup_buffer_prefetch,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_INTEL_subgroups,+SPV_INTEL_tensor_float32_conversion,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_variable_length_array,+SPV_KHR_bfloat16,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_integer_dot_product,+SPV_KHR_linkonce_odr,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_non_semantic_info,+SPV_KHR_shader_clock,+SPV_KHR_subgroup_rotate,+SPV_KHR_uniform_group_instructions --spirv-igca-target={{[^ ]+}} -o

// igca_10 lacks the extensions that start at igca_15.
// RUN: llvm-offload-binary -o %t.igca_10r.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_10r
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_10r.o \
// RUN:   -fembed-offload-object=%t.igca_10r.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_10r.o 2>&1 | FileCheck %s --check-prefix=IGCA10 \
// RUN:   --implicit-check-not=SPV_INTEL_rounded_divide_sqrt --implicit-check-not=SPV_KHR_bfloat16 \
// RUN:   --implicit-check-not=SPV_INTEL_2d_block_io --implicit-check-not=SPV_INTEL_tensor_float32_conversion \
// RUN:   --implicit-check-not=SPV_INTEL_subgroup_matrix_multiply_accumulate \
// RUN:   --implicit-check-not=SPV_EXT_shader_atomic_float16_add \
// RUN:   --implicit-check-not=SPV_INTEL_function_pointers --implicit-check-not=SPV_INTEL_joint_matrix
// IGCA10: llvm-spirv{{.*}} -spirv-ext=-all,+SPV_EXT_optnone,{{.*}},+SPV_KHR_uniform_group_instructions --spirv-igca-target={{[^ ]+}} -o

// The "ra" suffix at igca_15 adds the extensions specific to igca_15 devices.
// RUN: llvm-offload-binary -o %t.igca_15ra.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64_gen-unknown-unknown,arch=igca_15ra
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_15ra.o \
// RUN:   -fembed-offload-object=%t.igca_15ra.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_15ra.o 2>&1 | FileCheck %s --check-prefix=IGCA15RA \
// RUN:   --implicit-check-not=SPV_INTEL_2d_block_io
// IGCA15RA: llvm-spirv{{.*}} -spirv-ext=-all,{{.*}},+SPV_INTEL_rounded_divide_sqrt,{{.*}},+SPV_INTEL_subgroup_matrix_multiply_accumulate,{{.*}},+SPV_KHR_bfloat16,{{.*}} --spirv-igca-target={{[^ ]+}} -o

// igca_60 allows the extensions introduced at igca_60.
// RUN: llvm-offload-binary -o %t.igca_60r.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_60r
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_60r.o \
// RUN:   -fembed-offload-object=%t.igca_60r.fat %s
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_60r.o 2>&1 | FileCheck %s --check-prefix=IGCA60
// IGCA60: llvm-spirv{{.*}} -spirv-ext=-all{{(,\+SPV_EXT_bfloat16_arithmetic)?}},+SPV_EXT_float8,+SPV_EXT_ocp_microscaling_types,+SPV_EXT_optnone,+SPV_EXT_shader_atomic_float16_add,+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max,+SPV_INTEL_16bit_atomics,+SPV_INTEL_2d_block_io,+SPV_INTEL_bfloat16_conversion,+SPV_INTEL_cache_controls,+SPV_INTEL_device_barrier,+SPV_INTEL_fp_conversions,+SPV_INTEL_fp_fast_math_mode,+SPV_INTEL_fp_max_error,+SPV_INTEL_global_variable_host_access,+SPV_INTEL_int4,+SPV_INTEL_kernel_attributes,+SPV_INTEL_long_composites,+SPV_INTEL_maximum_registers,+SPV_INTEL_memory_access_aliasing{{(,\+SPV_INTEL_pause)?}},+SPV_INTEL_predicated_io,+SPV_INTEL_rounded_divide_sqrt,+SPV_INTEL_split_barrier,+SPV_INTEL_subgroup_bitcast_shuffle,+SPV_INTEL_subgroup_buffer_prefetch,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_INTEL_subgroups,+SPV_INTEL_tensor_float32_conversion,+SPV_INTEL_unstructured_loop_controls,+SPV_INTEL_variable_length_array,+SPV_KHR_bfloat16,+SPV_KHR_bit_instructions,+SPV_KHR_expect_assume,+SPV_KHR_integer_dot_product,+SPV_KHR_linkonce_odr,+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_non_semantic_info,+SPV_KHR_shader_clock,+SPV_KHR_subgroup_rotate,+SPV_KHR_uniform_group_instructions --spirv-igca-target={{[^ ]+}} -o

// An IGCA target that the IGCA specification does not define is an error,
// rather than a silent fallback to the extensions used without an IGCA target.
// RUN: llvm-offload-binary -o %t.igca_25.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_25
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_25.o \
// RUN:   -fembed-offload-object=%t.igca_25.fat %s
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_25.o 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// UNKNOWN: error: unknown IGCA target 'igca_25'

// So is a class that the IGCA target does not support: igca_20 is compute only.
// RUN: llvm-offload-binary -o %t.igca_20r.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_20r
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_20r.o \
// RUN:   -fembed-offload-object=%t.igca_20r.fat %s
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_20r.o 2>&1 | FileCheck %s --check-prefix=BADCLASS
// BADCLASS: error: unknown IGCA target 'igca_20r'

// So is the "a" suffix at an IGCA target without target-specific features.
// RUN: llvm-offload-binary -o %t.igca_30ra.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_30ra
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_30ra.o \
// RUN:   -fembed-offload-object=%t.igca_30ra.fat %s
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_30ra.o 2>&1 | FileCheck %s --check-prefix=NOSPECIFIC
// NOSPECIFIC: error: unknown IGCA target 'igca_30ra'

// An IGCA target number has a single spelling, without leading zeros.
// RUN: llvm-offload-binary -o %t.igca_020.fat \
// RUN:   --image=file=%t.device.bc,kind=sycl,triple=spir64-unknown-unknown,arch=igca_020
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj -o %t.igca_020.o \
// RUN:   -fembed-offload-object=%t.igca_020.fat %s
// RUN: not clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld \
// RUN:   --dry-run -- -o /dev/null %t.igca_020.o 2>&1 | FileCheck %s --check-prefix=LEADINGZERO
// LEADINGZERO: error: unknown IGCA target 'igca_020'

void foo() {}
