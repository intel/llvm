/*
 *
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM
 * Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * @file ur_print.hpp
 * @version v0.12-r0
 *
 */
#ifndef UR_PRINT_HPP
#define UR_PRINT_HPP 1

#include "unified-runtime/ur_api.h"
#include <bitset>
#include <ostream>

namespace ur::details {
template <typename T> struct is_handle : std::false_type {};
template <> struct is_handle<ur_loader_config_handle_t> : std::true_type {};
template <> struct is_handle<ur_adapter_handle_t> : std::true_type {};
template <> struct is_handle<ur_platform_handle_t> : std::true_type {};
template <> struct is_handle<ur_device_handle_t> : std::true_type {};
template <> struct is_handle<ur_context_handle_t> : std::true_type {};
template <> struct is_handle<ur_event_handle_t> : std::true_type {};
template <> struct is_handle<ur_program_handle_t> : std::true_type {};
template <> struct is_handle<ur_kernel_handle_t> : std::true_type {};
template <> struct is_handle<ur_queue_handle_t> : std::true_type {};
template <> struct is_handle<ur_sampler_handle_t> : std::true_type {};
template <> struct is_handle<ur_mem_handle_t> : std::true_type {};
template <> struct is_handle<ur_physical_mem_handle_t> : std::true_type {};
template <> struct is_handle<ur_usm_pool_handle_t> : std::true_type {};
template <> struct is_handle<ur_exp_external_mem_handle_t> : std::true_type {};
template <>
struct is_handle<ur_exp_external_semaphore_handle_t> : std::true_type {};
template <> struct is_handle<ur_exp_win32_handle_t> : std::true_type {};
template <>
struct is_handle<ur_exp_command_buffer_handle_t> : std::true_type {};
template <>
struct is_handle<ur_exp_command_buffer_command_handle_t> : std::true_type {};
template <> struct is_handle<ur_exp_graph_handle_t> : std::true_type {};
template <>
struct is_handle<ur_exp_executable_graph_handle_t> : std::true_type {};
template <typename T> inline constexpr bool is_handle_v = is_handle<T>::value;
template <typename T>
inline ur_result_t printPtr(std::ostream &os, const T *ptr);
template <typename T>
inline ur_result_t printFlag(std::ostream &os, uint32_t flag);
template <typename T>
inline ur_result_t printTagged(std::ostream &os, const void *ptr, T value,
                               size_t size);
template <size_t size, typename T>
inline ur_result_t printArray(std::ostream &os, const T *ptr);

inline ur_result_t printStruct(std::ostream &os, const void *ptr);

template <>
inline ur_result_t printFlag<ur_device_init_flag_t>(std::ostream &os,
                                                    uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_loader_config_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_adapter_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_platform_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_device_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_device_affinity_domain_flag_t>(std::ostream &os,
                                                               uint32_t flag);

inline ur_result_t printUnion(std::ostream &os,
                              const union ur_device_partition_value_t params,
                              const enum ur_device_partition_t tag);

template <>
inline ur_result_t printFlag<ur_device_fp_capability_flag_t>(std::ostream &os,
                                                             uint32_t flag);

template <>
inline ur_result_t printFlag<ur_device_exec_capability_flag_t>(std::ostream &os,
                                                               uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_memory_order_capability_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_memory_scope_capability_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_device_usm_access_capability_flag_t>(std::ostream &os,
                                                  uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_device_throttle_reasons_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t printFlag<ur_device_igca_feature_flag_t>(std::ostream &os,
                                                            uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_kernel_launch_properties_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t printFlag<ur_context_flag_t>(std::ostream &os,
                                                uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_context_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_mem_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_mem_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_image_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_sampler_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_usm_host_mem_flag_t>(std::ostream &os,
                                                     uint32_t flag);

template <>
inline ur_result_t printFlag<ur_usm_device_mem_flag_t>(std::ostream &os,
                                                       uint32_t flag);

template <>
inline ur_result_t printFlag<ur_usm_pool_flag_t>(std::ostream &os,
                                                 uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_usm_alloc_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_usm_advice_flag_t>(std::ostream &os,
                                                   uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_usm_pool_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_virtual_mem_granularity_info_t value,
                               size_t size);

template <>
inline ur_result_t printFlag<ur_virtual_mem_access_flag_t>(std::ostream &os,
                                                           uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_virtual_mem_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_physical_mem_flag_t>(std::ostream &os,
                                                     uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_physical_mem_info_t value, size_t size);

inline ur_result_t printUnion(std::ostream &os,
                              const union ur_program_metadata_value_t params,
                              const enum ur_program_metadata_type_t tag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_program_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_program_build_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_queue_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_queue_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_event_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_profiling_info_t value, size_t size);

template <>
inline ur_result_t printFlag<ur_kernel_launch_flag_t>(std::ostream &os,
                                                      uint32_t flag);

template <>
inline ur_result_t printFlag<ur_map_flag_t>(std::ostream &os, uint32_t flag);

template <>
inline ur_result_t printFlag<ur_usm_migration_flag_t>(std::ostream &os,
                                                      uint32_t flag);

inline ur_result_t printUnion(std::ostream &os,
                              const union ur_exp_kernel_arg_value_t params,
                              const enum ur_exp_kernel_arg_type_t tag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_group_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_sub_group_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_exec_info_t value, size_t size);

template <>
inline ur_result_t
printFlag<ur_exp_device_2d_block_array_capability_flag_t>(std::ostream &os,
                                                          uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_async_usm_alloc_flag_t>(std::ostream &os,
                                                            uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_image_copy_flag_t>(std::ostream &os,
                                                       uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_program_flag_t>(std::ostream &os,
                                                    uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_exp_address_range_export_type_flag_t>(std::ostream &os,
                                                   uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_exp_address_range_handle_flag_t>(std::ostream &os, uint32_t flag);

inline ur_result_t
printUnion(std::ostream &os,
           const union ur_exp_address_range_handle_value_t params,
           const enum ur_exp_address_range_export_type_t tag);

template <>
inline ur_result_t
printFlag<ur_exp_usm_host_alloc_register_flag_t>(std::ostream &os,
                                                 uint32_t flag);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_peer_info_t value, size_t size);

template <>
inline ur_result_t
printFlag<ur_device_command_buffer_update_capability_flag_t>(std::ostream &os,
                                                             uint32_t flag);
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_command_buffer_info_t value, size_t size);

template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_command_buffer_command_info_t value,
                               size_t size);

template <>
inline ur_result_t printFlag<ur_exp_host_task_flag_t>(std::ostream &os,
                                                      uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_enqueue_ext_flag_t>(std::ostream &os,
                                                        uint32_t flag);

template <>
inline ur_result_t
printFlag<ur_exp_enqueue_native_command_flag_t>(std::ostream &os,
                                                uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_event_flag_t>(std::ostream &os,
                                                  uint32_t flag);

template <>
inline ur_result_t printFlag<ur_exp_event_sync_mode_flag_t>(std::ostream &os,
                                                            uint32_t flag);

} // namespace ur::details

inline std::ostream &operator<<(std::ostream &os,
                                [[maybe_unused]] const ur_bool_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_function_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_structure_type_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_result_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_base_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_base_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_rect_offset_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_rect_region_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_backend_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_init_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_loader_config_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_code_location_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_adapter_info_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_logger_level_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_platform_info_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_api_version_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_platform_native_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_binary_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_device_type_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_device_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_affinity_domain_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_partition_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_partition_property_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_device_partition_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_fp_capability_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_mem_cache_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_local_mem_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_exec_capability_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_memory_order_capability_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_memory_scope_capability_flag_t value);
inline std::ostream &
operator<<(std::ostream &os, enum ur_device_usm_access_capability_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_throttle_reasons_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_igca_feature_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_launch_properties_flag_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_context_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_context_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_flag_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_type_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_image_channel_order_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_image_channel_type_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_image_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_image_format_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_image_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_buffer_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_buffer_channel_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_buffer_alloc_location_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_alloc_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_buffer_region_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_buffer_create_type_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_sampler_filter_mode_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_sampler_addressing_mode_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_sampler_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_host_mem_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_device_mem_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_pool_flag_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_usm_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_alloc_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_advice_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_host_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_device_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_alloc_location_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_limits_desc_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_pool_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_granularity_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_access_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_physical_mem_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_physical_mem_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_physical_mem_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_metadata_type_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_metadata_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_program_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_build_status_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_binary_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_build_info_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_specialization_constant_info_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_queue_info_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_queue_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_index_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_native_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_command_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_event_status_t value);
inline std::ostream &operator<<(std::ostream &os, enum ur_event_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_profiling_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_native_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_execution_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_launch_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_launch_ext_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_launch_cluster_property_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_launch_workgroup_property_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_map_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_migration_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_kernel_arg_type_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_kernel_arg_mem_obj_tuple_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_kernel_arg_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_arg_value_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_arg_local_properties_t params);
inline std::ostream &operator<<(std::ostream &os, enum ur_kernel_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_group_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_sub_group_info_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_cache_config_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_exec_info_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_arg_pointer_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_exec_info_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_arg_sampler_properties_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_arg_mem_obj_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_native_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_exp_device_2d_block_array_capability_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_async_usm_alloc_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_async_usm_alloc_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_buffer_desc_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_copy_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_copy_input_types_t value);
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_sampler_cubemap_filter_mode_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_external_mem_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_external_semaphore_type_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_mem_type_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_file_descriptor_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_win32_handle_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_win32_name_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_sampler_mip_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_sampler_addr_modes_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_sampler_cubemap_properties_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_external_mem_desc_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_external_semaphore_desc_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_image_copy_region_t params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_image_user_pitch_desc_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_device_binary_format_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_program_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_queue_priority_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_address_range_export_type_t value);
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_exp_address_range_export_type_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_address_range_handle_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_address_range_handle_properties_t
        params);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_address_range_export_t params);
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_usm_host_alloc_register_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_usm_host_alloc_register_properties_t
        params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_peer_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_device_command_buffer_update_capability_flag_t value);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_command_buffer_info_t value);
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_command_buffer_command_info_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_command_buffer_desc_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_command_buffer_update_memobj_arg_desc_t
        params);
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_exp_command_buffer_update_pointer_arg_desc_t params);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_command_buffer_update_value_arg_desc_t
        params);
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_exp_command_buffer_update_kernel_launch_desc_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_host_task_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_host_task_properties_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_enqueue_ext_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_enqueue_ext_properties_t params);
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_enqueue_native_command_flag_t value);
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_exp_enqueue_native_command_properties_t
        params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_event_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_event_desc_t params);
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_event_sync_mode_flag_t value);
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_exp_event_sync_mode_desc_t params);

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_function_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_function_t value) {
  switch (value) {
  case UR_FUNCTION_CONTEXT_CREATE:
    os << "UR_FUNCTION_CONTEXT_CREATE";
    break;
  case UR_FUNCTION_CONTEXT_RETAIN:
    os << "UR_FUNCTION_CONTEXT_RETAIN";
    break;
  case UR_FUNCTION_CONTEXT_RELEASE:
    os << "UR_FUNCTION_CONTEXT_RELEASE";
    break;
  case UR_FUNCTION_CONTEXT_GET_INFO:
    os << "UR_FUNCTION_CONTEXT_GET_INFO";
    break;
  case UR_FUNCTION_CONTEXT_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_CONTEXT_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_CONTEXT_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_CONTEXT_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_CONTEXT_SET_EXTENDED_DELETER:
    os << "UR_FUNCTION_CONTEXT_SET_EXTENDED_DELETER";
    break;
  case UR_FUNCTION_DEVICE_GET:
    os << "UR_FUNCTION_DEVICE_GET";
    break;
  case UR_FUNCTION_DEVICE_GET_INFO:
    os << "UR_FUNCTION_DEVICE_GET_INFO";
    break;
  case UR_FUNCTION_DEVICE_RETAIN:
    os << "UR_FUNCTION_DEVICE_RETAIN";
    break;
  case UR_FUNCTION_DEVICE_RELEASE:
    os << "UR_FUNCTION_DEVICE_RELEASE";
    break;
  case UR_FUNCTION_DEVICE_PARTITION:
    os << "UR_FUNCTION_DEVICE_PARTITION";
    break;
  case UR_FUNCTION_DEVICE_SELECT_BINARY:
    os << "UR_FUNCTION_DEVICE_SELECT_BINARY";
    break;
  case UR_FUNCTION_DEVICE_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_DEVICE_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_DEVICE_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_DEVICE_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_DEVICE_GET_GLOBAL_TIMESTAMPS:
    os << "UR_FUNCTION_DEVICE_GET_GLOBAL_TIMESTAMPS";
    break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT:
    os << "UR_FUNCTION_ENQUEUE_EVENTS_WAIT";
    break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER:
    os << "UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ_RECT:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ_RECT";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE_RECT:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE_RECT";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY_RECT:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY_RECT";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_FILL:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_FILL";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_READ:
    os << "UR_FUNCTION_ENQUEUE_MEM_IMAGE_READ";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_WRITE:
    os << "UR_FUNCTION_ENQUEUE_MEM_IMAGE_WRITE";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_COPY:
    os << "UR_FUNCTION_ENQUEUE_MEM_IMAGE_COPY";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_MAP:
    os << "UR_FUNCTION_ENQUEUE_MEM_BUFFER_MAP";
    break;
  case UR_FUNCTION_ENQUEUE_MEM_UNMAP:
    os << "UR_FUNCTION_ENQUEUE_MEM_UNMAP";
    break;
  case UR_FUNCTION_ENQUEUE_USM_FILL:
    os << "UR_FUNCTION_ENQUEUE_USM_FILL";
    break;
  case UR_FUNCTION_ENQUEUE_USM_MEMCPY:
    os << "UR_FUNCTION_ENQUEUE_USM_MEMCPY";
    break;
  case UR_FUNCTION_ENQUEUE_USM_PREFETCH:
    os << "UR_FUNCTION_ENQUEUE_USM_PREFETCH";
    break;
  case UR_FUNCTION_ENQUEUE_USM_ADVISE:
    os << "UR_FUNCTION_ENQUEUE_USM_ADVISE";
    break;
  case UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_WRITE:
    os << "UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_WRITE";
    break;
  case UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_READ:
    os << "UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_READ";
    break;
  case UR_FUNCTION_EVENT_GET_INFO:
    os << "UR_FUNCTION_EVENT_GET_INFO";
    break;
  case UR_FUNCTION_EVENT_GET_PROFILING_INFO:
    os << "UR_FUNCTION_EVENT_GET_PROFILING_INFO";
    break;
  case UR_FUNCTION_EVENT_WAIT:
    os << "UR_FUNCTION_EVENT_WAIT";
    break;
  case UR_FUNCTION_EVENT_RETAIN:
    os << "UR_FUNCTION_EVENT_RETAIN";
    break;
  case UR_FUNCTION_EVENT_RELEASE:
    os << "UR_FUNCTION_EVENT_RELEASE";
    break;
  case UR_FUNCTION_EVENT_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_EVENT_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_EVENT_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_EVENT_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_EVENT_SET_CALLBACK:
    os << "UR_FUNCTION_EVENT_SET_CALLBACK";
    break;
  case UR_FUNCTION_KERNEL_CREATE:
    os << "UR_FUNCTION_KERNEL_CREATE";
    break;
  case UR_FUNCTION_KERNEL_GET_INFO:
    os << "UR_FUNCTION_KERNEL_GET_INFO";
    break;
  case UR_FUNCTION_KERNEL_GET_GROUP_INFO:
    os << "UR_FUNCTION_KERNEL_GET_GROUP_INFO";
    break;
  case UR_FUNCTION_KERNEL_GET_SUB_GROUP_INFO:
    os << "UR_FUNCTION_KERNEL_GET_SUB_GROUP_INFO";
    break;
  case UR_FUNCTION_KERNEL_RETAIN:
    os << "UR_FUNCTION_KERNEL_RETAIN";
    break;
  case UR_FUNCTION_KERNEL_RELEASE:
    os << "UR_FUNCTION_KERNEL_RELEASE";
    break;
  case UR_FUNCTION_KERNEL_SET_EXEC_INFO:
    os << "UR_FUNCTION_KERNEL_SET_EXEC_INFO";
    break;
  case UR_FUNCTION_KERNEL_SET_SPECIALIZATION_CONSTANTS:
    os << "UR_FUNCTION_KERNEL_SET_SPECIALIZATION_CONSTANTS";
    break;
  case UR_FUNCTION_KERNEL_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_KERNEL_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_KERNEL_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_KERNEL_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_MEM_IMAGE_CREATE:
    os << "UR_FUNCTION_MEM_IMAGE_CREATE";
    break;
  case UR_FUNCTION_MEM_BUFFER_CREATE:
    os << "UR_FUNCTION_MEM_BUFFER_CREATE";
    break;
  case UR_FUNCTION_MEM_RETAIN:
    os << "UR_FUNCTION_MEM_RETAIN";
    break;
  case UR_FUNCTION_MEM_RELEASE:
    os << "UR_FUNCTION_MEM_RELEASE";
    break;
  case UR_FUNCTION_MEM_BUFFER_PARTITION:
    os << "UR_FUNCTION_MEM_BUFFER_PARTITION";
    break;
  case UR_FUNCTION_MEM_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_MEM_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_ENQUEUE_READ_HOST_PIPE:
    os << "UR_FUNCTION_ENQUEUE_READ_HOST_PIPE";
    break;
  case UR_FUNCTION_MEM_GET_INFO:
    os << "UR_FUNCTION_MEM_GET_INFO";
    break;
  case UR_FUNCTION_MEM_IMAGE_GET_INFO:
    os << "UR_FUNCTION_MEM_IMAGE_GET_INFO";
    break;
  case UR_FUNCTION_PLATFORM_GET:
    os << "UR_FUNCTION_PLATFORM_GET";
    break;
  case UR_FUNCTION_PLATFORM_GET_INFO:
    os << "UR_FUNCTION_PLATFORM_GET_INFO";
    break;
  case UR_FUNCTION_PLATFORM_GET_API_VERSION:
    os << "UR_FUNCTION_PLATFORM_GET_API_VERSION";
    break;
  case UR_FUNCTION_PLATFORM_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_PLATFORM_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_PLATFORM_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_PLATFORM_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_IL:
    os << "UR_FUNCTION_PROGRAM_CREATE_WITH_IL";
    break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_BINARY:
    os << "UR_FUNCTION_PROGRAM_CREATE_WITH_BINARY";
    break;
  case UR_FUNCTION_PROGRAM_BUILD:
    os << "UR_FUNCTION_PROGRAM_BUILD";
    break;
  case UR_FUNCTION_PROGRAM_COMPILE:
    os << "UR_FUNCTION_PROGRAM_COMPILE";
    break;
  case UR_FUNCTION_PROGRAM_LINK:
    os << "UR_FUNCTION_PROGRAM_LINK";
    break;
  case UR_FUNCTION_PROGRAM_RETAIN:
    os << "UR_FUNCTION_PROGRAM_RETAIN";
    break;
  case UR_FUNCTION_PROGRAM_RELEASE:
    os << "UR_FUNCTION_PROGRAM_RELEASE";
    break;
  case UR_FUNCTION_PROGRAM_GET_FUNCTION_POINTER:
    os << "UR_FUNCTION_PROGRAM_GET_FUNCTION_POINTER";
    break;
  case UR_FUNCTION_PROGRAM_GET_INFO:
    os << "UR_FUNCTION_PROGRAM_GET_INFO";
    break;
  case UR_FUNCTION_PROGRAM_GET_BUILD_INFO:
    os << "UR_FUNCTION_PROGRAM_GET_BUILD_INFO";
    break;
  case UR_FUNCTION_PROGRAM_SET_SPECIALIZATION_CONSTANTS:
    os << "UR_FUNCTION_PROGRAM_SET_SPECIALIZATION_CONSTANTS";
    break;
  case UR_FUNCTION_PROGRAM_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_PROGRAM_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_PROGRAM_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_QUEUE_GET_INFO:
    os << "UR_FUNCTION_QUEUE_GET_INFO";
    break;
  case UR_FUNCTION_QUEUE_CREATE:
    os << "UR_FUNCTION_QUEUE_CREATE";
    break;
  case UR_FUNCTION_QUEUE_RETAIN:
    os << "UR_FUNCTION_QUEUE_RETAIN";
    break;
  case UR_FUNCTION_QUEUE_RELEASE:
    os << "UR_FUNCTION_QUEUE_RELEASE";
    break;
  case UR_FUNCTION_QUEUE_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_QUEUE_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_QUEUE_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_QUEUE_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_QUEUE_FINISH:
    os << "UR_FUNCTION_QUEUE_FINISH";
    break;
  case UR_FUNCTION_QUEUE_FLUSH:
    os << "UR_FUNCTION_QUEUE_FLUSH";
    break;
  case UR_FUNCTION_SAMPLER_CREATE:
    os << "UR_FUNCTION_SAMPLER_CREATE";
    break;
  case UR_FUNCTION_SAMPLER_RETAIN:
    os << "UR_FUNCTION_SAMPLER_RETAIN";
    break;
  case UR_FUNCTION_SAMPLER_RELEASE:
    os << "UR_FUNCTION_SAMPLER_RELEASE";
    break;
  case UR_FUNCTION_SAMPLER_GET_INFO:
    os << "UR_FUNCTION_SAMPLER_GET_INFO";
    break;
  case UR_FUNCTION_SAMPLER_GET_NATIVE_HANDLE:
    os << "UR_FUNCTION_SAMPLER_GET_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_SAMPLER_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_SAMPLER_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_USM_HOST_ALLOC:
    os << "UR_FUNCTION_USM_HOST_ALLOC";
    break;
  case UR_FUNCTION_USM_DEVICE_ALLOC:
    os << "UR_FUNCTION_USM_DEVICE_ALLOC";
    break;
  case UR_FUNCTION_USM_SHARED_ALLOC:
    os << "UR_FUNCTION_USM_SHARED_ALLOC";
    break;
  case UR_FUNCTION_USM_FREE:
    os << "UR_FUNCTION_USM_FREE";
    break;
  case UR_FUNCTION_USM_GET_MEM_ALLOC_INFO:
    os << "UR_FUNCTION_USM_GET_MEM_ALLOC_INFO";
    break;
  case UR_FUNCTION_USM_POOL_CREATE:
    os << "UR_FUNCTION_USM_POOL_CREATE";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_CREATE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_CREATE_EXP";
    break;
  case UR_FUNCTION_PLATFORM_GET_BACKEND_OPTION:
    os << "UR_FUNCTION_PLATFORM_GET_BACKEND_OPTION";
    break;
  case UR_FUNCTION_MEM_BUFFER_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_MEM_BUFFER_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_MEM_IMAGE_CREATE_WITH_NATIVE_HANDLE:
    os << "UR_FUNCTION_MEM_IMAGE_CREATE_WITH_NATIVE_HANDLE";
    break;
  case UR_FUNCTION_ENQUEUE_WRITE_HOST_PIPE:
    os << "UR_FUNCTION_ENQUEUE_WRITE_HOST_PIPE";
    break;
  case UR_FUNCTION_USM_POOL_RETAIN:
    os << "UR_FUNCTION_USM_POOL_RETAIN";
    break;
  case UR_FUNCTION_USM_POOL_RELEASE:
    os << "UR_FUNCTION_USM_POOL_RELEASE";
    break;
  case UR_FUNCTION_USM_POOL_GET_INFO:
    os << "UR_FUNCTION_USM_POOL_GET_INFO";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_RETAIN_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_RETAIN_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_RELEASE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_RELEASE_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_FINALIZE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_FINALIZE_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_EXP";
    break;
  case UR_FUNCTION_USM_PITCHED_ALLOC_EXP:
    os << "UR_FUNCTION_USM_PITCHED_ALLOC_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_HANDLE_DESTROY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_HANDLE_DESTROY_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_HANDLE_DESTROY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_HANDLE_DESTROY_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_ALLOCATE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMAGE_ALLOCATE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_FREE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMAGE_FREE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_CREATE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_CREATE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_CREATE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_CREATE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_COPY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMAGE_COPY_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_GET_INFO_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMAGE_GET_INFO_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_GET_LEVEL_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_GET_LEVEL_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_FREE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_FREE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_ARRAY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_ARRAY_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_SEMAPHORE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_SEMAPHORE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_WAIT_EXTERNAL_SEMAPHORE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_WAIT_EXTERNAL_SEMAPHORE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_SIGNAL_EXTERNAL_SEMAPHORE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_SIGNAL_EXTERNAL_SEMAPHORE_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_USM_FILL_2D:
    os << "UR_FUNCTION_ENQUEUE_USM_FILL_2D";
    break;
  case UR_FUNCTION_ENQUEUE_USM_MEMCPY_2D:
    os << "UR_FUNCTION_ENQUEUE_USM_MEMCPY_2D";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_GRANULARITY_GET_INFO:
    os << "UR_FUNCTION_VIRTUAL_MEM_GRANULARITY_GET_INFO";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_RESERVE:
    os << "UR_FUNCTION_VIRTUAL_MEM_RESERVE";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_FREE:
    os << "UR_FUNCTION_VIRTUAL_MEM_FREE";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_MAP:
    os << "UR_FUNCTION_VIRTUAL_MEM_MAP";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_UNMAP:
    os << "UR_FUNCTION_VIRTUAL_MEM_UNMAP";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_SET_ACCESS:
    os << "UR_FUNCTION_VIRTUAL_MEM_SET_ACCESS";
    break;
  case UR_FUNCTION_VIRTUAL_MEM_GET_INFO:
    os << "UR_FUNCTION_VIRTUAL_MEM_GET_INFO";
    break;
  case UR_FUNCTION_PHYSICAL_MEM_CREATE:
    os << "UR_FUNCTION_PHYSICAL_MEM_CREATE";
    break;
  case UR_FUNCTION_PHYSICAL_MEM_RETAIN:
    os << "UR_FUNCTION_PHYSICAL_MEM_RETAIN";
    break;
  case UR_FUNCTION_PHYSICAL_MEM_RELEASE:
    os << "UR_FUNCTION_PHYSICAL_MEM_RELEASE";
    break;
  case UR_FUNCTION_USM_IMPORT_EXP:
    os << "UR_FUNCTION_USM_IMPORT_EXP";
    break;
  case UR_FUNCTION_USM_RELEASE_EXP:
    os << "UR_FUNCTION_USM_RELEASE_EXP";
    break;
  case UR_FUNCTION_USM_P2P_ENABLE_PEER_ACCESS_EXP:
    os << "UR_FUNCTION_USM_P2P_ENABLE_PEER_ACCESS_EXP";
    break;
  case UR_FUNCTION_USM_P2P_DISABLE_PEER_ACCESS_EXP:
    os << "UR_FUNCTION_USM_P2P_DISABLE_PEER_ACCESS_EXP";
    break;
  case UR_FUNCTION_USM_P2P_PEER_ACCESS_GET_INFO_EXP:
    os << "UR_FUNCTION_USM_P2P_PEER_ACCESS_GET_INFO_EXP";
    break;
  case UR_FUNCTION_LOADER_CONFIG_CREATE:
    os << "UR_FUNCTION_LOADER_CONFIG_CREATE";
    break;
  case UR_FUNCTION_LOADER_CONFIG_RELEASE:
    os << "UR_FUNCTION_LOADER_CONFIG_RELEASE";
    break;
  case UR_FUNCTION_LOADER_CONFIG_RETAIN:
    os << "UR_FUNCTION_LOADER_CONFIG_RETAIN";
    break;
  case UR_FUNCTION_LOADER_CONFIG_GET_INFO:
    os << "UR_FUNCTION_LOADER_CONFIG_GET_INFO";
    break;
  case UR_FUNCTION_LOADER_CONFIG_ENABLE_LAYER:
    os << "UR_FUNCTION_LOADER_CONFIG_ENABLE_LAYER";
    break;
  case UR_FUNCTION_ADAPTER_RELEASE:
    os << "UR_FUNCTION_ADAPTER_RELEASE";
    break;
  case UR_FUNCTION_ADAPTER_GET:
    os << "UR_FUNCTION_ADAPTER_GET";
    break;
  case UR_FUNCTION_ADAPTER_RETAIN:
    os << "UR_FUNCTION_ADAPTER_RETAIN";
    break;
  case UR_FUNCTION_ADAPTER_GET_LAST_ERROR:
    os << "UR_FUNCTION_ADAPTER_GET_LAST_ERROR";
    break;
  case UR_FUNCTION_ADAPTER_GET_INFO:
    os << "UR_FUNCTION_ADAPTER_GET_INFO";
    break;
  case UR_FUNCTION_PROGRAM_BUILD_EXP:
    os << "UR_FUNCTION_PROGRAM_BUILD_EXP";
    break;
  case UR_FUNCTION_PROGRAM_COMPILE_EXP:
    os << "UR_FUNCTION_PROGRAM_COMPILE_EXP";
    break;
  case UR_FUNCTION_PROGRAM_LINK_EXP:
    os << "UR_FUNCTION_PROGRAM_LINK_EXP";
    break;
  case UR_FUNCTION_LOADER_CONFIG_SET_CODE_LOCATION_CALLBACK:
    os << "UR_FUNCTION_LOADER_CONFIG_SET_CODE_LOCATION_CALLBACK";
    break;
  case UR_FUNCTION_LOADER_INIT:
    os << "UR_FUNCTION_LOADER_INIT";
    break;
  case UR_FUNCTION_LOADER_TEAR_DOWN:
    os << "UR_FUNCTION_LOADER_TEAR_DOWN";
    break;
  case UR_FUNCTION_PROGRAM_GET_GLOBAL_VARIABLE_POINTER:
    os << "UR_FUNCTION_PROGRAM_GET_GLOBAL_VARIABLE_POINTER";
    break;
  case UR_FUNCTION_DEVICE_GET_SELECTED:
    os << "UR_FUNCTION_DEVICE_GET_SELECTED";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_GET_INFO_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_GET_INFO_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_TIMESTAMP_RECORDING_EXP:
    os << "UR_FUNCTION_ENQUEUE_TIMESTAMP_RECORDING_EXP";
    break;
  case UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE:
    os << "UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_MEMORY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_MEMORY_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_SEMAPHORE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_SEMAPHORE_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_NATIVE_COMMAND_EXP:
    os << "UR_FUNCTION_ENQUEUE_NATIVE_COMMAND_EXP";
    break;
  case UR_FUNCTION_LOADER_CONFIG_SET_MOCKING_ENABLED:
    os << "UR_FUNCTION_LOADER_CONFIG_SET_MOCKING_ENABLED";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_MEMORY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_MEMORY_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_MEMCPY_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_MEMCPY_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_FILL_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_FILL_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_RECT_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_RECT_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_RECT_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_RECT_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_RECT_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_RECT_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_FILL_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_FILL_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_PREFETCH_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_PREFETCH_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_ADVISE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_ADVISE_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_COMMAND_BUFFER_EXP:
    os << "UR_FUNCTION_ENQUEUE_COMMAND_BUFFER_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_SIGNAL_EVENT_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_UPDATE_SIGNAL_EVENT_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_WAIT_EVENTS_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_UPDATE_WAIT_EVENTS_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_LINEAR_MEMORY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_LINEAR_MEMORY_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER_EXT:
    os << "UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER_EXT";
    break;
  case UR_FUNCTION_PHYSICAL_MEM_GET_INFO:
    os << "UR_FUNCTION_PHYSICAL_MEM_GET_INFO";
    break;
  case UR_FUNCTION_ENQUEUE_USM_DEVICE_ALLOC_EXP:
    os << "UR_FUNCTION_ENQUEUE_USM_DEVICE_ALLOC_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_USM_SHARED_ALLOC_EXP:
    os << "UR_FUNCTION_ENQUEUE_USM_SHARED_ALLOC_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_USM_HOST_ALLOC_EXP:
    os << "UR_FUNCTION_ENQUEUE_USM_HOST_ALLOC_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_USM_FREE_EXP:
    os << "UR_FUNCTION_ENQUEUE_USM_FREE_EXP";
    break;
  case UR_FUNCTION_USM_POOL_CREATE_EXP:
    os << "UR_FUNCTION_USM_POOL_CREATE_EXP";
    break;
  case UR_FUNCTION_USM_POOL_DESTROY_EXP:
    os << "UR_FUNCTION_USM_POOL_DESTROY_EXP";
    break;
  case UR_FUNCTION_USM_POOL_GET_DEFAULT_DEVICE_POOL_EXP:
    os << "UR_FUNCTION_USM_POOL_GET_DEFAULT_DEVICE_POOL_EXP";
    break;
  case UR_FUNCTION_USM_POOL_SET_DEVICE_POOL_EXP:
    os << "UR_FUNCTION_USM_POOL_SET_DEVICE_POOL_EXP";
    break;
  case UR_FUNCTION_USM_POOL_GET_DEVICE_POOL_EXP:
    os << "UR_FUNCTION_USM_POOL_GET_DEVICE_POOL_EXP";
    break;
  case UR_FUNCTION_USM_POOL_TRIM_TO_EXP:
    os << "UR_FUNCTION_USM_POOL_TRIM_TO_EXP";
    break;
  case UR_FUNCTION_USM_POOL_GET_INFO_EXP:
    os << "UR_FUNCTION_USM_POOL_GET_INFO_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_NATIVE_COMMAND_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_NATIVE_COMMAND_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_GET_NATIVE_HANDLE_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_GET_NATIVE_HANDLE_EXP";
    break;
  case UR_FUNCTION_USM_POOL_SET_INFO_EXP:
    os << "UR_FUNCTION_USM_POOL_SET_INFO_EXP";
    break;
  case UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK:
    os << "UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK";
    break;
  case UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK_LEVEL:
    os << "UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK_LEVEL";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_UNSAMPLED_HANDLE_SUPPORT_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_UNSAMPLED_HANDLE_SUPPORT_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_SAMPLED_HANDLE_SUPPORT_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_SAMPLED_HANDLE_SUPPORT_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_MEMORY_HANDLE_TYPE_SUPPORT_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_MEMORY_HANDLE_TYPE_SUPPORT_"
          "EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_FREE_MAPPED_LINEAR_MEMORY_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_FREE_MAPPED_LINEAR_MEMORY_EXP";
    break;
  case UR_FUNCTION_KERNEL_SUGGEST_MAX_COOPERATIVE_GROUP_COUNT:
    os << "UR_FUNCTION_KERNEL_SUGGEST_MAX_COOPERATIVE_GROUP_COUNT";
    break;
  case UR_FUNCTION_USM_CONTEXT_MEMCPY_EXP:
    os << "UR_FUNCTION_USM_CONTEXT_MEMCPY_EXP";
    break;
  case UR_FUNCTION_MEMORY_EXPORT_ALLOC_EXPORTABLE_MEMORY_EXP:
    os << "UR_FUNCTION_MEMORY_EXPORT_ALLOC_EXPORTABLE_MEMORY_EXP";
    break;
  case UR_FUNCTION_MEMORY_EXPORT_FREE_EXPORTABLE_MEMORY_EXP:
    os << "UR_FUNCTION_MEMORY_EXPORT_FREE_EXPORTABLE_MEMORY_EXP";
    break;
  case UR_FUNCTION_MEMORY_EXPORT_EXPORT_MEMORY_HANDLE_EXP:
    os << "UR_FUNCTION_MEMORY_EXPORT_EXPORT_MEMORY_HANDLE_EXP";
    break;
  case UR_FUNCTION_BINDLESS_IMAGES_SUPPORTS_IMPORTING_HANDLE_TYPE_EXP:
    os << "UR_FUNCTION_BINDLESS_IMAGES_SUPPORTS_IMPORTING_HANDLE_TYPE_EXP";
    break;
  case UR_FUNCTION_IPC_GET_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_GET_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_PUT_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_PUT_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_OPEN_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_OPEN_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_CLOSE_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_CLOSE_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_DEVICE_WAIT_EXP:
    os << "UR_FUNCTION_DEVICE_WAIT_EXP";
    break;
  case UR_FUNCTION_PROGRAM_DYNAMIC_LINK_EXP:
    os << "UR_FUNCTION_PROGRAM_DYNAMIC_LINK_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_KERNEL_LAUNCH_WITH_ARGS_EXP:
    os << "UR_FUNCTION_ENQUEUE_KERNEL_LAUNCH_WITH_ARGS_EXP";
    break;
  case UR_FUNCTION_GRAPH_CREATE_EXP:
    os << "UR_FUNCTION_GRAPH_CREATE_EXP";
    break;
  case UR_FUNCTION_QUEUE_BEGIN_GRAPH_CAPTURE_EXP:
    os << "UR_FUNCTION_QUEUE_BEGIN_GRAPH_CAPTURE_EXP";
    break;
  case UR_FUNCTION_QUEUE_BEGIN_CAPTURE_INTO_GRAPH_EXP:
    os << "UR_FUNCTION_QUEUE_BEGIN_CAPTURE_INTO_GRAPH_EXP";
    break;
  case UR_FUNCTION_QUEUE_END_GRAPH_CAPTURE_EXP:
    os << "UR_FUNCTION_QUEUE_END_GRAPH_CAPTURE_EXP";
    break;
  case UR_FUNCTION_GRAPH_DESTROY_EXP:
    os << "UR_FUNCTION_GRAPH_DESTROY_EXP";
    break;
  case UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_DESTROY_EXP:
    os << "UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_DESTROY_EXP";
    break;
  case UR_FUNCTION_QUEUE_IS_GRAPH_CAPTURE_ENABLED_EXP:
    os << "UR_FUNCTION_QUEUE_IS_GRAPH_CAPTURE_ENABLED_EXP";
    break;
  case UR_FUNCTION_GRAPH_IS_EMPTY_EXP:
    os << "UR_FUNCTION_GRAPH_IS_EMPTY_EXP";
    break;
  case UR_FUNCTION_GRAPH_DUMP_CONTENTS_EXP:
    os << "UR_FUNCTION_GRAPH_DUMP_CONTENTS_EXP";
    break;
  case UR_FUNCTION_GRAPH_INSTANTIATE_GRAPH_EXP:
    os << "UR_FUNCTION_GRAPH_INSTANTIATE_GRAPH_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_GRAPH_EXP:
    os << "UR_FUNCTION_ENQUEUE_GRAPH_EXP";
    break;
  case UR_FUNCTION_ENQUEUE_HOST_TASK_EXP:
    os << "UR_FUNCTION_ENQUEUE_HOST_TASK_EXP";
    break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_WITH_ARGS_EXP:
    os << "UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_WITH_ARGS_EXP";
    break;
  case UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE_WITH_ARGS:
    os << "UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE_WITH_ARGS";
    break;
  case UR_FUNCTION_USM_HOST_ALLOC_REGISTER_EXP:
    os << "UR_FUNCTION_USM_HOST_ALLOC_REGISTER_EXP";
    break;
  case UR_FUNCTION_USM_HOST_ALLOC_UNREGISTER_EXP:
    os << "UR_FUNCTION_USM_HOST_ALLOC_UNREGISTER_EXP";
    break;
  case UR_FUNCTION_QUEUE_GET_GRAPH_EXP:
    os << "UR_FUNCTION_QUEUE_GET_GRAPH_EXP";
    break;
  case UR_FUNCTION_GRAPH_SET_DESTRUCTION_CALLBACK_EXP:
    os << "UR_FUNCTION_GRAPH_SET_DESTRUCTION_CALLBACK_EXP";
    break;
  case UR_FUNCTION_IPC_GET_PHYS_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_GET_PHYS_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_PUT_PHYS_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_PUT_PHYS_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_OPEN_PHYS_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_OPEN_PHYS_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_CLOSE_PHYS_MEM_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_CLOSE_PHYS_MEM_HANDLE_EXP";
    break;
  case UR_FUNCTION_GRAPH_GET_NATIVE_HANDLE_EXP:
    os << "UR_FUNCTION_GRAPH_GET_NATIVE_HANDLE_EXP";
    break;
  case UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_GET_NATIVE_HANDLE_EXP:
    os << "UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_GET_NATIVE_HANDLE_EXP";
    break;
  case UR_FUNCTION_EVENT_CREATE_EXP:
    os << "UR_FUNCTION_EVENT_CREATE_EXP";
    break;
  case UR_FUNCTION_IPC_GET_EVENT_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_GET_EVENT_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_PUT_EVENT_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_PUT_EVENT_HANDLE_EXP";
    break;
  case UR_FUNCTION_IPC_OPEN_EVENT_HANDLE_EXP:
    os << "UR_FUNCTION_IPC_OPEN_EVENT_HANDLE_EXP";
    break;
  case UR_FUNCTION_GRAPH_GET_ID_EXP:
    os << "UR_FUNCTION_GRAPH_GET_ID_EXP";
    break;
  case UR_FUNCTION_USM_GET_HANDLE_FOR_ADDRESS_RANGE_EXP:
    os << "UR_FUNCTION_USM_GET_HANDLE_FOR_ADDRESS_RANGE_EXP";
    break;
  case UR_FUNCTION_DEVICE_CHECK_BINARY_COMPATIBILITY_EXP:
    os << "UR_FUNCTION_DEVICE_CHECK_BINARY_COMPATIBILITY_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_structure_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_structure_type_t value) {
  switch (value) {
  case UR_STRUCTURE_TYPE_CONTEXT_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_CONTEXT_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_IMAGE_DESC:
    os << "UR_STRUCTURE_TYPE_IMAGE_DESC";
    break;
  case UR_STRUCTURE_TYPE_BUFFER_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_BUFFER_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_BUFFER_REGION:
    os << "UR_STRUCTURE_TYPE_BUFFER_REGION";
    break;
  case UR_STRUCTURE_TYPE_BUFFER_CHANNEL_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_BUFFER_CHANNEL_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_BUFFER_ALLOC_LOCATION_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_BUFFER_ALLOC_LOCATION_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_PROGRAM_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_PROGRAM_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_USM_DESC:
    os << "UR_STRUCTURE_TYPE_USM_DESC";
    break;
  case UR_STRUCTURE_TYPE_USM_HOST_DESC:
    os << "UR_STRUCTURE_TYPE_USM_HOST_DESC";
    break;
  case UR_STRUCTURE_TYPE_USM_DEVICE_DESC:
    os << "UR_STRUCTURE_TYPE_USM_DEVICE_DESC";
    break;
  case UR_STRUCTURE_TYPE_USM_POOL_DESC:
    os << "UR_STRUCTURE_TYPE_USM_POOL_DESC";
    break;
  case UR_STRUCTURE_TYPE_USM_POOL_LIMITS_DESC:
    os << "UR_STRUCTURE_TYPE_USM_POOL_LIMITS_DESC";
    break;
  case UR_STRUCTURE_TYPE_DEVICE_BINARY:
    os << "UR_STRUCTURE_TYPE_DEVICE_BINARY";
    break;
  case UR_STRUCTURE_TYPE_SAMPLER_DESC:
    os << "UR_STRUCTURE_TYPE_SAMPLER_DESC";
    break;
  case UR_STRUCTURE_TYPE_QUEUE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_QUEUE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_QUEUE_INDEX_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_QUEUE_INDEX_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_CONTEXT_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_CONTEXT_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_QUEUE_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_QUEUE_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_MEM_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_MEM_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EVENT_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EVENT_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_PLATFORM_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_PLATFORM_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_DEVICE_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_DEVICE_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_PROGRAM_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_PROGRAM_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_SAMPLER_NATIVE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_SAMPLER_NATIVE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_QUEUE_NATIVE_DESC:
    os << "UR_STRUCTURE_TYPE_QUEUE_NATIVE_DESC";
    break;
  case UR_STRUCTURE_TYPE_DEVICE_PARTITION_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_DEVICE_PARTITION_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_ARG_MEM_OBJ_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_ARG_MEM_OBJ_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_ARG_POINTER_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_ARG_POINTER_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_ARG_SAMPLER_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_ARG_SAMPLER_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_EXEC_INFO_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_EXEC_INFO_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_ARG_VALUE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_ARG_VALUE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_ARG_LOCAL_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_ARG_LOCAL_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_USM_ALLOC_LOCATION_DESC:
    os << "UR_STRUCTURE_TYPE_USM_ALLOC_LOCATION_DESC";
    break;
  case UR_STRUCTURE_TYPE_USM_POOL_BUFFER_DESC:
    os << "UR_STRUCTURE_TYPE_USM_POOL_BUFFER_DESC";
    break;
  case UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_EXT_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_KERNEL_LAUNCH_EXT_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_CLUSTER_PROPERTY:
    os << "UR_STRUCTURE_TYPE_KERNEL_LAUNCH_CLUSTER_PROPERTY";
    break;
  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_WORKGROUP_PROPERTY:
    os << "UR_STRUCTURE_TYPE_KERNEL_LAUNCH_WORKGROUP_PROPERTY";
    break;
  case UR_STRUCTURE_TYPE_MEM_ALLOC_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_MEM_ALLOC_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_MEMOBJ_ARG_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_MEMOBJ_ARG_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_POINTER_ARG_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_POINTER_ARG_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_VALUE_ARG_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_VALUE_ARG_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_SAMPLER_MIP_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_SAMPLER_MIP_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_EXTERNAL_MEM_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_EXTERNAL_MEM_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_EXTERNAL_SEMAPHORE_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_EXTERNAL_SEMAPHORE_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_FILE_DESCRIPTOR:
    os << "UR_STRUCTURE_TYPE_EXP_FILE_DESCRIPTOR";
    break;
  case UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE:
    os << "UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE";
    break;
  case UR_STRUCTURE_TYPE_EXP_SAMPLER_ADDR_MODES:
    os << "UR_STRUCTURE_TYPE_EXP_SAMPLER_ADDR_MODES";
    break;
  case UR_STRUCTURE_TYPE_EXP_SAMPLER_CUBEMAP_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_SAMPLER_CUBEMAP_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_IMAGE_COPY_REGION:
    os << "UR_STRUCTURE_TYPE_EXP_IMAGE_COPY_REGION";
    break;
  case UR_STRUCTURE_TYPE_EXP_WIN32_NAME:
    os << "UR_STRUCTURE_TYPE_EXP_WIN32_NAME";
    break;
  case UR_STRUCTURE_TYPE_EXP_IMAGE_USER_PITCH_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_IMAGE_USER_PITCH_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_ASYNC_USM_ALLOC_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_ASYNC_USM_ALLOC_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_ADDRESS_RANGE_HANDLE_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_ADDRESS_RANGE_HANDLE_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_ENQUEUE_NATIVE_COMMAND_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_ENQUEUE_NATIVE_COMMAND_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_ENQUEUE_EXT_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_ENQUEUE_EXT_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_KERNEL_ARG_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_KERNEL_ARG_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_HOST_TASK_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_HOST_TASK_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_USM_HOST_ALLOC_REGISTER_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_USM_HOST_ALLOC_REGISTER_PROPERTIES";
    break;
  case UR_STRUCTURE_TYPE_EXP_EVENT_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_EVENT_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC:
    os << "UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC";
    break;
  case UR_STRUCTURE_TYPE_EXP_QUEUE_PRIORITY_PROPERTIES:
    os << "UR_STRUCTURE_TYPE_EXP_QUEUE_PRIORITY_PROPERTIES";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_structure_type_t struct
inline ur_result_t printStruct(std::ostream &os, const void *ptr) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  const enum ur_structure_type_t *value = (const enum ur_structure_type_t *)ptr;
  switch (*value) {

  case UR_STRUCTURE_TYPE_CONTEXT_PROPERTIES: {
    const ur_context_properties_t *pstruct =
        (const ur_context_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_IMAGE_DESC: {
    const ur_image_desc_t *pstruct = (const ur_image_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_BUFFER_PROPERTIES: {
    const ur_buffer_properties_t *pstruct = (const ur_buffer_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_BUFFER_REGION: {
    const ur_buffer_region_t *pstruct = (const ur_buffer_region_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_BUFFER_CHANNEL_PROPERTIES: {
    const ur_buffer_channel_properties_t *pstruct =
        (const ur_buffer_channel_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_BUFFER_ALLOC_LOCATION_PROPERTIES: {
    const ur_buffer_alloc_location_properties_t *pstruct =
        (const ur_buffer_alloc_location_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_PROGRAM_PROPERTIES: {
    const ur_program_properties_t *pstruct =
        (const ur_program_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_DESC: {
    const ur_usm_desc_t *pstruct = (const ur_usm_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_HOST_DESC: {
    const ur_usm_host_desc_t *pstruct = (const ur_usm_host_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_DEVICE_DESC: {
    const ur_usm_device_desc_t *pstruct = (const ur_usm_device_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_POOL_DESC: {
    const ur_usm_pool_desc_t *pstruct = (const ur_usm_pool_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_POOL_LIMITS_DESC: {
    const ur_usm_pool_limits_desc_t *pstruct =
        (const ur_usm_pool_limits_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_DEVICE_BINARY: {
    const ur_device_binary_t *pstruct = (const ur_device_binary_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_SAMPLER_DESC: {
    const ur_sampler_desc_t *pstruct = (const ur_sampler_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_QUEUE_PROPERTIES: {
    const ur_queue_properties_t *pstruct = (const ur_queue_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_QUEUE_INDEX_PROPERTIES: {
    const ur_queue_index_properties_t *pstruct =
        (const ur_queue_index_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_CONTEXT_NATIVE_PROPERTIES: {
    const ur_context_native_properties_t *pstruct =
        (const ur_context_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_NATIVE_PROPERTIES: {
    const ur_kernel_native_properties_t *pstruct =
        (const ur_kernel_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_QUEUE_NATIVE_PROPERTIES: {
    const ur_queue_native_properties_t *pstruct =
        (const ur_queue_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_MEM_NATIVE_PROPERTIES: {
    const ur_mem_native_properties_t *pstruct =
        (const ur_mem_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EVENT_NATIVE_PROPERTIES: {
    const ur_event_native_properties_t *pstruct =
        (const ur_event_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_PLATFORM_NATIVE_PROPERTIES: {
    const ur_platform_native_properties_t *pstruct =
        (const ur_platform_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_DEVICE_NATIVE_PROPERTIES: {
    const ur_device_native_properties_t *pstruct =
        (const ur_device_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_PROGRAM_NATIVE_PROPERTIES: {
    const ur_program_native_properties_t *pstruct =
        (const ur_program_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_SAMPLER_NATIVE_PROPERTIES: {
    const ur_sampler_native_properties_t *pstruct =
        (const ur_sampler_native_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_QUEUE_NATIVE_DESC: {
    const ur_queue_native_desc_t *pstruct = (const ur_queue_native_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_DEVICE_PARTITION_PROPERTIES: {
    const ur_device_partition_properties_t *pstruct =
        (const ur_device_partition_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_ARG_MEM_OBJ_PROPERTIES: {
    const ur_kernel_arg_mem_obj_properties_t *pstruct =
        (const ur_kernel_arg_mem_obj_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_ARG_POINTER_PROPERTIES: {
    const ur_kernel_arg_pointer_properties_t *pstruct =
        (const ur_kernel_arg_pointer_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_ARG_SAMPLER_PROPERTIES: {
    const ur_kernel_arg_sampler_properties_t *pstruct =
        (const ur_kernel_arg_sampler_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_EXEC_INFO_PROPERTIES: {
    const ur_kernel_exec_info_properties_t *pstruct =
        (const ur_kernel_exec_info_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_ARG_VALUE_PROPERTIES: {
    const ur_kernel_arg_value_properties_t *pstruct =
        (const ur_kernel_arg_value_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_ARG_LOCAL_PROPERTIES: {
    const ur_kernel_arg_local_properties_t *pstruct =
        (const ur_kernel_arg_local_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_ALLOC_LOCATION_DESC: {
    const ur_usm_alloc_location_desc_t *pstruct =
        (const ur_usm_alloc_location_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_USM_POOL_BUFFER_DESC: {
    const ur_usm_pool_buffer_desc_t *pstruct =
        (const ur_usm_pool_buffer_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_PHYSICAL_MEM_PROPERTIES: {
    const ur_physical_mem_properties_t *pstruct =
        (const ur_physical_mem_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_EXT_PROPERTIES: {
    const ur_kernel_launch_ext_properties_t *pstruct =
        (const ur_kernel_launch_ext_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_CLUSTER_PROPERTY: {
    const ur_kernel_launch_cluster_property_t *pstruct =
        (const ur_kernel_launch_cluster_property_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_KERNEL_LAUNCH_WORKGROUP_PROPERTY: {
    const ur_kernel_launch_workgroup_property_t *pstruct =
        (const ur_kernel_launch_workgroup_property_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_MEM_ALLOC_PROPERTIES: {
    const ur_mem_alloc_properties_t *pstruct =
        (const ur_mem_alloc_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_DESC: {
    const ur_exp_command_buffer_desc_t *pstruct =
        (const ur_exp_command_buffer_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_DESC: {
    const ur_exp_command_buffer_update_kernel_launch_desc_t *pstruct =
        (const ur_exp_command_buffer_update_kernel_launch_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_MEMOBJ_ARG_DESC: {
    const ur_exp_command_buffer_update_memobj_arg_desc_t *pstruct =
        (const ur_exp_command_buffer_update_memobj_arg_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_POINTER_ARG_DESC: {
    const ur_exp_command_buffer_update_pointer_arg_desc_t *pstruct =
        (const ur_exp_command_buffer_update_pointer_arg_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_COMMAND_BUFFER_UPDATE_VALUE_ARG_DESC: {
    const ur_exp_command_buffer_update_value_arg_desc_t *pstruct =
        (const ur_exp_command_buffer_update_value_arg_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_SAMPLER_MIP_PROPERTIES: {
    const ur_exp_sampler_mip_properties_t *pstruct =
        (const ur_exp_sampler_mip_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_EXTERNAL_MEM_DESC: {
    const ur_exp_external_mem_desc_t *pstruct =
        (const ur_exp_external_mem_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_EXTERNAL_SEMAPHORE_DESC: {
    const ur_exp_external_semaphore_desc_t *pstruct =
        (const ur_exp_external_semaphore_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_FILE_DESCRIPTOR: {
    const ur_exp_file_descriptor_t *pstruct =
        (const ur_exp_file_descriptor_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE: {
    const ur_exp_win32_handle_t *pstruct = (const ur_exp_win32_handle_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_SAMPLER_ADDR_MODES: {
    const ur_exp_sampler_addr_modes_t *pstruct =
        (const ur_exp_sampler_addr_modes_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_SAMPLER_CUBEMAP_PROPERTIES: {
    const ur_exp_sampler_cubemap_properties_t *pstruct =
        (const ur_exp_sampler_cubemap_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_IMAGE_COPY_REGION: {
    const ur_exp_image_copy_region_t *pstruct =
        (const ur_exp_image_copy_region_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_WIN32_NAME: {
    const ur_exp_win32_name_t *pstruct = (const ur_exp_win32_name_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_IMAGE_USER_PITCH_DESC: {
    const ur_exp_image_user_pitch_desc_t *pstruct =
        (const ur_exp_image_user_pitch_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_ASYNC_USM_ALLOC_PROPERTIES: {
    const ur_exp_async_usm_alloc_properties_t *pstruct =
        (const ur_exp_async_usm_alloc_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_ADDRESS_RANGE_HANDLE_PROPERTIES: {
    const ur_exp_address_range_handle_properties_t *pstruct =
        (const ur_exp_address_range_handle_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_ENQUEUE_NATIVE_COMMAND_PROPERTIES: {
    const ur_exp_enqueue_native_command_properties_t *pstruct =
        (const ur_exp_enqueue_native_command_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_ENQUEUE_EXT_PROPERTIES: {
    const ur_exp_enqueue_ext_properties_t *pstruct =
        (const ur_exp_enqueue_ext_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_KERNEL_ARG_PROPERTIES: {
    const ur_exp_kernel_arg_properties_t *pstruct =
        (const ur_exp_kernel_arg_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_HOST_TASK_PROPERTIES: {
    const ur_exp_host_task_properties_t *pstruct =
        (const ur_exp_host_task_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_USM_HOST_ALLOC_REGISTER_PROPERTIES: {
    const ur_exp_usm_host_alloc_register_properties_t *pstruct =
        (const ur_exp_usm_host_alloc_register_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_EVENT_DESC: {
    const ur_exp_event_desc_t *pstruct = (const ur_exp_event_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC: {
    const ur_exp_event_sync_mode_desc_t *pstruct =
        (const ur_exp_event_sync_mode_desc_t *)ptr;
    printPtr(os, pstruct);
  } break;

  case UR_STRUCTURE_TYPE_EXP_QUEUE_PRIORITY_PROPERTIES: {
    const ur_exp_queue_priority_properties_t *pstruct =
        (const ur_exp_queue_priority_properties_t *)ptr;
    printPtr(os, pstruct);
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_result_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_result_t value) {
  switch (value) {
  case UR_RESULT_SUCCESS:
    os << "UR_RESULT_SUCCESS";
    break;
  case UR_RESULT_ERROR_INVALID_OPERATION:
    os << "UR_RESULT_ERROR_INVALID_OPERATION";
    break;
  case UR_RESULT_ERROR_INVALID_QUEUE_PROPERTIES:
    os << "UR_RESULT_ERROR_INVALID_QUEUE_PROPERTIES";
    break;
  case UR_RESULT_ERROR_INVALID_QUEUE:
    os << "UR_RESULT_ERROR_INVALID_QUEUE";
    break;
  case UR_RESULT_ERROR_INVALID_VALUE:
    os << "UR_RESULT_ERROR_INVALID_VALUE";
    break;
  case UR_RESULT_ERROR_INVALID_CONTEXT:
    os << "UR_RESULT_ERROR_INVALID_CONTEXT";
    break;
  case UR_RESULT_ERROR_INVALID_PLATFORM:
    os << "UR_RESULT_ERROR_INVALID_PLATFORM";
    break;
  case UR_RESULT_ERROR_INVALID_BINARY:
    os << "UR_RESULT_ERROR_INVALID_BINARY";
    break;
  case UR_RESULT_ERROR_INVALID_PROGRAM:
    os << "UR_RESULT_ERROR_INVALID_PROGRAM";
    break;
  case UR_RESULT_ERROR_INVALID_SAMPLER:
    os << "UR_RESULT_ERROR_INVALID_SAMPLER";
    break;
  case UR_RESULT_ERROR_INVALID_BUFFER_SIZE:
    os << "UR_RESULT_ERROR_INVALID_BUFFER_SIZE";
    break;
  case UR_RESULT_ERROR_INVALID_MEM_OBJECT:
    os << "UR_RESULT_ERROR_INVALID_MEM_OBJECT";
    break;
  case UR_RESULT_ERROR_INVALID_EVENT:
    os << "UR_RESULT_ERROR_INVALID_EVENT";
    break;
  case UR_RESULT_ERROR_INVALID_EVENT_WAIT_LIST:
    os << "UR_RESULT_ERROR_INVALID_EVENT_WAIT_LIST";
    break;
  case UR_RESULT_ERROR_MISALIGNED_SUB_BUFFER_OFFSET:
    os << "UR_RESULT_ERROR_MISALIGNED_SUB_BUFFER_OFFSET";
    break;
  case UR_RESULT_ERROR_INVALID_WORK_GROUP_SIZE:
    os << "UR_RESULT_ERROR_INVALID_WORK_GROUP_SIZE";
    break;
  case UR_RESULT_ERROR_COMPILER_NOT_AVAILABLE:
    os << "UR_RESULT_ERROR_COMPILER_NOT_AVAILABLE";
    break;
  case UR_RESULT_ERROR_PROFILING_INFO_NOT_AVAILABLE:
    os << "UR_RESULT_ERROR_PROFILING_INFO_NOT_AVAILABLE";
    break;
  case UR_RESULT_ERROR_DEVICE_NOT_FOUND:
    os << "UR_RESULT_ERROR_DEVICE_NOT_FOUND";
    break;
  case UR_RESULT_ERROR_INVALID_DEVICE:
    os << "UR_RESULT_ERROR_INVALID_DEVICE";
    break;
  case UR_RESULT_ERROR_DEVICE_LOST:
    os << "UR_RESULT_ERROR_DEVICE_LOST";
    break;
  case UR_RESULT_ERROR_DEVICE_REQUIRES_RESET:
    os << "UR_RESULT_ERROR_DEVICE_REQUIRES_RESET";
    break;
  case UR_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE:
    os << "UR_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE";
    break;
  case UR_RESULT_ERROR_DEVICE_PARTITION_FAILED:
    os << "UR_RESULT_ERROR_DEVICE_PARTITION_FAILED";
    break;
  case UR_RESULT_ERROR_INVALID_DEVICE_PARTITION_COUNT:
    os << "UR_RESULT_ERROR_INVALID_DEVICE_PARTITION_COUNT";
    break;
  case UR_RESULT_ERROR_INVALID_WORK_ITEM_SIZE:
    os << "UR_RESULT_ERROR_INVALID_WORK_ITEM_SIZE";
    break;
  case UR_RESULT_ERROR_INVALID_WORK_DIMENSION:
    os << "UR_RESULT_ERROR_INVALID_WORK_DIMENSION";
    break;
  case UR_RESULT_ERROR_INVALID_KERNEL:
    os << "UR_RESULT_ERROR_INVALID_KERNEL";
    break;
  case UR_RESULT_ERROR_INVALID_KERNEL_NAME:
    os << "UR_RESULT_ERROR_INVALID_KERNEL_NAME";
    break;
  case UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX:
    os << "UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX";
    break;
  case UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE:
    os << "UR_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE";
    break;
  case UR_RESULT_ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE:
    os << "UR_RESULT_ERROR_INVALID_KERNEL_ATTRIBUTE_VALUE";
    break;
  case UR_RESULT_ERROR_INVALID_IMAGE_SIZE:
    os << "UR_RESULT_ERROR_INVALID_IMAGE_SIZE";
    break;
  case UR_RESULT_ERROR_INVALID_IMAGE_FORMAT_DESCRIPTOR:
    os << "UR_RESULT_ERROR_INVALID_IMAGE_FORMAT_DESCRIPTOR";
    break;
  case UR_RESULT_ERROR_MEM_OBJECT_ALLOCATION_FAILURE:
    os << "UR_RESULT_ERROR_MEM_OBJECT_ALLOCATION_FAILURE";
    break;
  case UR_RESULT_ERROR_INVALID_PROGRAM_EXECUTABLE:
    os << "UR_RESULT_ERROR_INVALID_PROGRAM_EXECUTABLE";
    break;
  case UR_RESULT_ERROR_UNINITIALIZED:
    os << "UR_RESULT_ERROR_UNINITIALIZED";
    break;
  case UR_RESULT_ERROR_OUT_OF_HOST_MEMORY:
    os << "UR_RESULT_ERROR_OUT_OF_HOST_MEMORY";
    break;
  case UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY:
    os << "UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
    break;
  case UR_RESULT_ERROR_OUT_OF_RESOURCES:
    os << "UR_RESULT_ERROR_OUT_OF_RESOURCES";
    break;
  case UR_RESULT_ERROR_PROGRAM_BUILD_FAILURE:
    os << "UR_RESULT_ERROR_PROGRAM_BUILD_FAILURE";
    break;
  case UR_RESULT_ERROR_PROGRAM_LINK_FAILURE:
    os << "UR_RESULT_ERROR_PROGRAM_LINK_FAILURE";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_VERSION:
    os << "UR_RESULT_ERROR_UNSUPPORTED_VERSION";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_FEATURE:
    os << "UR_RESULT_ERROR_UNSUPPORTED_FEATURE";
    break;
  case UR_RESULT_ERROR_INVALID_ARGUMENT:
    os << "UR_RESULT_ERROR_INVALID_ARGUMENT";
    break;
  case UR_RESULT_ERROR_INVALID_NULL_HANDLE:
    os << "UR_RESULT_ERROR_INVALID_NULL_HANDLE";
    break;
  case UR_RESULT_ERROR_HANDLE_OBJECT_IN_USE:
    os << "UR_RESULT_ERROR_HANDLE_OBJECT_IN_USE";
    break;
  case UR_RESULT_ERROR_INVALID_NULL_POINTER:
    os << "UR_RESULT_ERROR_INVALID_NULL_POINTER";
    break;
  case UR_RESULT_ERROR_INVALID_SIZE:
    os << "UR_RESULT_ERROR_INVALID_SIZE";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_SIZE:
    os << "UR_RESULT_ERROR_UNSUPPORTED_SIZE";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_ALIGNMENT:
    os << "UR_RESULT_ERROR_UNSUPPORTED_ALIGNMENT";
    break;
  case UR_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT:
    os << "UR_RESULT_ERROR_INVALID_SYNCHRONIZATION_OBJECT";
    break;
  case UR_RESULT_ERROR_INVALID_ENUMERATION:
    os << "UR_RESULT_ERROR_INVALID_ENUMERATION";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION:
    os << "UR_RESULT_ERROR_UNSUPPORTED_ENUMERATION";
    break;
  case UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT:
    os << "UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT";
    break;
  case UR_RESULT_ERROR_INVALID_NATIVE_BINARY:
    os << "UR_RESULT_ERROR_INVALID_NATIVE_BINARY";
    break;
  case UR_RESULT_ERROR_INVALID_GLOBAL_NAME:
    os << "UR_RESULT_ERROR_INVALID_GLOBAL_NAME";
    break;
  case UR_RESULT_ERROR_FUNCTION_ADDRESS_NOT_AVAILABLE:
    os << "UR_RESULT_ERROR_FUNCTION_ADDRESS_NOT_AVAILABLE";
    break;
  case UR_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION:
    os << "UR_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION";
    break;
  case UR_RESULT_ERROR_INVALID_GLOBAL_WIDTH_DIMENSION:
    os << "UR_RESULT_ERROR_INVALID_GLOBAL_WIDTH_DIMENSION";
    break;
  case UR_RESULT_ERROR_PROGRAM_UNLINKED:
    os << "UR_RESULT_ERROR_PROGRAM_UNLINKED";
    break;
  case UR_RESULT_ERROR_OVERLAPPING_REGIONS:
    os << "UR_RESULT_ERROR_OVERLAPPING_REGIONS";
    break;
  case UR_RESULT_ERROR_INVALID_HOST_PTR:
    os << "UR_RESULT_ERROR_INVALID_HOST_PTR";
    break;
  case UR_RESULT_ERROR_INVALID_USM_SIZE:
    os << "UR_RESULT_ERROR_INVALID_USM_SIZE";
    break;
  case UR_RESULT_ERROR_OBJECT_ALLOCATION_FAILURE:
    os << "UR_RESULT_ERROR_OBJECT_ALLOCATION_FAILURE";
    break;
  case UR_RESULT_ERROR_ADAPTER_SPECIFIC:
    os << "UR_RESULT_ERROR_ADAPTER_SPECIFIC";
    break;
  case UR_RESULT_ERROR_LAYER_NOT_PRESENT:
    os << "UR_RESULT_ERROR_LAYER_NOT_PRESENT";
    break;
  case UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS:
    os << "UR_RESULT_ERROR_IN_EVENT_LIST_EXEC_STATUS";
    break;
  case UR_RESULT_ERROR_DEVICE_NOT_AVAILABLE:
    os << "UR_RESULT_ERROR_DEVICE_NOT_AVAILABLE";
    break;
  case UR_RESULT_ERROR_INVALID_SPEC_ID:
    os << "UR_RESULT_ERROR_INVALID_SPEC_ID";
    break;
  case UR_RESULT_ERROR_INVALID_GRAPH:
    os << "UR_RESULT_ERROR_INVALID_GRAPH";
    break;
  case UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED:
    os << "UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED";
    break;
  case UR_RESULT_ERROR_GRAPH_CAPTURE_INVALIDATED:
    os << "UR_RESULT_ERROR_GRAPH_CAPTURE_INVALIDATED";
    break;
  case UR_RESULT_ERROR_GRAPH_CAPTURE_MERGE_ATTEMPT:
    os << "UR_RESULT_ERROR_GRAPH_CAPTURE_MERGE_ATTEMPT";
    break;
  case UR_RESULT_ERROR_COMMAND_LIST_NOT_CAPTURING:
    os << "UR_RESULT_ERROR_COMMAND_LIST_NOT_CAPTURING";
    break;
  case UR_RESULT_ERROR_GRAPH_UNJOINED_FORKS:
    os << "UR_RESULT_ERROR_GRAPH_UNJOINED_FORKS";
    break;
  case UR_RESULT_ERROR_GRAPH_INTERNAL_EVENT:
    os << "UR_RESULT_ERROR_GRAPH_INTERNAL_EVENT";
    break;
  case UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_EXP:
    os << "UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_EXP";
    break;
  case UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_SYNC_POINT_EXP:
    os << "UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_SYNC_POINT_EXP";
    break;
  case UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_SYNC_POINT_WAIT_LIST_EXP:
    os << "UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_SYNC_POINT_WAIT_LIST_EXP";
    break;
  case UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_COMMAND_HANDLE_EXP:
    os << "UR_RESULT_ERROR_INVALID_COMMAND_BUFFER_COMMAND_HANDLE_EXP";
    break;
  case UR_RESULT_ERROR_UNKNOWN:
    os << "UR_RESULT_ERROR_UNKNOWN";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_base_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_base_properties_t params) {
  os << "(struct ur_base_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_base_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_base_desc_t params) {
  os << "(struct ur_base_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_rect_offset_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_rect_offset_t params) {
  os << "(struct ur_rect_offset_t){";

  os << ".x = ";

  os << (params.x);

  os << ", ";
  os << ".y = ";

  os << (params.y);

  os << ", ";
  os << ".z = ";

  os << (params.z);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_rect_region_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_rect_region_t params) {
  os << "(struct ur_rect_region_t){";

  os << ".width = ";

  os << (params.width);

  os << ", ";
  os << ".height = ";

  os << (params.height);

  os << ", ";
  os << ".depth = ";

  os << (params.depth);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_backend_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_backend_t value) {
  switch (value) {
  case UR_BACKEND_UNKNOWN:
    os << "UR_BACKEND_UNKNOWN";
    break;
  case UR_BACKEND_LEVEL_ZERO:
    os << "UR_BACKEND_LEVEL_ZERO";
    break;
  case UR_BACKEND_OPENCL:
    os << "UR_BACKEND_OPENCL";
    break;
  case UR_BACKEND_CUDA:
    os << "UR_BACKEND_CUDA";
    break;
  case UR_BACKEND_HIP:
    os << "UR_BACKEND_HIP";
    break;
  case UR_BACKEND_NATIVE_CPU:
    os << "UR_BACKEND_NATIVE_CPU";
    break;
  case UR_BACKEND_OFFLOAD:
    os << "UR_BACKEND_OFFLOAD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_init_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_init_flag_t value) {
  switch (value) {
  case UR_DEVICE_INIT_FLAG_GPU:
    os << "UR_DEVICE_INIT_FLAG_GPU";
    break;
  case UR_DEVICE_INIT_FLAG_CPU:
    os << "UR_DEVICE_INIT_FLAG_CPU";
    break;
  case UR_DEVICE_INIT_FLAG_FPGA:
    os << "UR_DEVICE_INIT_FLAG_FPGA";
    break;
  case UR_DEVICE_INIT_FLAG_MCA:
    os << "UR_DEVICE_INIT_FLAG_MCA";
    break;
  case UR_DEVICE_INIT_FLAG_VPU:
    os << "UR_DEVICE_INIT_FLAG_VPU";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_init_flag_t flag
template <>
inline ur_result_t printFlag<ur_device_init_flag_t>(std::ostream &os,
                                                    uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_INIT_FLAG_GPU) == (uint32_t)UR_DEVICE_INIT_FLAG_GPU) {
    val ^= (uint32_t)UR_DEVICE_INIT_FLAG_GPU;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_INIT_FLAG_GPU;
  }

  if ((val & UR_DEVICE_INIT_FLAG_CPU) == (uint32_t)UR_DEVICE_INIT_FLAG_CPU) {
    val ^= (uint32_t)UR_DEVICE_INIT_FLAG_CPU;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_INIT_FLAG_CPU;
  }

  if ((val & UR_DEVICE_INIT_FLAG_FPGA) == (uint32_t)UR_DEVICE_INIT_FLAG_FPGA) {
    val ^= (uint32_t)UR_DEVICE_INIT_FLAG_FPGA;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_INIT_FLAG_FPGA;
  }

  if ((val & UR_DEVICE_INIT_FLAG_MCA) == (uint32_t)UR_DEVICE_INIT_FLAG_MCA) {
    val ^= (uint32_t)UR_DEVICE_INIT_FLAG_MCA;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_INIT_FLAG_MCA;
  }

  if ((val & UR_DEVICE_INIT_FLAG_VPU) == (uint32_t)UR_DEVICE_INIT_FLAG_VPU) {
    val ^= (uint32_t)UR_DEVICE_INIT_FLAG_VPU;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_INIT_FLAG_VPU;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_loader_config_info_t value) {
  switch (value) {
  case UR_LOADER_CONFIG_INFO_AVAILABLE_LAYERS:
    os << "UR_LOADER_CONFIG_INFO_AVAILABLE_LAYERS";
    break;
  case UR_LOADER_CONFIG_INFO_REFERENCE_COUNT:
    os << "UR_LOADER_CONFIG_INFO_REFERENCE_COUNT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_loader_config_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_loader_config_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_LOADER_CONFIG_INFO_AVAILABLE_LAYERS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_LOADER_CONFIG_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_code_location_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_code_location_t params) {
  os << "(struct ur_code_location_t){";

  os << ".functionName = ";

  ur::details::printPtr(os, (params.functionName));

  os << ", ";
  os << ".sourceFile = ";

  ur::details::printPtr(os, (params.sourceFile));

  os << ", ";
  os << ".lineNumber = ";

  os << (params.lineNumber);

  os << ", ";
  os << ".columnNumber = ";

  os << (params.columnNumber);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_adapter_info_t value) {
  switch (value) {
  case UR_ADAPTER_INFO_BACKEND:
    os << "UR_ADAPTER_INFO_BACKEND";
    break;
  case UR_ADAPTER_INFO_REFERENCE_COUNT:
    os << "UR_ADAPTER_INFO_REFERENCE_COUNT";
    break;
  case UR_ADAPTER_INFO_VERSION:
    os << "UR_ADAPTER_INFO_VERSION";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_adapter_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_adapter_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_ADAPTER_INFO_BACKEND: {
    const ur_backend_t *tptr = (const ur_backend_t *)ptr;
    if (sizeof(ur_backend_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_backend_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_ADAPTER_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_ADAPTER_INFO_VERSION: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_logger_level_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_logger_level_t value) {
  switch (value) {
  case UR_LOGGER_LEVEL_DEBUG:
    os << "UR_LOGGER_LEVEL_DEBUG";
    break;
  case UR_LOGGER_LEVEL_INFO:
    os << "UR_LOGGER_LEVEL_INFO";
    break;
  case UR_LOGGER_LEVEL_WARN:
    os << "UR_LOGGER_LEVEL_WARN";
    break;
  case UR_LOGGER_LEVEL_ERROR:
    os << "UR_LOGGER_LEVEL_ERROR";
    break;
  case UR_LOGGER_LEVEL_QUIET:
    os << "UR_LOGGER_LEVEL_QUIET";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_platform_info_t value) {
  switch (value) {
  case UR_PLATFORM_INFO_NAME:
    os << "UR_PLATFORM_INFO_NAME";
    break;
  case UR_PLATFORM_INFO_VENDOR_NAME:
    os << "UR_PLATFORM_INFO_VENDOR_NAME";
    break;
  case UR_PLATFORM_INFO_VERSION:
    os << "UR_PLATFORM_INFO_VERSION";
    break;
  case UR_PLATFORM_INFO_EXTENSIONS:
    os << "UR_PLATFORM_INFO_EXTENSIONS";
    break;
  case UR_PLATFORM_INFO_PROFILE:
    os << "UR_PLATFORM_INFO_PROFILE";
    break;
  case UR_PLATFORM_INFO_BACKEND:
    os << "UR_PLATFORM_INFO_BACKEND";
    break;
  case UR_PLATFORM_INFO_ADAPTER:
    os << "UR_PLATFORM_INFO_ADAPTER";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_platform_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_platform_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_PLATFORM_INFO_NAME: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PLATFORM_INFO_VENDOR_NAME: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PLATFORM_INFO_VERSION: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PLATFORM_INFO_EXTENSIONS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PLATFORM_INFO_PROFILE: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PLATFORM_INFO_BACKEND: {
    const ur_backend_t *tptr = (const ur_backend_t *)ptr;
    if (sizeof(ur_backend_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_backend_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PLATFORM_INFO_ADAPTER: {
    const ur_adapter_handle_t *tptr = (const ur_adapter_handle_t *)ptr;
    if (sizeof(ur_adapter_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_adapter_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_api_version_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_api_version_t value) {
  os << UR_MAJOR_VERSION(value) << "." << UR_MINOR_VERSION(value);
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_platform_native_properties_t params) {
  os << "(struct ur_platform_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_binary_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_device_binary_t params) {
  os << "(struct ur_device_binary_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".pDeviceTargetSpec = ";

  ur::details::printPtr(os, (params.pDeviceTargetSpec));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_device_type_t value) {
  switch (value) {
  case UR_DEVICE_TYPE_DEFAULT:
    os << "UR_DEVICE_TYPE_DEFAULT";
    break;
  case UR_DEVICE_TYPE_ALL:
    os << "UR_DEVICE_TYPE_ALL";
    break;
  case UR_DEVICE_TYPE_GPU:
    os << "UR_DEVICE_TYPE_GPU";
    break;
  case UR_DEVICE_TYPE_CPU:
    os << "UR_DEVICE_TYPE_CPU";
    break;
  case UR_DEVICE_TYPE_FPGA:
    os << "UR_DEVICE_TYPE_FPGA";
    break;
  case UR_DEVICE_TYPE_MCA:
    os << "UR_DEVICE_TYPE_MCA";
    break;
  case UR_DEVICE_TYPE_VPU:
    os << "UR_DEVICE_TYPE_VPU";
    break;
  case UR_DEVICE_TYPE_CUSTOM:
    os << "UR_DEVICE_TYPE_CUSTOM";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_device_info_t value) {
  switch (value) {
  case UR_DEVICE_INFO_TYPE:
    os << "UR_DEVICE_INFO_TYPE";
    break;
  case UR_DEVICE_INFO_VENDOR_ID:
    os << "UR_DEVICE_INFO_VENDOR_ID";
    break;
  case UR_DEVICE_INFO_DEVICE_ID:
    os << "UR_DEVICE_INFO_DEVICE_ID";
    break;
  case UR_DEVICE_INFO_MAX_COMPUTE_UNITS:
    os << "UR_DEVICE_INFO_MAX_COMPUTE_UNITS";
    break;
  case UR_DEVICE_INFO_MAX_WORK_ITEM_DIMENSIONS:
    os << "UR_DEVICE_INFO_MAX_WORK_ITEM_DIMENSIONS";
    break;
  case UR_DEVICE_INFO_MAX_WORK_ITEM_SIZES:
    os << "UR_DEVICE_INFO_MAX_WORK_ITEM_SIZES";
    break;
  case UR_DEVICE_INFO_MAX_WORK_GROUP_SIZE:
    os << "UR_DEVICE_INFO_MAX_WORK_GROUP_SIZE";
    break;
  case UR_DEVICE_INFO_SINGLE_FP_CONFIG:
    os << "UR_DEVICE_INFO_SINGLE_FP_CONFIG";
    break;
  case UR_DEVICE_INFO_HALF_FP_CONFIG:
    os << "UR_DEVICE_INFO_HALF_FP_CONFIG";
    break;
  case UR_DEVICE_INFO_DOUBLE_FP_CONFIG:
    os << "UR_DEVICE_INFO_DOUBLE_FP_CONFIG";
    break;
  case UR_DEVICE_INFO_QUEUE_PROPERTIES:
    os << "UR_DEVICE_INFO_QUEUE_PROPERTIES";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_CHAR:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_CHAR";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_SHORT:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_SHORT";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_INT:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_INT";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_FLOAT:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_FLOAT";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_DOUBLE:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_DOUBLE";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_HALF:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_HALF";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_CHAR:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_CHAR";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_SHORT:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_SHORT";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_INT:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_INT";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_FLOAT:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_FLOAT";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_DOUBLE:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_DOUBLE";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_HALF:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_HALF";
    break;
  case UR_DEVICE_INFO_MAX_CLOCK_FREQUENCY:
    os << "UR_DEVICE_INFO_MAX_CLOCK_FREQUENCY";
    break;
  case UR_DEVICE_INFO_MEMORY_CLOCK_RATE:
    os << "UR_DEVICE_INFO_MEMORY_CLOCK_RATE";
    break;
  case UR_DEVICE_INFO_ADDRESS_BITS:
    os << "UR_DEVICE_INFO_ADDRESS_BITS";
    break;
  case UR_DEVICE_INFO_MAX_MEM_ALLOC_SIZE:
    os << "UR_DEVICE_INFO_MAX_MEM_ALLOC_SIZE";
    break;
  case UR_DEVICE_INFO_IMAGE_SUPPORT:
    os << "UR_DEVICE_INFO_IMAGE_SUPPORT";
    break;
  case UR_DEVICE_INFO_MAX_READ_IMAGE_ARGS:
    os << "UR_DEVICE_INFO_MAX_READ_IMAGE_ARGS";
    break;
  case UR_DEVICE_INFO_MAX_WRITE_IMAGE_ARGS:
    os << "UR_DEVICE_INFO_MAX_WRITE_IMAGE_ARGS";
    break;
  case UR_DEVICE_INFO_MAX_READ_WRITE_IMAGE_ARGS:
    os << "UR_DEVICE_INFO_MAX_READ_WRITE_IMAGE_ARGS";
    break;
  case UR_DEVICE_INFO_IMAGE2D_MAX_WIDTH:
    os << "UR_DEVICE_INFO_IMAGE2D_MAX_WIDTH";
    break;
  case UR_DEVICE_INFO_IMAGE2D_MAX_HEIGHT:
    os << "UR_DEVICE_INFO_IMAGE2D_MAX_HEIGHT";
    break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_WIDTH:
    os << "UR_DEVICE_INFO_IMAGE3D_MAX_WIDTH";
    break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_HEIGHT:
    os << "UR_DEVICE_INFO_IMAGE3D_MAX_HEIGHT";
    break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_DEPTH:
    os << "UR_DEVICE_INFO_IMAGE3D_MAX_DEPTH";
    break;
  case UR_DEVICE_INFO_IMAGE_MAX_BUFFER_SIZE:
    os << "UR_DEVICE_INFO_IMAGE_MAX_BUFFER_SIZE";
    break;
  case UR_DEVICE_INFO_IMAGE_MAX_ARRAY_SIZE:
    os << "UR_DEVICE_INFO_IMAGE_MAX_ARRAY_SIZE";
    break;
  case UR_DEVICE_INFO_MAX_SAMPLERS:
    os << "UR_DEVICE_INFO_MAX_SAMPLERS";
    break;
  case UR_DEVICE_INFO_MAX_PARAMETER_SIZE:
    os << "UR_DEVICE_INFO_MAX_PARAMETER_SIZE";
    break;
  case UR_DEVICE_INFO_MEM_BASE_ADDR_ALIGN:
    os << "UR_DEVICE_INFO_MEM_BASE_ADDR_ALIGN";
    break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHE_TYPE:
    os << "UR_DEVICE_INFO_GLOBAL_MEM_CACHE_TYPE";
    break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHELINE_SIZE:
    os << "UR_DEVICE_INFO_GLOBAL_MEM_CACHELINE_SIZE";
    break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHE_SIZE:
    os << "UR_DEVICE_INFO_GLOBAL_MEM_CACHE_SIZE";
    break;
  case UR_DEVICE_INFO_GLOBAL_MEM_SIZE:
    os << "UR_DEVICE_INFO_GLOBAL_MEM_SIZE";
    break;
  case UR_DEVICE_INFO_GLOBAL_MEM_FREE:
    os << "UR_DEVICE_INFO_GLOBAL_MEM_FREE";
    break;
  case UR_DEVICE_INFO_MAX_CONSTANT_BUFFER_SIZE:
    os << "UR_DEVICE_INFO_MAX_CONSTANT_BUFFER_SIZE";
    break;
  case UR_DEVICE_INFO_MAX_CONSTANT_ARGS:
    os << "UR_DEVICE_INFO_MAX_CONSTANT_ARGS";
    break;
  case UR_DEVICE_INFO_LOCAL_MEM_TYPE:
    os << "UR_DEVICE_INFO_LOCAL_MEM_TYPE";
    break;
  case UR_DEVICE_INFO_LOCAL_MEM_SIZE:
    os << "UR_DEVICE_INFO_LOCAL_MEM_SIZE";
    break;
  case UR_DEVICE_INFO_ERROR_CORRECTION_SUPPORT:
    os << "UR_DEVICE_INFO_ERROR_CORRECTION_SUPPORT";
    break;
  case UR_DEVICE_INFO_HOST_UNIFIED_MEMORY:
    os << "UR_DEVICE_INFO_HOST_UNIFIED_MEMORY";
    break;
  case UR_DEVICE_INFO_PROFILING_TIMER_RESOLUTION:
    os << "UR_DEVICE_INFO_PROFILING_TIMER_RESOLUTION";
    break;
  case UR_DEVICE_INFO_ENDIAN_LITTLE:
    os << "UR_DEVICE_INFO_ENDIAN_LITTLE";
    break;
  case UR_DEVICE_INFO_AVAILABLE:
    os << "UR_DEVICE_INFO_AVAILABLE";
    break;
  case UR_DEVICE_INFO_COMPILER_AVAILABLE:
    os << "UR_DEVICE_INFO_COMPILER_AVAILABLE";
    break;
  case UR_DEVICE_INFO_LINKER_AVAILABLE:
    os << "UR_DEVICE_INFO_LINKER_AVAILABLE";
    break;
  case UR_DEVICE_INFO_EXECUTION_CAPABILITIES:
    os << "UR_DEVICE_INFO_EXECUTION_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_QUEUE_ON_DEVICE_PROPERTIES:
    os << "UR_DEVICE_INFO_QUEUE_ON_DEVICE_PROPERTIES";
    break;
  case UR_DEVICE_INFO_QUEUE_ON_HOST_PROPERTIES:
    os << "UR_DEVICE_INFO_QUEUE_ON_HOST_PROPERTIES";
    break;
  case UR_DEVICE_INFO_BUILT_IN_KERNELS:
    os << "UR_DEVICE_INFO_BUILT_IN_KERNELS";
    break;
  case UR_DEVICE_INFO_PLATFORM:
    os << "UR_DEVICE_INFO_PLATFORM";
    break;
  case UR_DEVICE_INFO_REFERENCE_COUNT:
    os << "UR_DEVICE_INFO_REFERENCE_COUNT";
    break;
  case UR_DEVICE_INFO_IL_VERSION:
    os << "UR_DEVICE_INFO_IL_VERSION";
    break;
  case UR_DEVICE_INFO_NAME:
    os << "UR_DEVICE_INFO_NAME";
    break;
  case UR_DEVICE_INFO_VENDOR:
    os << "UR_DEVICE_INFO_VENDOR";
    break;
  case UR_DEVICE_INFO_DRIVER_VERSION:
    os << "UR_DEVICE_INFO_DRIVER_VERSION";
    break;
  case UR_DEVICE_INFO_PROFILE:
    os << "UR_DEVICE_INFO_PROFILE";
    break;
  case UR_DEVICE_INFO_VERSION:
    os << "UR_DEVICE_INFO_VERSION";
    break;
  case UR_DEVICE_INFO_BACKEND_RUNTIME_VERSION:
    os << "UR_DEVICE_INFO_BACKEND_RUNTIME_VERSION";
    break;
  case UR_DEVICE_INFO_EXTENSIONS:
    os << "UR_DEVICE_INFO_EXTENSIONS";
    break;
  case UR_DEVICE_INFO_PRINTF_BUFFER_SIZE:
    os << "UR_DEVICE_INFO_PRINTF_BUFFER_SIZE";
    break;
  case UR_DEVICE_INFO_PREFERRED_INTEROP_USER_SYNC:
    os << "UR_DEVICE_INFO_PREFERRED_INTEROP_USER_SYNC";
    break;
  case UR_DEVICE_INFO_PARENT_DEVICE:
    os << "UR_DEVICE_INFO_PARENT_DEVICE";
    break;
  case UR_DEVICE_INFO_SUPPORTED_PARTITIONS:
    os << "UR_DEVICE_INFO_SUPPORTED_PARTITIONS";
    break;
  case UR_DEVICE_INFO_PARTITION_MAX_SUB_DEVICES:
    os << "UR_DEVICE_INFO_PARTITION_MAX_SUB_DEVICES";
    break;
  case UR_DEVICE_INFO_PARTITION_AFFINITY_DOMAIN:
    os << "UR_DEVICE_INFO_PARTITION_AFFINITY_DOMAIN";
    break;
  case UR_DEVICE_INFO_PARTITION_TYPE:
    os << "UR_DEVICE_INFO_PARTITION_TYPE";
    break;
  case UR_DEVICE_INFO_MAX_NUM_SUB_GROUPS:
    os << "UR_DEVICE_INFO_MAX_NUM_SUB_GROUPS";
    break;
  case UR_DEVICE_INFO_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS:
    os << "UR_DEVICE_INFO_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS";
    break;
  case UR_DEVICE_INFO_SUB_GROUP_SIZES_INTEL:
    os << "UR_DEVICE_INFO_SUB_GROUP_SIZES_INTEL";
    break;
  case UR_DEVICE_INFO_USM_HOST_SUPPORT:
    os << "UR_DEVICE_INFO_USM_HOST_SUPPORT";
    break;
  case UR_DEVICE_INFO_USM_DEVICE_SUPPORT:
    os << "UR_DEVICE_INFO_USM_DEVICE_SUPPORT";
    break;
  case UR_DEVICE_INFO_USM_SINGLE_SHARED_SUPPORT:
    os << "UR_DEVICE_INFO_USM_SINGLE_SHARED_SUPPORT";
    break;
  case UR_DEVICE_INFO_USM_CROSS_SHARED_SUPPORT:
    os << "UR_DEVICE_INFO_USM_CROSS_SHARED_SUPPORT";
    break;
  case UR_DEVICE_INFO_USM_SYSTEM_SHARED_SUPPORT:
    os << "UR_DEVICE_INFO_USM_SYSTEM_SHARED_SUPPORT";
    break;
  case UR_DEVICE_INFO_UUID:
    os << "UR_DEVICE_INFO_UUID";
    break;
  case UR_DEVICE_INFO_PCI_ADDRESS:
    os << "UR_DEVICE_INFO_PCI_ADDRESS";
    break;
  case UR_DEVICE_INFO_GPU_EU_COUNT:
    os << "UR_DEVICE_INFO_GPU_EU_COUNT";
    break;
  case UR_DEVICE_INFO_GPU_EU_SIMD_WIDTH:
    os << "UR_DEVICE_INFO_GPU_EU_SIMD_WIDTH";
    break;
  case UR_DEVICE_INFO_GPU_EU_SLICES:
    os << "UR_DEVICE_INFO_GPU_EU_SLICES";
    break;
  case UR_DEVICE_INFO_GPU_EU_COUNT_PER_SUBSLICE:
    os << "UR_DEVICE_INFO_GPU_EU_COUNT_PER_SUBSLICE";
    break;
  case UR_DEVICE_INFO_GPU_SUBSLICES_PER_SLICE:
    os << "UR_DEVICE_INFO_GPU_SUBSLICES_PER_SLICE";
    break;
  case UR_DEVICE_INFO_GPU_HW_THREADS_PER_EU:
    os << "UR_DEVICE_INFO_GPU_HW_THREADS_PER_EU";
    break;
  case UR_DEVICE_INFO_MAX_MEMORY_BANDWIDTH:
    os << "UR_DEVICE_INFO_MAX_MEMORY_BANDWIDTH";
    break;
  case UR_DEVICE_INFO_IMAGE_SRGB:
    os << "UR_DEVICE_INFO_IMAGE_SRGB";
    break;
  case UR_DEVICE_INFO_BUILD_ON_SUBDEVICE:
    os << "UR_DEVICE_INFO_BUILD_ON_SUBDEVICE";
    break;
  case UR_DEVICE_INFO_ATOMIC_64:
    os << "UR_DEVICE_INFO_ATOMIC_64";
    break;
  case UR_DEVICE_INFO_ATOMIC_MEMORY_ORDER_CAPABILITIES:
    os << "UR_DEVICE_INFO_ATOMIC_MEMORY_ORDER_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_ATOMIC_MEMORY_SCOPE_CAPABILITIES:
    os << "UR_DEVICE_INFO_ATOMIC_MEMORY_SCOPE_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_ATOMIC_FENCE_ORDER_CAPABILITIES:
    os << "UR_DEVICE_INFO_ATOMIC_FENCE_ORDER_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_ATOMIC_FENCE_SCOPE_CAPABILITIES:
    os << "UR_DEVICE_INFO_ATOMIC_FENCE_SCOPE_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_MAX_COMPUTE_QUEUE_INDICES:
    os << "UR_DEVICE_INFO_MAX_COMPUTE_QUEUE_INDICES";
    break;
  case UR_DEVICE_INFO_KERNEL_SET_SPECIALIZATION_CONSTANTS:
    os << "UR_DEVICE_INFO_KERNEL_SET_SPECIALIZATION_CONSTANTS";
    break;
  case UR_DEVICE_INFO_MEMORY_BUS_WIDTH:
    os << "UR_DEVICE_INFO_MEMORY_BUS_WIDTH";
    break;
  case UR_DEVICE_INFO_MAX_WORK_GROUPS_3D:
    os << "UR_DEVICE_INFO_MAX_WORK_GROUPS_3D";
    break;
  case UR_DEVICE_INFO_ASYNC_BARRIER:
    os << "UR_DEVICE_INFO_ASYNC_BARRIER";
    break;
  case UR_DEVICE_INFO_MEM_CHANNEL_SUPPORT:
    os << "UR_DEVICE_INFO_MEM_CHANNEL_SUPPORT";
    break;
  case UR_DEVICE_INFO_HOST_PIPE_READ_WRITE_SUPPORT:
    os << "UR_DEVICE_INFO_HOST_PIPE_READ_WRITE_SUPPORT";
    break;
  case UR_DEVICE_INFO_MAX_REGISTERS_PER_WORK_GROUP:
    os << "UR_DEVICE_INFO_MAX_REGISTERS_PER_WORK_GROUP";
    break;
  case UR_DEVICE_INFO_IP_VERSION:
    os << "UR_DEVICE_INFO_IP_VERSION";
    break;
  case UR_DEVICE_INFO_VIRTUAL_MEMORY_SUPPORT:
    os << "UR_DEVICE_INFO_VIRTUAL_MEMORY_SUPPORT";
    break;
  case UR_DEVICE_INFO_ESIMD_SUPPORT:
    os << "UR_DEVICE_INFO_ESIMD_SUPPORT";
    break;
  case UR_DEVICE_INFO_COMPONENT_DEVICES:
    os << "UR_DEVICE_INFO_COMPONENT_DEVICES";
    break;
  case UR_DEVICE_INFO_COMPOSITE_DEVICE:
    os << "UR_DEVICE_INFO_COMPOSITE_DEVICE";
    break;
  case UR_DEVICE_INFO_GLOBAL_VARIABLE_SUPPORT:
    os << "UR_DEVICE_INFO_GLOBAL_VARIABLE_SUPPORT";
    break;
  case UR_DEVICE_INFO_USM_POOL_SUPPORT:
    os << "UR_DEVICE_INFO_USM_POOL_SUPPORT";
    break;
  case UR_DEVICE_INFO_NUM_COMPUTE_UNITS:
    os << "UR_DEVICE_INFO_NUM_COMPUTE_UNITS";
    break;
  case UR_DEVICE_INFO_PROGRAM_SET_SPECIALIZATION_CONSTANTS:
    os << "UR_DEVICE_INFO_PROGRAM_SET_SPECIALIZATION_CONSTANTS";
    break;
  case UR_DEVICE_INFO_USE_NATIVE_ASSERT:
    os << "UR_DEVICE_INFO_USE_NATIVE_ASSERT";
    break;
  case UR_DEVICE_INFO_CURRENT_CLOCK_THROTTLE_REASONS:
    os << "UR_DEVICE_INFO_CURRENT_CLOCK_THROTTLE_REASONS";
    break;
  case UR_DEVICE_INFO_FAN_SPEED:
    os << "UR_DEVICE_INFO_FAN_SPEED";
    break;
  case UR_DEVICE_INFO_MIN_POWER_LIMIT:
    os << "UR_DEVICE_INFO_MIN_POWER_LIMIT";
    break;
  case UR_DEVICE_INFO_MAX_POWER_LIMIT:
    os << "UR_DEVICE_INFO_MAX_POWER_LIMIT";
    break;
  case UR_DEVICE_INFO_BFLOAT16_CONVERSIONS_NATIVE:
    os << "UR_DEVICE_INFO_BFLOAT16_CONVERSIONS_NATIVE";
    break;
  case UR_DEVICE_INFO_KERNEL_LAUNCH_CAPABILITIES:
    os << "UR_DEVICE_INFO_KERNEL_LAUNCH_CAPABILITIES";
    break;
  case UR_DEVICE_INFO_LUID:
    os << "UR_DEVICE_INFO_LUID";
    break;
  case UR_DEVICE_INFO_NODE_MASK:
    os << "UR_DEVICE_INFO_NODE_MASK";
    break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG_LONG:
    os << "UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG_LONG";
    break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG_LONG:
    os << "UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG_LONG";
    break;
  case UR_DEVICE_INFO_MAX_WORK_GROUPS:
    os << "UR_DEVICE_INFO_MAX_WORK_GROUPS";
    break;
  case UR_DEVICE_INFO_XE_STACK_COUNT:
    os << "UR_DEVICE_INFO_XE_STACK_COUNT";
    break;
  case UR_DEVICE_INFO_XE_REGIONS_PER_STACK:
    os << "UR_DEVICE_INFO_XE_REGIONS_PER_STACK";
    break;
  case UR_DEVICE_INFO_XE_CLUSTERS_PER_REGION:
    os << "UR_DEVICE_INFO_XE_CLUSTERS_PER_REGION";
    break;
  case UR_DEVICE_INFO_XE_CORES_PER_CLUSTER:
    os << "UR_DEVICE_INFO_XE_CORES_PER_CLUSTER";
    break;
  case UR_DEVICE_INFO_EUS_PER_XE_CORE:
    os << "UR_DEVICE_INFO_EUS_PER_XE_CORE";
    break;
  case UR_DEVICE_INFO_MAX_LANES_PER_HW_THREAD:
    os << "UR_DEVICE_INFO_MAX_LANES_PER_HW_THREAD";
    break;
  case UR_DEVICE_INFO_IGCA_TARGET:
    os << "UR_DEVICE_INFO_IGCA_TARGET";
    break;
  case UR_DEVICE_INFO_IGCA_FEATURE_SET:
    os << "UR_DEVICE_INFO_IGCA_FEATURE_SET";
    break;
  case UR_DEVICE_INFO_FP16_ATOMIC:
    os << "UR_DEVICE_INFO_FP16_ATOMIC";
    break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_COMMAND_BUFFER_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_UPDATE_CAPABILITIES_EXP:
    os << "UR_DEVICE_INFO_COMMAND_BUFFER_UPDATE_CAPABILITIES_EXP";
    break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_EVENT_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_COMMAND_BUFFER_EVENT_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_SUBGRAPH_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_COMMAND_BUFFER_SUBGRAPH_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SHARED_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_SHARED_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_1D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_1D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_2D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_2D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_IMAGE_PITCH_ALIGN_EXP:
    os << "UR_DEVICE_INFO_IMAGE_PITCH_ALIGN_EXP";
    break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_WIDTH_EXP:
    os << "UR_DEVICE_INFO_MAX_IMAGE_LINEAR_WIDTH_EXP";
    break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_HEIGHT_EXP:
    os << "UR_DEVICE_INFO_MAX_IMAGE_LINEAR_HEIGHT_EXP";
    break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_PITCH_EXP:
    os << "UR_DEVICE_INFO_MAX_IMAGE_LINEAR_PITCH_EXP";
    break;
  case UR_DEVICE_INFO_MIPMAP_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_MIPMAP_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_MIPMAP_ANISOTROPY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_MIPMAP_ANISOTROPY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_MIPMAP_MAX_ANISOTROPY_EXP:
    os << "UR_DEVICE_INFO_MIPMAP_MAX_ANISOTROPY_EXP";
    break;
  case UR_DEVICE_INFO_MIPMAP_LEVEL_REFERENCE_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_MIPMAP_LEVEL_REFERENCE_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_EXTERNAL_MEMORY_IMPORT_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_EXTERNAL_MEMORY_IMPORT_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_EXTERNAL_SEMAPHORE_IMPORT_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_EXTERNAL_SEMAPHORE_IMPORT_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_CUBEMAP_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_CUBEMAP_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_CUBEMAP_SEAMLESS_FILTERING_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_CUBEMAP_SEAMLESS_FILTERING_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_3D_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_3D_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_TIMESTAMP_RECORDING_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_TIMESTAMP_RECORDING_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_IMAGE_ARRAY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_IMAGE_ARRAY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_UNIQUE_ADDRESSING_PER_DIM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_UNIQUE_ADDRESSING_PER_DIM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLE_1D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLE_1D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLE_2D_USM_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_SAMPLE_2D_USM_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_GATHER_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_GATHER_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SRGB_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_BINDLESS_IMAGES_SRGB_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_ENQUEUE_NATIVE_COMMAND_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_ENQUEUE_NATIVE_COMMAND_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_LOW_POWER_EVENTS_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_LOW_POWER_EVENTS_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_2D_BLOCK_ARRAY_CAPABILITIES_EXP:
    os << "UR_DEVICE_INFO_2D_BLOCK_ARRAY_CAPABILITIES_EXP";
    break;
  case UR_DEVICE_INFO_IPC_MEMORY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_IPC_MEMORY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_IPC_PHYSICAL_MEMORY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_IPC_PHYSICAL_MEMORY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_REUSABLE_EVENTS_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_REUSABLE_EVENTS_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_IPC_EVENT_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_IPC_EVENT_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_ASYNC_USM_ALLOCATIONS_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_ASYNC_USM_ALLOCATIONS_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_CLOCK_SUB_GROUP_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_CLOCK_SUB_GROUP_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_CLOCK_WORK_GROUP_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_CLOCK_WORK_GROUP_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_CLOCK_DEVICE_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_CLOCK_DEVICE_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_IS_INTEGRATED_GPU:
    os << "UR_DEVICE_INFO_IS_INTEGRATED_GPU";
    break;
  case UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_GRAPH_EXTERNAL_EVENTS_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_GRAPH_EXTERNAL_EVENTS_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_USM_HOST_ALLOC_REGISTER_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_USM_HOST_ALLOC_REGISTER_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_PER_EVENT_PROFILING_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_PER_EVENT_PROFILING_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_QUEUE_PRIORITY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_HIGHEST_EXP:
    os << "UR_DEVICE_INFO_QUEUE_PRIORITY_HIGHEST_EXP";
    break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_LOWEST_EXP:
    os << "UR_DEVICE_INFO_QUEUE_PRIORITY_LOWEST_EXP";
    break;
  case UR_DEVICE_INFO_ADDRESS_RANGE_EXPORT_TYPES_EXP:
    os << "UR_DEVICE_INFO_ADDRESS_RANGE_EXPORT_TYPES_EXP";
    break;
  case UR_DEVICE_INFO_USM_POOLING_DISABLED_EXP:
    os << "UR_DEVICE_INFO_USM_POOLING_DISABLED_EXP";
    break;
  case UR_DEVICE_INFO_USM_P2P_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_USM_P2P_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_MULTI_DEVICE_COMPILE_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_MULTI_DEVICE_COMPILE_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_DEVICE_WAIT_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_DEVICE_WAIT_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_DYNAMIC_LINK_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_DYNAMIC_LINK_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_USM_CONTEXT_MEMCPY_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_USM_CONTEXT_MEMCPY_SUPPORT_EXP";
    break;
  case UR_DEVICE_INFO_MEMORY_EXPORT_EXPORTABLE_DEVICE_MEM_EXP:
    os << "UR_DEVICE_INFO_MEMORY_EXPORT_EXPORTABLE_DEVICE_MEM_EXP";
    break;
  case UR_DEVICE_INFO_ENQUEUE_HOST_TASK_SUPPORT_EXP:
    os << "UR_DEVICE_INFO_ENQUEUE_HOST_TASK_SUPPORT_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_device_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_DEVICE_INFO_TYPE: {
    const ur_device_type_t *tptr = (const ur_device_type_t *)ptr;
    if (sizeof(ur_device_type_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_type_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_VENDOR_ID: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_DEVICE_ID: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_COMPUTE_UNITS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_WORK_ITEM_DIMENSIONS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_WORK_ITEM_SIZES: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_MAX_WORK_GROUP_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_SINGLE_FP_CONFIG: {
    const ur_device_fp_capability_flags_t *tptr =
        (const ur_device_fp_capability_flags_t *)ptr;
    if (sizeof(ur_device_fp_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_fp_capability_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_fp_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_HALF_FP_CONFIG: {
    const ur_device_fp_capability_flags_t *tptr =
        (const ur_device_fp_capability_flags_t *)ptr;
    if (sizeof(ur_device_fp_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_fp_capability_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_fp_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_DOUBLE_FP_CONFIG: {
    const ur_device_fp_capability_flags_t *tptr =
        (const ur_device_fp_capability_flags_t *)ptr;
    if (sizeof(ur_device_fp_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_fp_capability_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_fp_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_PROPERTIES: {
    const ur_queue_flags_t *tptr = (const ur_queue_flags_t *)ptr;
    if (sizeof(ur_queue_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_queue_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_CHAR: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_SHORT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_INT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_FLOAT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_DOUBLE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_HALF: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_CHAR: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_SHORT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_INT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_FLOAT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_DOUBLE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_HALF: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_CLOCK_FREQUENCY: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MEMORY_CLOCK_RATE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ADDRESS_BITS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_MEM_ALLOC_SIZE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_READ_IMAGE_ARGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_WRITE_IMAGE_ARGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_READ_WRITE_IMAGE_ARGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE2D_MAX_WIDTH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE2D_MAX_HEIGHT: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_WIDTH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_HEIGHT: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE3D_MAX_DEPTH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_MAX_BUFFER_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_MAX_ARRAY_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_SAMPLERS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_PARAMETER_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MEM_BASE_ADDR_ALIGN: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHE_TYPE: {
    const ur_device_mem_cache_type_t *tptr =
        (const ur_device_mem_cache_type_t *)ptr;
    if (sizeof(ur_device_mem_cache_type_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_mem_cache_type_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHELINE_SIZE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_MEM_CACHE_SIZE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_MEM_SIZE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_MEM_FREE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_CONSTANT_BUFFER_SIZE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_CONSTANT_ARGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_LOCAL_MEM_TYPE: {
    const ur_device_local_mem_type_t *tptr =
        (const ur_device_local_mem_type_t *)ptr;
    if (sizeof(ur_device_local_mem_type_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_local_mem_type_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_LOCAL_MEM_SIZE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ERROR_CORRECTION_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_HOST_UNIFIED_MEMORY: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PROFILING_TIMER_RESOLUTION: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ENDIAN_LITTLE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_AVAILABLE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMPILER_AVAILABLE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_LINKER_AVAILABLE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_EXECUTION_CAPABILITIES: {
    const ur_device_exec_capability_flags_t *tptr =
        (const ur_device_exec_capability_flags_t *)ptr;
    if (sizeof(ur_device_exec_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_exec_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_exec_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_ON_DEVICE_PROPERTIES: {
    const ur_queue_flags_t *tptr = (const ur_queue_flags_t *)ptr;
    if (sizeof(ur_queue_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_queue_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_ON_HOST_PROPERTIES: {
    const ur_queue_flags_t *tptr = (const ur_queue_flags_t *)ptr;
    if (sizeof(ur_queue_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_queue_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_BUILT_IN_KERNELS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_PLATFORM: {
    const ur_platform_handle_t *tptr = (const ur_platform_handle_t *)ptr;
    if (sizeof(ur_platform_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_platform_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IL_VERSION: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_NAME: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_VENDOR: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_DRIVER_VERSION: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_PROFILE: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_VERSION: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_BACKEND_RUNTIME_VERSION: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_EXTENSIONS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_PRINTF_BUFFER_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_INTEROP_USER_SYNC: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PARENT_DEVICE: {
    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    if (sizeof(ur_device_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_SUPPORTED_PARTITIONS: {

    const ur_device_partition_t *tptr = (const ur_device_partition_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(ur_device_partition_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_PARTITION_MAX_SUB_DEVICES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PARTITION_AFFINITY_DOMAIN: {
    const ur_device_affinity_domain_flags_t *tptr =
        (const ur_device_affinity_domain_flags_t *)ptr;
    if (sizeof(ur_device_affinity_domain_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_affinity_domain_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_affinity_domain_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_PARTITION_TYPE: {

    const ur_device_partition_property_t *tptr =
        (const ur_device_partition_property_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(ur_device_partition_property_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_MAX_NUM_SUB_GROUPS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_SUB_GROUP_SIZES_INTEL: {

    const uint32_t *tptr = (const uint32_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(uint32_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_USM_HOST_SUPPORT: {
    const ur_device_usm_access_capability_flags_t *tptr =
        (const ur_device_usm_access_capability_flags_t *)ptr;
    if (sizeof(ur_device_usm_access_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_usm_access_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_usm_access_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_DEVICE_SUPPORT: {
    const ur_device_usm_access_capability_flags_t *tptr =
        (const ur_device_usm_access_capability_flags_t *)ptr;
    if (sizeof(ur_device_usm_access_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_usm_access_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_usm_access_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_SINGLE_SHARED_SUPPORT: {
    const ur_device_usm_access_capability_flags_t *tptr =
        (const ur_device_usm_access_capability_flags_t *)ptr;
    if (sizeof(ur_device_usm_access_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_usm_access_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_usm_access_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_CROSS_SHARED_SUPPORT: {
    const ur_device_usm_access_capability_flags_t *tptr =
        (const ur_device_usm_access_capability_flags_t *)ptr;
    if (sizeof(ur_device_usm_access_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_usm_access_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_usm_access_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_SYSTEM_SHARED_SUPPORT: {
    const ur_device_usm_access_capability_flags_t *tptr =
        (const ur_device_usm_access_capability_flags_t *)ptr;
    if (sizeof(ur_device_usm_access_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_usm_access_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_usm_access_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_UUID: {

    const uint8_t *tptr = (const uint8_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(uint8_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << static_cast<int>(tptr[i]);
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_PCI_ADDRESS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_DEVICE_INFO_GPU_EU_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GPU_EU_SIMD_WIDTH: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GPU_EU_SLICES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GPU_EU_COUNT_PER_SUBSLICE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GPU_SUBSLICES_PER_SLICE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GPU_HW_THREADS_PER_EU: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_MEMORY_BANDWIDTH: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_SRGB: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BUILD_ON_SUBDEVICE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ATOMIC_64: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ATOMIC_MEMORY_ORDER_CAPABILITIES: {
    const ur_memory_order_capability_flags_t *tptr =
        (const ur_memory_order_capability_flags_t *)ptr;
    if (sizeof(ur_memory_order_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_memory_order_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_memory_order_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_ATOMIC_MEMORY_SCOPE_CAPABILITIES: {
    const ur_memory_scope_capability_flags_t *tptr =
        (const ur_memory_scope_capability_flags_t *)ptr;
    if (sizeof(ur_memory_scope_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_memory_scope_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_memory_scope_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_ATOMIC_FENCE_ORDER_CAPABILITIES: {
    const ur_memory_order_capability_flags_t *tptr =
        (const ur_memory_order_capability_flags_t *)ptr;
    if (sizeof(ur_memory_order_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_memory_order_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_memory_order_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_ATOMIC_FENCE_SCOPE_CAPABILITIES: {
    const ur_memory_scope_capability_flags_t *tptr =
        (const ur_memory_scope_capability_flags_t *)ptr;
    if (sizeof(ur_memory_scope_capability_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_memory_scope_capability_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_memory_scope_capability_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_COMPUTE_QUEUE_INDICES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_KERNEL_SET_SPECIALIZATION_CONSTANTS: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MEMORY_BUS_WIDTH: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_WORK_GROUPS_3D: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_ASYNC_BARRIER: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MEM_CHANNEL_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_HOST_PIPE_READ_WRITE_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_REGISTERS_PER_WORK_GROUP: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IP_VERSION: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_VIRTUAL_MEMORY_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ESIMD_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMPONENT_DEVICES: {

    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(ur_device_handle_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, tptr[i]);
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_COMPOSITE_DEVICE: {
    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    if (sizeof(ur_device_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_GLOBAL_VARIABLE_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_POOL_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NUM_COMPUTE_UNITS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PROGRAM_SET_SPECIALIZATION_CONSTANTS: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_USE_NATIVE_ASSERT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CURRENT_CLOCK_THROTTLE_REASONS: {
    const ur_device_throttle_reasons_flags_t *tptr =
        (const ur_device_throttle_reasons_flags_t *)ptr;
    if (sizeof(ur_device_throttle_reasons_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_throttle_reasons_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_throttle_reasons_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_FAN_SPEED: {
    const int32_t *tptr = (const int32_t *)ptr;
    if (sizeof(int32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MIN_POWER_LIMIT: {
    const int32_t *tptr = (const int32_t *)ptr;
    if (sizeof(int32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_POWER_LIMIT: {
    const int32_t *tptr = (const int32_t *)ptr;
    if (sizeof(int32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BFLOAT16_CONVERSIONS_NATIVE: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_KERNEL_LAUNCH_CAPABILITIES: {
    const ur_kernel_launch_properties_flags_t *tptr =
        (const ur_kernel_launch_properties_flags_t *)ptr;
    if (sizeof(ur_kernel_launch_properties_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_kernel_launch_properties_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_kernel_launch_properties_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_LUID: {

    const uint8_t *tptr = (const uint8_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(uint8_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << static_cast<int>(tptr[i]);
    }
    os << "}";
  } break;
  case UR_DEVICE_INFO_NODE_MASK: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PREFERRED_VECTOR_WIDTH_LONG_LONG: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_NATIVE_VECTOR_WIDTH_LONG_LONG: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_WORK_GROUPS: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_XE_STACK_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_XE_REGIONS_PER_STACK: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_XE_CLUSTERS_PER_REGION: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_XE_CORES_PER_CLUSTER: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_EUS_PER_XE_CORE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_LANES_PER_HW_THREAD: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IGCA_TARGET: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IGCA_FEATURE_SET: {
    const ur_device_igca_feature_flags_t *tptr =
        (const ur_device_igca_feature_flags_t *)ptr;
    if (sizeof(ur_device_igca_feature_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_igca_feature_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_igca_feature_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_FP16_ATOMIC: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_UPDATE_CAPABILITIES_EXP: {
    const ur_device_command_buffer_update_capability_flags_t *tptr =
        (const ur_device_command_buffer_update_capability_flags_t *)ptr;
    if (sizeof(ur_device_command_buffer_update_capability_flags_t) > size) {
      os << "invalid size (is: " << size << ", expected: >="
         << sizeof(ur_device_command_buffer_update_capability_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_device_command_buffer_update_capability_flag_t>(
        os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_EVENT_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_COMMAND_BUFFER_SUBGRAPH_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SHARED_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_1D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_2D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_PITCH_ALIGN_EXP: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_WIDTH_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_HEIGHT_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MAX_IMAGE_LINEAR_PITCH_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MIPMAP_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MIPMAP_ANISOTROPY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MIPMAP_MAX_ANISOTROPY_EXP: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MIPMAP_LEVEL_REFERENCE_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_EXTERNAL_MEMORY_IMPORT_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_EXTERNAL_SEMAPHORE_IMPORT_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CUBEMAP_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CUBEMAP_SEAMLESS_FILTERING_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_1D_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_2D_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLED_IMAGE_FETCH_3D_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_TIMESTAMP_RECORDING_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IMAGE_ARRAY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_UNIQUE_ADDRESSING_PER_DIM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLE_1D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_SAMPLE_2D_USM_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_GATHER_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_BINDLESS_IMAGES_SRGB_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ENQUEUE_NATIVE_COMMAND_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_LOW_POWER_EVENTS_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_2D_BLOCK_ARRAY_CAPABILITIES_EXP: {
    const ur_exp_device_2d_block_array_capability_flags_t *tptr =
        (const ur_exp_device_2d_block_array_capability_flags_t *)ptr;
    if (sizeof(ur_exp_device_2d_block_array_capability_flags_t) > size) {
      os << "invalid size (is: " << size << ", expected: >="
         << sizeof(ur_exp_device_2d_block_array_capability_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_exp_device_2d_block_array_capability_flag_t>(
        os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_IPC_MEMORY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IPC_PHYSICAL_MEMORY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_REUSABLE_EVENTS_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IPC_EVENT_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ASYNC_USM_ALLOCATIONS_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CLOCK_SUB_GROUP_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CLOCK_WORK_GROUP_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_CLOCK_DEVICE_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_IS_INTEGRATED_GPU: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GRAPH_RECORD_AND_REPLAY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_GRAPH_EXTERNAL_EVENTS_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_HOST_ALLOC_REGISTER_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_PER_EVENT_PROFILING_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_HIGHEST_EXP: {
    const int32_t *tptr = (const int32_t *)ptr;
    if (sizeof(int32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_QUEUE_PRIORITY_LOWEST_EXP: {
    const int32_t *tptr = (const int32_t *)ptr;
    if (sizeof(int32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ADDRESS_RANGE_EXPORT_TYPES_EXP: {
    const ur_exp_address_range_export_type_flags_t *tptr =
        (const ur_exp_address_range_export_type_flags_t *)ptr;
    if (sizeof(ur_exp_address_range_export_type_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_exp_address_range_export_type_flags_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_exp_address_range_export_type_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_POOLING_DISABLED_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_P2P_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MULTI_DEVICE_COMPILE_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_DEVICE_WAIT_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_DYNAMIC_LINK_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_USM_CONTEXT_MEMCPY_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_MEMORY_EXPORT_EXPORTABLE_DEVICE_MEM_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_DEVICE_INFO_ENQUEUE_HOST_TASK_SUPPORT_EXP: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_affinity_domain_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_affinity_domain_flag_t value) {
  switch (value) {
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA";
    break;
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE";
    break;
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE";
    break;
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE";
    break;
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE";
    break;
  case UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE:
    os << "UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_affinity_domain_flag_t flag
template <>
inline ur_result_t printFlag<ur_device_affinity_domain_flag_t>(std::ostream &os,
                                                               uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_NUMA;
  }

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_L4_CACHE;
  }

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_L3_CACHE;
  }

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_L2_CACHE;
  }

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_L1_CACHE;
  }

  if ((val & UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE) ==
      (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE) {
    val ^= (uint32_t)UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_AFFINITY_DOMAIN_FLAG_NEXT_PARTITIONABLE;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_partition_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_partition_t value) {
  switch (value) {
  case UR_DEVICE_PARTITION_EQUALLY:
    os << "UR_DEVICE_PARTITION_EQUALLY";
    break;
  case UR_DEVICE_PARTITION_BY_COUNTS:
    os << "UR_DEVICE_PARTITION_BY_COUNTS";
    break;
  case UR_DEVICE_PARTITION_BY_AFFINITY_DOMAIN:
    os << "UR_DEVICE_PARTITION_BY_AFFINITY_DOMAIN";
    break;
  case UR_DEVICE_PARTITION_BY_CSLICE:
    os << "UR_DEVICE_PARTITION_BY_CSLICE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {

///////////////////////////////////////////////////////////////////////////////
// @brief Print ur_device_partition_value_t union
inline ur_result_t printUnion(std::ostream &os,
                              const union ur_device_partition_value_t params,
                              const enum ur_device_partition_t tag) {
  os << "(union ur_device_partition_value_t){";

  switch (tag) {
  case UR_DEVICE_PARTITION_EQUALLY:

    os << ".equally = ";

    os << (params.equally);

    break;
  case UR_DEVICE_PARTITION_BY_COUNTS:

    os << ".count = ";

    os << (params.count);

    break;
  case UR_DEVICE_PARTITION_BY_AFFINITY_DOMAIN:

    os << ".affinity_domain = ";

    ur::details::printFlag<ur_device_affinity_domain_flag_t>(
        os, (params.affinity_domain));

    break;
  default:
    os << "<unknown>";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  os << "}";
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_partition_property_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_device_partition_property_t params) {
  os << "(struct ur_device_partition_property_t){";

  os << ".type = ";

  os << (params.type);

  os << ", ";
  os << ".value = ";
  ur::details::printUnion(os, (params.value), params.type);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_partition_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_device_partition_properties_t params) {
  os << "(struct ur_device_partition_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, (params.pProperties));

  os << ", ";
  os << ".PropCount = ";

  os << (params.PropCount);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_fp_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_fp_capability_flag_t value) {
  switch (value) {
  case UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_DENORM:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_DENORM";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_FMA:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_FMA";
    break;
  case UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT:
    os << "UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_fp_capability_flag_t flag
template <>
inline ur_result_t printFlag<ur_device_fp_capability_flag_t>(std::ostream &os,
                                                             uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_INF_NAN;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_DENORM) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_DENORM) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_DENORM;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_DENORM;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_FMA) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_FMA) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_FMA;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_FMA;
  }

  if ((val & UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT) ==
      (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT) {
    val ^= (uint32_t)UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_FP_CAPABILITY_FLAG_SOFT_FLOAT;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_mem_cache_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_mem_cache_type_t value) {
  switch (value) {
  case UR_DEVICE_MEM_CACHE_TYPE_NONE:
    os << "UR_DEVICE_MEM_CACHE_TYPE_NONE";
    break;
  case UR_DEVICE_MEM_CACHE_TYPE_READ_ONLY_CACHE:
    os << "UR_DEVICE_MEM_CACHE_TYPE_READ_ONLY_CACHE";
    break;
  case UR_DEVICE_MEM_CACHE_TYPE_READ_WRITE_CACHE:
    os << "UR_DEVICE_MEM_CACHE_TYPE_READ_WRITE_CACHE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_local_mem_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_local_mem_type_t value) {
  switch (value) {
  case UR_DEVICE_LOCAL_MEM_TYPE_NONE:
    os << "UR_DEVICE_LOCAL_MEM_TYPE_NONE";
    break;
  case UR_DEVICE_LOCAL_MEM_TYPE_LOCAL:
    os << "UR_DEVICE_LOCAL_MEM_TYPE_LOCAL";
    break;
  case UR_DEVICE_LOCAL_MEM_TYPE_GLOBAL:
    os << "UR_DEVICE_LOCAL_MEM_TYPE_GLOBAL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_exec_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_exec_capability_flag_t value) {
  switch (value) {
  case UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL:
    os << "UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL";
    break;
  case UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL:
    os << "UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_exec_capability_flag_t flag
template <>
inline ur_result_t printFlag<ur_device_exec_capability_flag_t>(std::ostream &os,
                                                               uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL) ==
      (uint32_t)UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL) {
    val ^= (uint32_t)UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_EXEC_CAPABILITY_FLAG_KERNEL;
  }

  if ((val & UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL) ==
      (uint32_t)UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL) {
    val ^= (uint32_t)UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_EXEC_CAPABILITY_FLAG_NATIVE_KERNEL;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_device_native_properties_t params) {
  os << "(struct ur_device_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_memory_order_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_memory_order_capability_flag_t value) {
  switch (value) {
  case UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED:
    os << "UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED";
    break;
  case UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE:
    os << "UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE";
    break;
  case UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE:
    os << "UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE";
    break;
  case UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL:
    os << "UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL";
    break;
  case UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST:
    os << "UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_memory_order_capability_flag_t flag
template <>
inline ur_result_t
printFlag<ur_memory_order_capability_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED) ==
      (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED) {
    val ^= (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_ORDER_CAPABILITY_FLAG_RELAXED;
  }

  if ((val & UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE) ==
      (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE) {
    val ^= (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQUIRE;
  }

  if ((val & UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE) ==
      (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE) {
    val ^= (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_ORDER_CAPABILITY_FLAG_RELEASE;
  }

  if ((val & UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL) ==
      (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL) {
    val ^= (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_ORDER_CAPABILITY_FLAG_ACQ_REL;
  }

  if ((val & UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST) ==
      (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST) {
    val ^= (uint32_t)UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_ORDER_CAPABILITY_FLAG_SEQ_CST;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_memory_scope_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_memory_scope_capability_flag_t value) {
  switch (value) {
  case UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM:
    os << "UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM";
    break;
  case UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP:
    os << "UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP";
    break;
  case UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP:
    os << "UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP";
    break;
  case UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE:
    os << "UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE";
    break;
  case UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM:
    os << "UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_memory_scope_capability_flag_t flag
template <>
inline ur_result_t
printFlag<ur_memory_scope_capability_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM) ==
      (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM) {
    val ^= (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_ITEM;
  }

  if ((val & UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP) ==
      (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP) {
    val ^= (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_SCOPE_CAPABILITY_FLAG_SUB_GROUP;
  }

  if ((val & UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP) ==
      (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP) {
    val ^= (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_SCOPE_CAPABILITY_FLAG_WORK_GROUP;
  }

  if ((val & UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE) ==
      (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE) {
    val ^= (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_SCOPE_CAPABILITY_FLAG_DEVICE;
  }

  if ((val & UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM) ==
      (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM) {
    val ^= (uint32_t)UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEMORY_SCOPE_CAPABILITY_FLAG_SYSTEM;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_usm_access_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_device_usm_access_capability_flag_t value) {
  switch (value) {
  case UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS:
    os << "UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS";
    break;
  case UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS:
    os << "UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS";
    break;
  case UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS:
    os << "UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS";
    break;
  case UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS:
    os << "UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_usm_access_capability_flag_t flag
template <>
inline ur_result_t
printFlag<ur_device_usm_access_capability_flag_t>(std::ostream &os,
                                                  uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS) ==
      (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS) {
    val ^= (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ACCESS;
  }

  if ((val & UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS) ==
      (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS) {
    val ^= (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_ACCESS;
  }

  if ((val & UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS) ==
      (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS) {
    val ^= (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_CONCURRENT_ACCESS;
  }

  if ((val & UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS) ==
      (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS) {
    val ^=
        (uint32_t)UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_USM_ACCESS_CAPABILITY_FLAG_ATOMIC_CONCURRENT_ACCESS;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_throttle_reasons_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_throttle_reasons_flag_t value) {
  switch (value) {
  case UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE";
    break;
  case UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER:
    os << "UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_throttle_reasons_flag_t flag
template <>
inline ur_result_t
printFlag<ur_device_throttle_reasons_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_POWER_CAP;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_CURRENT_LIMIT;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_THERMAL_LIMIT;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_PSU_ALERT;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_SW_RANGE;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_HW_RANGE;
  }

  if ((val & UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER) ==
      (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER) {
    val ^= (uint32_t)UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_THROTTLE_REASONS_FLAG_OTHER;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_igca_feature_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_device_igca_feature_flag_t value) {
  switch (value) {
  case UR_DEVICE_IGCA_FEATURE_FLAG_RENDER:
    os << "UR_DEVICE_IGCA_FEATURE_FLAG_RENDER";
    break;
  case UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE:
    os << "UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_igca_feature_flag_t flag
template <>
inline ur_result_t printFlag<ur_device_igca_feature_flag_t>(std::ostream &os,
                                                            uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_DEVICE_IGCA_FEATURE_FLAG_RENDER) ==
      (uint32_t)UR_DEVICE_IGCA_FEATURE_FLAG_RENDER) {
    val ^= (uint32_t)UR_DEVICE_IGCA_FEATURE_FLAG_RENDER;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_IGCA_FEATURE_FLAG_RENDER;
  }

  if ((val & UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE) ==
      (uint32_t)UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE) {
    val ^= (uint32_t)UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_IGCA_FEATURE_FLAG_COMPUTE;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_launch_properties_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_launch_properties_flag_t value) {
  switch (value) {
  case UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE:
    os << "UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE";
    break;
  case UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION:
    os << "UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION";
    break;
  case UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY:
    os << "UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY";
    break;
  case UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE:
    os << "UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_launch_properties_flag_t flag
template <>
inline ur_result_t
printFlag<ur_kernel_launch_properties_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE) ==
      (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE) {
    val ^= (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_PROPERTIES_FLAG_COOPERATIVE;
  }

  if ((val & UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION) ==
      (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION) {
    val ^= (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_PROPERTIES_FLAG_CLUSTER_DIMENSION;
  }

  if ((val & UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY) ==
      (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY) {
    val ^= (uint32_t)UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_PROPERTIES_FLAG_WORK_GROUP_MEMORY;
  }

  if ((val & UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE) ==
      (uint32_t)
          UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE) {
    val ^= (uint32_t)
        UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_PROPERTIES_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_context_flag_t value) {
  switch (value) {
  case UR_CONTEXT_FLAG_TBD:
    os << "UR_CONTEXT_FLAG_TBD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_context_flag_t flag
template <>
inline ur_result_t printFlag<ur_context_flag_t>(std::ostream &os,
                                                uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_CONTEXT_FLAG_TBD) == (uint32_t)UR_CONTEXT_FLAG_TBD) {
    val ^= (uint32_t)UR_CONTEXT_FLAG_TBD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_CONTEXT_FLAG_TBD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_context_properties_t params) {
  os << "(struct ur_context_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_context_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_context_info_t value) {
  switch (value) {
  case UR_CONTEXT_INFO_NUM_DEVICES:
    os << "UR_CONTEXT_INFO_NUM_DEVICES";
    break;
  case UR_CONTEXT_INFO_DEVICES:
    os << "UR_CONTEXT_INFO_DEVICES";
    break;
  case UR_CONTEXT_INFO_REFERENCE_COUNT:
    os << "UR_CONTEXT_INFO_REFERENCE_COUNT";
    break;
  case UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT:
    os << "UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT";
    break;
  case UR_CONTEXT_INFO_USM_FILL2D_SUPPORT:
    os << "UR_CONTEXT_INFO_USM_FILL2D_SUPPORT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_context_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_context_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_CONTEXT_INFO_NUM_DEVICES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_CONTEXT_INFO_DEVICES: {

    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(ur_device_handle_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, tptr[i]);
    }
    os << "}";
  } break;
  case UR_CONTEXT_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_CONTEXT_INFO_USM_MEMCPY2D_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_CONTEXT_INFO_USM_FILL2D_SUPPORT: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_context_native_properties_t params) {
  os << "(struct ur_context_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_flag_t value) {
  switch (value) {
  case UR_MEM_FLAG_READ_WRITE:
    os << "UR_MEM_FLAG_READ_WRITE";
    break;
  case UR_MEM_FLAG_WRITE_ONLY:
    os << "UR_MEM_FLAG_WRITE_ONLY";
    break;
  case UR_MEM_FLAG_READ_ONLY:
    os << "UR_MEM_FLAG_READ_ONLY";
    break;
  case UR_MEM_FLAG_USE_HOST_POINTER:
    os << "UR_MEM_FLAG_USE_HOST_POINTER";
    break;
  case UR_MEM_FLAG_ALLOC_HOST_POINTER:
    os << "UR_MEM_FLAG_ALLOC_HOST_POINTER";
    break;
  case UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER:
    os << "UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_mem_flag_t flag
template <>
inline ur_result_t printFlag<ur_mem_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_MEM_FLAG_READ_WRITE) == (uint32_t)UR_MEM_FLAG_READ_WRITE) {
    val ^= (uint32_t)UR_MEM_FLAG_READ_WRITE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_READ_WRITE;
  }

  if ((val & UR_MEM_FLAG_WRITE_ONLY) == (uint32_t)UR_MEM_FLAG_WRITE_ONLY) {
    val ^= (uint32_t)UR_MEM_FLAG_WRITE_ONLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_WRITE_ONLY;
  }

  if ((val & UR_MEM_FLAG_READ_ONLY) == (uint32_t)UR_MEM_FLAG_READ_ONLY) {
    val ^= (uint32_t)UR_MEM_FLAG_READ_ONLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_READ_ONLY;
  }

  if ((val & UR_MEM_FLAG_USE_HOST_POINTER) ==
      (uint32_t)UR_MEM_FLAG_USE_HOST_POINTER) {
    val ^= (uint32_t)UR_MEM_FLAG_USE_HOST_POINTER;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_USE_HOST_POINTER;
  }

  if ((val & UR_MEM_FLAG_ALLOC_HOST_POINTER) ==
      (uint32_t)UR_MEM_FLAG_ALLOC_HOST_POINTER) {
    val ^= (uint32_t)UR_MEM_FLAG_ALLOC_HOST_POINTER;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_ALLOC_HOST_POINTER;
  }

  if ((val & UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER) ==
      (uint32_t)UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER) {
    val ^= (uint32_t)UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MEM_FLAG_ALLOC_COPY_HOST_POINTER;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_type_t value) {
  switch (value) {
  case UR_MEM_TYPE_IMAGE2D:
    os << "UR_MEM_TYPE_IMAGE2D";
    break;
  case UR_MEM_TYPE_IMAGE3D:
    os << "UR_MEM_TYPE_IMAGE3D";
    break;
  case UR_MEM_TYPE_IMAGE2D_ARRAY:
    os << "UR_MEM_TYPE_IMAGE2D_ARRAY";
    break;
  case UR_MEM_TYPE_IMAGE1D:
    os << "UR_MEM_TYPE_IMAGE1D";
    break;
  case UR_MEM_TYPE_IMAGE1D_ARRAY:
    os << "UR_MEM_TYPE_IMAGE1D_ARRAY";
    break;
  case UR_MEM_TYPE_IMAGE_CUBEMAP_EXP:
    os << "UR_MEM_TYPE_IMAGE_CUBEMAP_EXP";
    break;
  case UR_MEM_TYPE_IMAGE_GATHER_EXP:
    os << "UR_MEM_TYPE_IMAGE_GATHER_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_mem_info_t value) {
  switch (value) {
  case UR_MEM_INFO_SIZE:
    os << "UR_MEM_INFO_SIZE";
    break;
  case UR_MEM_INFO_CONTEXT:
    os << "UR_MEM_INFO_CONTEXT";
    break;
  case UR_MEM_INFO_REFERENCE_COUNT:
    os << "UR_MEM_INFO_REFERENCE_COUNT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_mem_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_mem_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_MEM_INFO_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_MEM_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_MEM_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_image_channel_order_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_image_channel_order_t value) {
  switch (value) {
  case UR_IMAGE_CHANNEL_ORDER_A:
    os << "UR_IMAGE_CHANNEL_ORDER_A";
    break;
  case UR_IMAGE_CHANNEL_ORDER_R:
    os << "UR_IMAGE_CHANNEL_ORDER_R";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RG:
    os << "UR_IMAGE_CHANNEL_ORDER_RG";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RA:
    os << "UR_IMAGE_CHANNEL_ORDER_RA";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGB:
    os << "UR_IMAGE_CHANNEL_ORDER_RGB";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGBA:
    os << "UR_IMAGE_CHANNEL_ORDER_RGBA";
    break;
  case UR_IMAGE_CHANNEL_ORDER_BGRA:
    os << "UR_IMAGE_CHANNEL_ORDER_BGRA";
    break;
  case UR_IMAGE_CHANNEL_ORDER_ARGB:
    os << "UR_IMAGE_CHANNEL_ORDER_ARGB";
    break;
  case UR_IMAGE_CHANNEL_ORDER_ABGR:
    os << "UR_IMAGE_CHANNEL_ORDER_ABGR";
    break;
  case UR_IMAGE_CHANNEL_ORDER_INTENSITY:
    os << "UR_IMAGE_CHANNEL_ORDER_INTENSITY";
    break;
  case UR_IMAGE_CHANNEL_ORDER_LUMINANCE:
    os << "UR_IMAGE_CHANNEL_ORDER_LUMINANCE";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RX:
    os << "UR_IMAGE_CHANNEL_ORDER_RX";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGX:
    os << "UR_IMAGE_CHANNEL_ORDER_RGX";
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGBX:
    os << "UR_IMAGE_CHANNEL_ORDER_RGBX";
    break;
  case UR_IMAGE_CHANNEL_ORDER_SRGBA:
    os << "UR_IMAGE_CHANNEL_ORDER_SRGBA";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_image_channel_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_image_channel_type_t value) {
  switch (value) {
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT8:
    os << "UR_IMAGE_CHANNEL_TYPE_SNORM_INT8";
    break;
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT16:
    os << "UR_IMAGE_CHANNEL_TYPE_SNORM_INT16";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT8:
    os << "UR_IMAGE_CHANNEL_TYPE_UNORM_INT8";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT16:
    os << "UR_IMAGE_CHANNEL_TYPE_UNORM_INT16";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_565:
    os << "UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_565";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_555:
    os << "UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_555";
    break;
  case UR_IMAGE_CHANNEL_TYPE_INT_101010:
    os << "UR_IMAGE_CHANNEL_TYPE_INT_101010";
    break;
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT8:
    os << "UR_IMAGE_CHANNEL_TYPE_SIGNED_INT8";
    break;
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT16:
    os << "UR_IMAGE_CHANNEL_TYPE_SIGNED_INT16";
    break;
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT32:
    os << "UR_IMAGE_CHANNEL_TYPE_SIGNED_INT32";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8:
    os << "UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16:
    os << "UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16";
    break;
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32:
    os << "UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32";
    break;
  case UR_IMAGE_CHANNEL_TYPE_HALF_FLOAT:
    os << "UR_IMAGE_CHANNEL_TYPE_HALF_FLOAT";
    break;
  case UR_IMAGE_CHANNEL_TYPE_FLOAT:
    os << "UR_IMAGE_CHANNEL_TYPE_FLOAT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_image_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_image_info_t value) {
  switch (value) {
  case UR_IMAGE_INFO_FORMAT:
    os << "UR_IMAGE_INFO_FORMAT";
    break;
  case UR_IMAGE_INFO_ELEMENT_SIZE:
    os << "UR_IMAGE_INFO_ELEMENT_SIZE";
    break;
  case UR_IMAGE_INFO_ROW_PITCH:
    os << "UR_IMAGE_INFO_ROW_PITCH";
    break;
  case UR_IMAGE_INFO_SLICE_PITCH:
    os << "UR_IMAGE_INFO_SLICE_PITCH";
    break;
  case UR_IMAGE_INFO_WIDTH:
    os << "UR_IMAGE_INFO_WIDTH";
    break;
  case UR_IMAGE_INFO_HEIGHT:
    os << "UR_IMAGE_INFO_HEIGHT";
    break;
  case UR_IMAGE_INFO_DEPTH:
    os << "UR_IMAGE_INFO_DEPTH";
    break;
  case UR_IMAGE_INFO_ARRAY_SIZE:
    os << "UR_IMAGE_INFO_ARRAY_SIZE";
    break;
  case UR_IMAGE_INFO_NUM_MIP_LEVELS:
    os << "UR_IMAGE_INFO_NUM_MIP_LEVELS";
    break;
  case UR_IMAGE_INFO_NUM_SAMPLES:
    os << "UR_IMAGE_INFO_NUM_SAMPLES";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_image_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_image_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_IMAGE_INFO_FORMAT: {
    const ur_image_format_t *tptr = (const ur_image_format_t *)ptr;
    if (sizeof(ur_image_format_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_image_format_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_ELEMENT_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_ROW_PITCH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_SLICE_PITCH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_WIDTH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_HEIGHT: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_DEPTH: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_ARRAY_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_NUM_MIP_LEVELS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_IMAGE_INFO_NUM_SAMPLES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_image_format_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_image_format_t params) {
  os << "(struct ur_image_format_t){";

  os << ".channelOrder = ";

  os << (params.channelOrder);

  os << ", ";
  os << ".channelType = ";

  os << (params.channelType);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_image_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_image_desc_t params) {
  os << "(struct ur_image_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".type = ";

  os << (params.type);

  os << ", ";
  os << ".width = ";

  os << (params.width);

  os << ", ";
  os << ".height = ";

  os << (params.height);

  os << ", ";
  os << ".depth = ";

  os << (params.depth);

  os << ", ";
  os << ".arraySize = ";

  os << (params.arraySize);

  os << ", ";
  os << ".rowPitch = ";

  os << (params.rowPitch);

  os << ", ";
  os << ".slicePitch = ";

  os << (params.slicePitch);

  os << ", ";
  os << ".numMipLevel = ";

  os << (params.numMipLevel);

  os << ", ";
  os << ".numSamples = ";

  os << (params.numSamples);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_buffer_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_buffer_properties_t params) {
  os << "(struct ur_buffer_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".pHost = ";

  ur::details::printPtr(os, (params.pHost));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_buffer_channel_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_buffer_channel_properties_t params) {
  os << "(struct ur_buffer_channel_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".channel = ";

  os << (params.channel);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_buffer_alloc_location_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_buffer_alloc_location_properties_t params) {
  os << "(struct ur_buffer_alloc_location_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".location = ";

  os << (params.location);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_alloc_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_mem_alloc_properties_t params) {
  os << "(struct ur_mem_alloc_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, (params.hDevice));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_buffer_region_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_buffer_region_t params) {
  os << "(struct ur_buffer_region_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".origin = ";

  os << (params.origin);

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_buffer_create_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_buffer_create_type_t value) {
  switch (value) {
  case UR_BUFFER_CREATE_TYPE_REGION:
    os << "UR_BUFFER_CREATE_TYPE_REGION";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_mem_native_properties_t params) {
  os << "(struct ur_mem_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_filter_mode_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_sampler_filter_mode_t value) {
  switch (value) {
  case UR_SAMPLER_FILTER_MODE_NEAREST:
    os << "UR_SAMPLER_FILTER_MODE_NEAREST";
    break;
  case UR_SAMPLER_FILTER_MODE_LINEAR:
    os << "UR_SAMPLER_FILTER_MODE_LINEAR";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_addressing_mode_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_sampler_addressing_mode_t value) {
  switch (value) {
  case UR_SAMPLER_ADDRESSING_MODE_NONE:
    os << "UR_SAMPLER_ADDRESSING_MODE_NONE";
    break;
  case UR_SAMPLER_ADDRESSING_MODE_CLAMP_TO_EDGE:
    os << "UR_SAMPLER_ADDRESSING_MODE_CLAMP_TO_EDGE";
    break;
  case UR_SAMPLER_ADDRESSING_MODE_CLAMP:
    os << "UR_SAMPLER_ADDRESSING_MODE_CLAMP";
    break;
  case UR_SAMPLER_ADDRESSING_MODE_REPEAT:
    os << "UR_SAMPLER_ADDRESSING_MODE_REPEAT";
    break;
  case UR_SAMPLER_ADDRESSING_MODE_MIRRORED_REPEAT:
    os << "UR_SAMPLER_ADDRESSING_MODE_MIRRORED_REPEAT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_sampler_info_t value) {
  switch (value) {
  case UR_SAMPLER_INFO_REFERENCE_COUNT:
    os << "UR_SAMPLER_INFO_REFERENCE_COUNT";
    break;
  case UR_SAMPLER_INFO_CONTEXT:
    os << "UR_SAMPLER_INFO_CONTEXT";
    break;
  case UR_SAMPLER_INFO_NORMALIZED_COORDS:
    os << "UR_SAMPLER_INFO_NORMALIZED_COORDS";
    break;
  case UR_SAMPLER_INFO_ADDRESSING_MODE:
    os << "UR_SAMPLER_INFO_ADDRESSING_MODE";
    break;
  case UR_SAMPLER_INFO_FILTER_MODE:
    os << "UR_SAMPLER_INFO_FILTER_MODE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_sampler_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_sampler_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_SAMPLER_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_SAMPLER_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_SAMPLER_INFO_NORMALIZED_COORDS: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_SAMPLER_INFO_ADDRESSING_MODE: {
    const ur_sampler_addressing_mode_t *tptr =
        (const ur_sampler_addressing_mode_t *)ptr;
    if (sizeof(ur_sampler_addressing_mode_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_sampler_addressing_mode_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_SAMPLER_INFO_FILTER_MODE: {
    const ur_sampler_filter_mode_t *tptr =
        (const ur_sampler_filter_mode_t *)ptr;
    if (sizeof(ur_sampler_filter_mode_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_sampler_filter_mode_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_sampler_desc_t params) {
  os << "(struct ur_sampler_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".normalizedCoords = ";

  os << (params.normalizedCoords);

  os << ", ";
  os << ".addressingMode = ";

  os << (params.addressingMode);

  os << ", ";
  os << ".filterMode = ";

  os << (params.filterMode);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_sampler_native_properties_t params) {
  os << "(struct ur_sampler_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_host_mem_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_host_mem_flag_t value) {
  switch (value) {
  case UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT:
    os << "UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_host_mem_flag_t flag
template <>
inline ur_result_t printFlag<ur_usm_host_mem_flag_t>(std::ostream &os,
                                                     uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT) ==
      (uint32_t)UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT) {
    val ^= (uint32_t)UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_HOST_MEM_FLAG_INITIAL_PLACEMENT;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_device_mem_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_device_mem_flag_t value) {
  switch (value) {
  case UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED:
    os << "UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED";
    break;
  case UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT:
    os << "UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT";
    break;
  case UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY:
    os << "UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_device_mem_flag_t flag
template <>
inline ur_result_t printFlag<ur_usm_device_mem_flag_t>(std::ostream &os,
                                                       uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED) ==
      (uint32_t)UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED) {
    val ^= (uint32_t)UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_DEVICE_MEM_FLAG_WRITE_COMBINED;
  }

  if ((val & UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT) ==
      (uint32_t)UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT) {
    val ^= (uint32_t)UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_DEVICE_MEM_FLAG_INITIAL_PLACEMENT;
  }

  if ((val & UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY) ==
      (uint32_t)UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY) {
    val ^= (uint32_t)UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_DEVICE_MEM_FLAG_DEVICE_READ_ONLY;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_pool_flag_t value) {
  switch (value) {
  case UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK:
    os << "UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK";
    break;
  case UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP:
    os << "UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP";
    break;
  case UR_USM_POOL_FLAG_READ_ONLY_EXP:
    os << "UR_USM_POOL_FLAG_READ_ONLY_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_pool_flag_t flag
template <>
inline ur_result_t printFlag<ur_usm_pool_flag_t>(std::ostream &os,
                                                 uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK) ==
      (uint32_t)UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK) {
    val ^= (uint32_t)UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_POOL_FLAG_ZERO_INITIALIZE_BLOCK;
  }

  if ((val & UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP) ==
      (uint32_t)UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP) {
    val ^= (uint32_t)UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_POOL_FLAG_USE_NATIVE_MEMORY_POOL_EXP;
  }

  if ((val & UR_USM_POOL_FLAG_READ_ONLY_EXP) ==
      (uint32_t)UR_USM_POOL_FLAG_READ_ONLY_EXP) {
    val ^= (uint32_t)UR_USM_POOL_FLAG_READ_ONLY_EXP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_POOL_FLAG_READ_ONLY_EXP;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_usm_type_t value) {
  switch (value) {
  case UR_USM_TYPE_UNKNOWN:
    os << "UR_USM_TYPE_UNKNOWN";
    break;
  case UR_USM_TYPE_HOST:
    os << "UR_USM_TYPE_HOST";
    break;
  case UR_USM_TYPE_DEVICE:
    os << "UR_USM_TYPE_DEVICE";
    break;
  case UR_USM_TYPE_SHARED:
    os << "UR_USM_TYPE_SHARED";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_alloc_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_alloc_info_t value) {
  switch (value) {
  case UR_USM_ALLOC_INFO_TYPE:
    os << "UR_USM_ALLOC_INFO_TYPE";
    break;
  case UR_USM_ALLOC_INFO_BASE_PTR:
    os << "UR_USM_ALLOC_INFO_BASE_PTR";
    break;
  case UR_USM_ALLOC_INFO_SIZE:
    os << "UR_USM_ALLOC_INFO_SIZE";
    break;
  case UR_USM_ALLOC_INFO_DEVICE:
    os << "UR_USM_ALLOC_INFO_DEVICE";
    break;
  case UR_USM_ALLOC_INFO_POOL:
    os << "UR_USM_ALLOC_INFO_POOL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_alloc_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_usm_alloc_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_USM_ALLOC_INFO_TYPE: {
    const ur_usm_type_t *tptr = (const ur_usm_type_t *)ptr;
    if (sizeof(ur_usm_type_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_usm_type_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_ALLOC_INFO_BASE_PTR: {
    const void *const *tptr = (const void *const *)ptr;
    if (sizeof(void *) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(void *)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_ALLOC_INFO_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_ALLOC_INFO_DEVICE: {
    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    if (sizeof(ur_device_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_USM_ALLOC_INFO_POOL: {
    const ur_usm_pool_handle_t *tptr = (const ur_usm_pool_handle_t *)ptr;
    if (sizeof(ur_usm_pool_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_usm_pool_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_advice_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_advice_flag_t value) {
  switch (value) {
  case UR_USM_ADVICE_FLAG_DEFAULT:
    os << "UR_USM_ADVICE_FLAG_DEFAULT";
    break;
  case UR_USM_ADVICE_FLAG_SET_READ_MOSTLY:
    os << "UR_USM_ADVICE_FLAG_SET_READ_MOSTLY";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY:
    os << "UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY";
    break;
  case UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION:
    os << "UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION:
    os << "UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION";
    break;
  case UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY:
    os << "UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY:
    os << "UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY";
    break;
  case UR_USM_ADVICE_FLAG_BIAS_CACHED:
    os << "UR_USM_ADVICE_FLAG_BIAS_CACHED";
    break;
  case UR_USM_ADVICE_FLAG_BIAS_UNCACHED:
    os << "UR_USM_ADVICE_FLAG_BIAS_UNCACHED";
    break;
  case UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE:
    os << "UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE:
    os << "UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE";
    break;
  case UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST:
    os << "UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST:
    os << "UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST";
    break;
  case UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST:
    os << "UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST:
    os << "UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST";
    break;
  case UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY:
    os << "UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY";
    break;
  case UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY:
    os << "UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_advice_flag_t flag
template <>
inline ur_result_t printFlag<ur_usm_advice_flag_t>(std::ostream &os,
                                                   uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_USM_ADVICE_FLAG_DEFAULT) ==
      (uint32_t)UR_USM_ADVICE_FLAG_DEFAULT) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_DEFAULT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_DEFAULT;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_READ_MOSTLY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_READ_MOSTLY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_READ_MOSTLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_READ_MOSTLY;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_READ_MOSTLY;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_NON_ATOMIC_MOSTLY;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_NON_ATOMIC_MOSTLY;
  }

  if ((val & UR_USM_ADVICE_FLAG_BIAS_CACHED) ==
      (uint32_t)UR_USM_ADVICE_FLAG_BIAS_CACHED) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_BIAS_CACHED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_BIAS_CACHED;
  }

  if ((val & UR_USM_ADVICE_FLAG_BIAS_UNCACHED) ==
      (uint32_t)UR_USM_ADVICE_FLAG_BIAS_UNCACHED) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_BIAS_UNCACHED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_BIAS_UNCACHED;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_DEVICE;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_DEVICE;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_ACCESSED_BY_HOST;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_ACCESSED_BY_HOST;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_PREFERRED_LOCATION_HOST;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_PREFERRED_LOCATION_HOST;
  }

  if ((val & UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_SET_NON_COHERENT_MEMORY;
  }

  if ((val & UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY) ==
      (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY) {
    val ^= (uint32_t)UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_ADVICE_FLAG_CLEAR_NON_COHERENT_MEMORY;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_desc_t params) {
  os << "(struct ur_usm_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".hints = ";

  ur::details::printFlag<ur_usm_advice_flag_t>(os, (params.hints));

  os << ", ";
  os << ".align = ";

  os << (params.align);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_host_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_host_desc_t params) {
  os << "(struct ur_usm_host_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_usm_host_mem_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_device_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_device_desc_t params) {
  os << "(struct ur_usm_device_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_usm_device_mem_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_alloc_location_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_usm_alloc_location_desc_t params) {
  os << "(struct ur_usm_alloc_location_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".location = ";

  os << (params.location);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_pool_desc_t params) {
  os << "(struct ur_usm_pool_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_usm_pool_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_limits_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_pool_limits_desc_t params) {
  os << "(struct ur_usm_pool_limits_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".maxPoolableSize = ";

  os << (params.maxPoolableSize);

  os << ", ";
  os << ".minDriverAllocSize = ";

  os << (params.minDriverAllocSize);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_pool_info_t value) {
  switch (value) {
  case UR_USM_POOL_INFO_REFERENCE_COUNT:
    os << "UR_USM_POOL_INFO_REFERENCE_COUNT";
    break;
  case UR_USM_POOL_INFO_CONTEXT:
    os << "UR_USM_POOL_INFO_CONTEXT";
    break;
  case UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP:
    os << "UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP";
    break;
  case UR_USM_POOL_INFO_MAXIMUM_SIZE_EXP:
    os << "UR_USM_POOL_INFO_MAXIMUM_SIZE_EXP";
    break;
  case UR_USM_POOL_INFO_RESERVED_CURRENT_EXP:
    os << "UR_USM_POOL_INFO_RESERVED_CURRENT_EXP";
    break;
  case UR_USM_POOL_INFO_RESERVED_HIGH_EXP:
    os << "UR_USM_POOL_INFO_RESERVED_HIGH_EXP";
    break;
  case UR_USM_POOL_INFO_USED_CURRENT_EXP:
    os << "UR_USM_POOL_INFO_USED_CURRENT_EXP";
    break;
  case UR_USM_POOL_INFO_USED_HIGH_EXP:
    os << "UR_USM_POOL_INFO_USED_HIGH_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_pool_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_usm_pool_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_USM_POOL_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_USM_POOL_INFO_RELEASE_THRESHOLD_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_MAXIMUM_SIZE_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_RESERVED_CURRENT_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_RESERVED_HIGH_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_USED_CURRENT_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_USM_POOL_INFO_USED_HIGH_EXP: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_granularity_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_granularity_info_t value) {
  switch (value) {
  case UR_VIRTUAL_MEM_GRANULARITY_INFO_MINIMUM:
    os << "UR_VIRTUAL_MEM_GRANULARITY_INFO_MINIMUM";
    break;
  case UR_VIRTUAL_MEM_GRANULARITY_INFO_RECOMMENDED:
    os << "UR_VIRTUAL_MEM_GRANULARITY_INFO_RECOMMENDED";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_virtual_mem_granularity_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_virtual_mem_granularity_info_t value,
                               size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_VIRTUAL_MEM_GRANULARITY_INFO_MINIMUM: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_VIRTUAL_MEM_GRANULARITY_INFO_RECOMMENDED: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_access_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_access_flag_t value) {
  switch (value) {
  case UR_VIRTUAL_MEM_ACCESS_FLAG_NONE:
    os << "UR_VIRTUAL_MEM_ACCESS_FLAG_NONE";
    break;
  case UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE:
    os << "UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE";
    break;
  case UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY:
    os << "UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_virtual_mem_access_flag_t flag
template <>
inline ur_result_t printFlag<ur_virtual_mem_access_flag_t>(std::ostream &os,
                                                           uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_VIRTUAL_MEM_ACCESS_FLAG_NONE) ==
      (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_NONE) {
    val ^= (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_NONE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_VIRTUAL_MEM_ACCESS_FLAG_NONE;
  }

  if ((val & UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE) ==
      (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE) {
    val ^= (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_VIRTUAL_MEM_ACCESS_FLAG_READ_WRITE;
  }

  if ((val & UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY) ==
      (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY) {
    val ^= (uint32_t)UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_VIRTUAL_MEM_ACCESS_FLAG_READ_ONLY;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_virtual_mem_info_t value) {
  switch (value) {
  case UR_VIRTUAL_MEM_INFO_ACCESS_MODE:
    os << "UR_VIRTUAL_MEM_INFO_ACCESS_MODE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_virtual_mem_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_virtual_mem_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_VIRTUAL_MEM_INFO_ACCESS_MODE: {
    const ur_virtual_mem_access_flags_t *tptr =
        (const ur_virtual_mem_access_flags_t *)ptr;
    if (sizeof(ur_virtual_mem_access_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_virtual_mem_access_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_virtual_mem_access_flag_t>(os, *tptr);

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_physical_mem_flag_t value) {
  switch (value) {
  case UR_PHYSICAL_MEM_FLAG_ENABLE_IPC:
    os << "UR_PHYSICAL_MEM_FLAG_ENABLE_IPC";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_physical_mem_flag_t flag
template <>
inline ur_result_t printFlag<ur_physical_mem_flag_t>(std::ostream &os,
                                                     uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_PHYSICAL_MEM_FLAG_ENABLE_IPC) ==
      (uint32_t)UR_PHYSICAL_MEM_FLAG_ENABLE_IPC) {
    val ^= (uint32_t)UR_PHYSICAL_MEM_FLAG_ENABLE_IPC;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_PHYSICAL_MEM_FLAG_ENABLE_IPC;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_physical_mem_properties_t params) {
  os << "(struct ur_physical_mem_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_physical_mem_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_physical_mem_info_t value) {
  switch (value) {
  case UR_PHYSICAL_MEM_INFO_CONTEXT:
    os << "UR_PHYSICAL_MEM_INFO_CONTEXT";
    break;
  case UR_PHYSICAL_MEM_INFO_DEVICE:
    os << "UR_PHYSICAL_MEM_INFO_DEVICE";
    break;
  case UR_PHYSICAL_MEM_INFO_SIZE:
    os << "UR_PHYSICAL_MEM_INFO_SIZE";
    break;
  case UR_PHYSICAL_MEM_INFO_PROPERTIES:
    os << "UR_PHYSICAL_MEM_INFO_PROPERTIES";
    break;
  case UR_PHYSICAL_MEM_INFO_REFERENCE_COUNT:
    os << "UR_PHYSICAL_MEM_INFO_REFERENCE_COUNT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_physical_mem_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_physical_mem_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_PHYSICAL_MEM_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_PHYSICAL_MEM_INFO_DEVICE: {
    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    if (sizeof(ur_device_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_PHYSICAL_MEM_INFO_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PHYSICAL_MEM_INFO_PROPERTIES: {
    const ur_physical_mem_properties_t *tptr =
        (const ur_physical_mem_properties_t *)ptr;
    if (sizeof(ur_physical_mem_properties_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_physical_mem_properties_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PHYSICAL_MEM_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_metadata_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_metadata_type_t value) {
  switch (value) {
  case UR_PROGRAM_METADATA_TYPE_UINT32:
    os << "UR_PROGRAM_METADATA_TYPE_UINT32";
    break;
  case UR_PROGRAM_METADATA_TYPE_UINT64:
    os << "UR_PROGRAM_METADATA_TYPE_UINT64";
    break;
  case UR_PROGRAM_METADATA_TYPE_BYTE_ARRAY:
    os << "UR_PROGRAM_METADATA_TYPE_BYTE_ARRAY";
    break;
  case UR_PROGRAM_METADATA_TYPE_STRING:
    os << "UR_PROGRAM_METADATA_TYPE_STRING";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {

///////////////////////////////////////////////////////////////////////////////
// @brief Print ur_program_metadata_value_t union
inline ur_result_t printUnion(std::ostream &os,
                              const union ur_program_metadata_value_t params,
                              const enum ur_program_metadata_type_t tag) {
  os << "(union ur_program_metadata_value_t){";

  switch (tag) {
  case UR_PROGRAM_METADATA_TYPE_UINT32:

    os << ".data32 = ";

    os << (params.data32);

    break;
  case UR_PROGRAM_METADATA_TYPE_UINT64:

    os << ".data64 = ";

    os << (params.data64);

    break;
  case UR_PROGRAM_METADATA_TYPE_STRING:

    os << ".pString = ";

    ur::details::printPtr(os, (params.pString));

    break;
  case UR_PROGRAM_METADATA_TYPE_BYTE_ARRAY:

    os << ".pData = ";

    ur::details::printPtr(os, (params.pData));

    break;
  default:
    os << "<unknown>";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  os << "}";
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_metadata_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_program_metadata_t params) {
  os << "(struct ur_program_metadata_t){";

  os << ".pName = ";

  ur::details::printPtr(os, (params.pName));

  os << ", ";
  os << ".type = ";

  os << (params.type);

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << ", ";
  os << ".value = ";
  ur::details::printUnion(os, (params.value), params.type);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_program_properties_t params) {
  os << "(struct ur_program_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".count = ";

  os << (params.count);

  os << ", ";
  os << ".pMetadatas = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>((params.pMetadatas)));
  if ((params.pMetadatas) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.count; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pMetadatas))[i];
    }
    os << "}";
  }

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_info_t value) {
  switch (value) {
  case UR_PROGRAM_INFO_REFERENCE_COUNT:
    os << "UR_PROGRAM_INFO_REFERENCE_COUNT";
    break;
  case UR_PROGRAM_INFO_CONTEXT:
    os << "UR_PROGRAM_INFO_CONTEXT";
    break;
  case UR_PROGRAM_INFO_NUM_DEVICES:
    os << "UR_PROGRAM_INFO_NUM_DEVICES";
    break;
  case UR_PROGRAM_INFO_DEVICES:
    os << "UR_PROGRAM_INFO_DEVICES";
    break;
  case UR_PROGRAM_INFO_IL:
    os << "UR_PROGRAM_INFO_IL";
    break;
  case UR_PROGRAM_INFO_BINARY_SIZES:
    os << "UR_PROGRAM_INFO_BINARY_SIZES";
    break;
  case UR_PROGRAM_INFO_BINARIES:
    os << "UR_PROGRAM_INFO_BINARIES";
    break;
  case UR_PROGRAM_INFO_NUM_KERNELS:
    os << "UR_PROGRAM_INFO_NUM_KERNELS";
    break;
  case UR_PROGRAM_INFO_KERNEL_NAMES:
    os << "UR_PROGRAM_INFO_KERNEL_NAMES";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_program_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_program_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_PROGRAM_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROGRAM_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_PROGRAM_INFO_NUM_DEVICES: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROGRAM_INFO_DEVICES: {

    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(ur_device_handle_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, tptr[i]);
    }
    os << "}";
  } break;
  case UR_PROGRAM_INFO_IL: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PROGRAM_INFO_BINARY_SIZES: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_PROGRAM_INFO_BINARIES: {

    const unsigned char *const *tptr = (const unsigned char *const *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PROGRAM_INFO_NUM_KERNELS: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROGRAM_INFO_KERNEL_NAMES: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_build_status_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_build_status_t value) {
  switch (value) {
  case UR_PROGRAM_BUILD_STATUS_NONE:
    os << "UR_PROGRAM_BUILD_STATUS_NONE";
    break;
  case UR_PROGRAM_BUILD_STATUS_ERROR:
    os << "UR_PROGRAM_BUILD_STATUS_ERROR";
    break;
  case UR_PROGRAM_BUILD_STATUS_SUCCESS:
    os << "UR_PROGRAM_BUILD_STATUS_SUCCESS";
    break;
  case UR_PROGRAM_BUILD_STATUS_IN_PROGRESS:
    os << "UR_PROGRAM_BUILD_STATUS_IN_PROGRESS";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_binary_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_binary_type_t value) {
  switch (value) {
  case UR_PROGRAM_BINARY_TYPE_NONE:
    os << "UR_PROGRAM_BINARY_TYPE_NONE";
    break;
  case UR_PROGRAM_BINARY_TYPE_COMPILED_OBJECT:
    os << "UR_PROGRAM_BINARY_TYPE_COMPILED_OBJECT";
    break;
  case UR_PROGRAM_BINARY_TYPE_LIBRARY:
    os << "UR_PROGRAM_BINARY_TYPE_LIBRARY";
    break;
  case UR_PROGRAM_BINARY_TYPE_EXECUTABLE:
    os << "UR_PROGRAM_BINARY_TYPE_EXECUTABLE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_build_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_program_build_info_t value) {
  switch (value) {
  case UR_PROGRAM_BUILD_INFO_STATUS:
    os << "UR_PROGRAM_BUILD_INFO_STATUS";
    break;
  case UR_PROGRAM_BUILD_INFO_OPTIONS:
    os << "UR_PROGRAM_BUILD_INFO_OPTIONS";
    break;
  case UR_PROGRAM_BUILD_INFO_LOG:
    os << "UR_PROGRAM_BUILD_INFO_LOG";
    break;
  case UR_PROGRAM_BUILD_INFO_BINARY_TYPE:
    os << "UR_PROGRAM_BUILD_INFO_BINARY_TYPE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_program_build_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_program_build_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_PROGRAM_BUILD_INFO_STATUS: {
    const ur_program_build_status_t *tptr =
        (const ur_program_build_status_t *)ptr;
    if (sizeof(ur_program_build_status_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_program_build_status_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROGRAM_BUILD_INFO_OPTIONS: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PROGRAM_BUILD_INFO_LOG: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_PROGRAM_BUILD_INFO_BINARY_TYPE: {
    const ur_program_binary_type_t *tptr =
        (const ur_program_binary_type_t *)ptr;
    if (sizeof(ur_program_binary_type_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_program_binary_type_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_specialization_constant_info_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_specialization_constant_info_t params) {
  os << "(struct ur_specialization_constant_info_t){";

  os << ".id = ";

  os << (params.id);

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << ", ";
  os << ".pValue = ";

  ur::details::printPtr(os, (params.pValue));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_program_native_properties_t params) {
  os << "(struct ur_program_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_queue_info_t value) {
  switch (value) {
  case UR_QUEUE_INFO_CONTEXT:
    os << "UR_QUEUE_INFO_CONTEXT";
    break;
  case UR_QUEUE_INFO_DEVICE:
    os << "UR_QUEUE_INFO_DEVICE";
    break;
  case UR_QUEUE_INFO_DEVICE_DEFAULT:
    os << "UR_QUEUE_INFO_DEVICE_DEFAULT";
    break;
  case UR_QUEUE_INFO_FLAGS:
    os << "UR_QUEUE_INFO_FLAGS";
    break;
  case UR_QUEUE_INFO_REFERENCE_COUNT:
    os << "UR_QUEUE_INFO_REFERENCE_COUNT";
    break;
  case UR_QUEUE_INFO_SIZE:
    os << "UR_QUEUE_INFO_SIZE";
    break;
  case UR_QUEUE_INFO_EMPTY:
    os << "UR_QUEUE_INFO_EMPTY";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_queue_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_queue_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_QUEUE_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_QUEUE_INFO_DEVICE: {
    const ur_device_handle_t *tptr = (const ur_device_handle_t *)ptr;
    if (sizeof(ur_device_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_device_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_QUEUE_INFO_DEVICE_DEFAULT: {
    const ur_queue_handle_t *tptr = (const ur_queue_handle_t *)ptr;
    if (sizeof(ur_queue_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_QUEUE_INFO_FLAGS: {
    const ur_queue_flags_t *tptr = (const ur_queue_flags_t *)ptr;
    if (sizeof(ur_queue_flags_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_flags_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printFlag<ur_queue_flag_t>(os, *tptr);

    os << ")";
  } break;
  case UR_QUEUE_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_QUEUE_INFO_SIZE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_QUEUE_INFO_EMPTY: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_queue_flag_t value) {
  switch (value) {
  case UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE:
    os << "UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE";
    break;
  case UR_QUEUE_FLAG_PROFILING_ENABLE:
    os << "UR_QUEUE_FLAG_PROFILING_ENABLE";
    break;
  case UR_QUEUE_FLAG_ON_DEVICE:
    os << "UR_QUEUE_FLAG_ON_DEVICE";
    break;
  case UR_QUEUE_FLAG_ON_DEVICE_DEFAULT:
    os << "UR_QUEUE_FLAG_ON_DEVICE_DEFAULT";
    break;
  case UR_QUEUE_FLAG_DISCARD_EVENTS:
    os << "UR_QUEUE_FLAG_DISCARD_EVENTS";
    break;
  case UR_QUEUE_FLAG_PRIORITY_LOW:
    os << "UR_QUEUE_FLAG_PRIORITY_LOW";
    break;
  case UR_QUEUE_FLAG_PRIORITY_HIGH:
    os << "UR_QUEUE_FLAG_PRIORITY_HIGH";
    break;
  case UR_QUEUE_FLAG_SUBMISSION_BATCHED:
    os << "UR_QUEUE_FLAG_SUBMISSION_BATCHED";
    break;
  case UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE:
    os << "UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE";
    break;
  case UR_QUEUE_FLAG_USE_DEFAULT_STREAM:
    os << "UR_QUEUE_FLAG_USE_DEFAULT_STREAM";
    break;
  case UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM:
    os << "UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM";
    break;
  case UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP:
    os << "UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_queue_flag_t flag
template <>
inline ur_result_t printFlag<ur_queue_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE) ==
      (uint32_t)UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE) {
    val ^= (uint32_t)UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_OUT_OF_ORDER_EXEC_MODE_ENABLE;
  }

  if ((val & UR_QUEUE_FLAG_PROFILING_ENABLE) ==
      (uint32_t)UR_QUEUE_FLAG_PROFILING_ENABLE) {
    val ^= (uint32_t)UR_QUEUE_FLAG_PROFILING_ENABLE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_PROFILING_ENABLE;
  }

  if ((val & UR_QUEUE_FLAG_ON_DEVICE) == (uint32_t)UR_QUEUE_FLAG_ON_DEVICE) {
    val ^= (uint32_t)UR_QUEUE_FLAG_ON_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_ON_DEVICE;
  }

  if ((val & UR_QUEUE_FLAG_ON_DEVICE_DEFAULT) ==
      (uint32_t)UR_QUEUE_FLAG_ON_DEVICE_DEFAULT) {
    val ^= (uint32_t)UR_QUEUE_FLAG_ON_DEVICE_DEFAULT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_ON_DEVICE_DEFAULT;
  }

  if ((val & UR_QUEUE_FLAG_DISCARD_EVENTS) ==
      (uint32_t)UR_QUEUE_FLAG_DISCARD_EVENTS) {
    val ^= (uint32_t)UR_QUEUE_FLAG_DISCARD_EVENTS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_DISCARD_EVENTS;
  }

  if ((val & UR_QUEUE_FLAG_PRIORITY_LOW) ==
      (uint32_t)UR_QUEUE_FLAG_PRIORITY_LOW) {
    val ^= (uint32_t)UR_QUEUE_FLAG_PRIORITY_LOW;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_PRIORITY_LOW;
  }

  if ((val & UR_QUEUE_FLAG_PRIORITY_HIGH) ==
      (uint32_t)UR_QUEUE_FLAG_PRIORITY_HIGH) {
    val ^= (uint32_t)UR_QUEUE_FLAG_PRIORITY_HIGH;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_PRIORITY_HIGH;
  }

  if ((val & UR_QUEUE_FLAG_SUBMISSION_BATCHED) ==
      (uint32_t)UR_QUEUE_FLAG_SUBMISSION_BATCHED) {
    val ^= (uint32_t)UR_QUEUE_FLAG_SUBMISSION_BATCHED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_SUBMISSION_BATCHED;
  }

  if ((val & UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE) ==
      (uint32_t)UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE) {
    val ^= (uint32_t)UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_SUBMISSION_IMMEDIATE;
  }

  if ((val & UR_QUEUE_FLAG_USE_DEFAULT_STREAM) ==
      (uint32_t)UR_QUEUE_FLAG_USE_DEFAULT_STREAM) {
    val ^= (uint32_t)UR_QUEUE_FLAG_USE_DEFAULT_STREAM;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_USE_DEFAULT_STREAM;
  }

  if ((val & UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM) ==
      (uint32_t)UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM) {
    val ^= (uint32_t)UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_SYNC_WITH_DEFAULT_STREAM;
  }

  if ((val & UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP) ==
      (uint32_t)UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP) {
    val ^= (uint32_t)UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_QUEUE_FLAG_LOW_POWER_EVENTS_SUPPORT_EXP;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_queue_properties_t params) {
  os << "(struct ur_queue_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_queue_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_index_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_queue_index_properties_t params) {
  os << "(struct ur_queue_index_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".computeIndex = ";

  os << (params.computeIndex);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_native_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_queue_native_desc_t params) {
  os << "(struct ur_queue_native_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".pNativeData = ";

  ur::details::printPtr(os, (params.pNativeData));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_queue_native_properties_t params) {
  os << "(struct ur_queue_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_command_t value) {
  switch (value) {
  case UR_COMMAND_KERNEL_LAUNCH:
    os << "UR_COMMAND_KERNEL_LAUNCH";
    break;
  case UR_COMMAND_EVENTS_WAIT:
    os << "UR_COMMAND_EVENTS_WAIT";
    break;
  case UR_COMMAND_EVENTS_WAIT_WITH_BARRIER:
    os << "UR_COMMAND_EVENTS_WAIT_WITH_BARRIER";
    break;
  case UR_COMMAND_MEM_BUFFER_READ:
    os << "UR_COMMAND_MEM_BUFFER_READ";
    break;
  case UR_COMMAND_MEM_BUFFER_WRITE:
    os << "UR_COMMAND_MEM_BUFFER_WRITE";
    break;
  case UR_COMMAND_MEM_BUFFER_READ_RECT:
    os << "UR_COMMAND_MEM_BUFFER_READ_RECT";
    break;
  case UR_COMMAND_MEM_BUFFER_WRITE_RECT:
    os << "UR_COMMAND_MEM_BUFFER_WRITE_RECT";
    break;
  case UR_COMMAND_MEM_BUFFER_COPY:
    os << "UR_COMMAND_MEM_BUFFER_COPY";
    break;
  case UR_COMMAND_MEM_BUFFER_COPY_RECT:
    os << "UR_COMMAND_MEM_BUFFER_COPY_RECT";
    break;
  case UR_COMMAND_MEM_BUFFER_FILL:
    os << "UR_COMMAND_MEM_BUFFER_FILL";
    break;
  case UR_COMMAND_MEM_IMAGE_READ:
    os << "UR_COMMAND_MEM_IMAGE_READ";
    break;
  case UR_COMMAND_MEM_IMAGE_WRITE:
    os << "UR_COMMAND_MEM_IMAGE_WRITE";
    break;
  case UR_COMMAND_MEM_IMAGE_COPY:
    os << "UR_COMMAND_MEM_IMAGE_COPY";
    break;
  case UR_COMMAND_MEM_BUFFER_MAP:
    os << "UR_COMMAND_MEM_BUFFER_MAP";
    break;
  case UR_COMMAND_MEM_UNMAP:
    os << "UR_COMMAND_MEM_UNMAP";
    break;
  case UR_COMMAND_USM_FILL:
    os << "UR_COMMAND_USM_FILL";
    break;
  case UR_COMMAND_USM_MEMCPY:
    os << "UR_COMMAND_USM_MEMCPY";
    break;
  case UR_COMMAND_USM_PREFETCH:
    os << "UR_COMMAND_USM_PREFETCH";
    break;
  case UR_COMMAND_USM_ADVISE:
    os << "UR_COMMAND_USM_ADVISE";
    break;
  case UR_COMMAND_USM_FILL_2D:
    os << "UR_COMMAND_USM_FILL_2D";
    break;
  case UR_COMMAND_USM_MEMCPY_2D:
    os << "UR_COMMAND_USM_MEMCPY_2D";
    break;
  case UR_COMMAND_DEVICE_GLOBAL_VARIABLE_WRITE:
    os << "UR_COMMAND_DEVICE_GLOBAL_VARIABLE_WRITE";
    break;
  case UR_COMMAND_DEVICE_GLOBAL_VARIABLE_READ:
    os << "UR_COMMAND_DEVICE_GLOBAL_VARIABLE_READ";
    break;
  case UR_COMMAND_READ_HOST_PIPE:
    os << "UR_COMMAND_READ_HOST_PIPE";
    break;
  case UR_COMMAND_WRITE_HOST_PIPE:
    os << "UR_COMMAND_WRITE_HOST_PIPE";
    break;
  case UR_COMMAND_ENQUEUE_COMMAND_BUFFER_EXP:
    os << "UR_COMMAND_ENQUEUE_COMMAND_BUFFER_EXP";
    break;
  case UR_COMMAND_EXTERNAL_SEMAPHORE_WAIT_EXP:
    os << "UR_COMMAND_EXTERNAL_SEMAPHORE_WAIT_EXP";
    break;
  case UR_COMMAND_EXTERNAL_SEMAPHORE_SIGNAL_EXP:
    os << "UR_COMMAND_EXTERNAL_SEMAPHORE_SIGNAL_EXP";
    break;
  case UR_COMMAND_TIMESTAMP_RECORDING_EXP:
    os << "UR_COMMAND_TIMESTAMP_RECORDING_EXP";
    break;
  case UR_COMMAND_ENQUEUE_NATIVE_EXP:
    os << "UR_COMMAND_ENQUEUE_NATIVE_EXP";
    break;
  case UR_COMMAND_ENQUEUE_USM_DEVICE_ALLOC_EXP:
    os << "UR_COMMAND_ENQUEUE_USM_DEVICE_ALLOC_EXP";
    break;
  case UR_COMMAND_ENQUEUE_USM_SHARED_ALLOC_EXP:
    os << "UR_COMMAND_ENQUEUE_USM_SHARED_ALLOC_EXP";
    break;
  case UR_COMMAND_ENQUEUE_USM_HOST_ALLOC_EXP:
    os << "UR_COMMAND_ENQUEUE_USM_HOST_ALLOC_EXP";
    break;
  case UR_COMMAND_ENQUEUE_USM_FREE_EXP:
    os << "UR_COMMAND_ENQUEUE_USM_FREE_EXP";
    break;
  case UR_COMMAND_ENQUEUE_GRAPH_EXP:
    os << "UR_COMMAND_ENQUEUE_GRAPH_EXP";
    break;
  case UR_COMMAND_HOST_TASK_EXP:
    os << "UR_COMMAND_HOST_TASK_EXP";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_status_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_event_status_t value) {
  switch (value) {
  case UR_EVENT_STATUS_COMPLETE:
    os << "UR_EVENT_STATUS_COMPLETE";
    break;
  case UR_EVENT_STATUS_RUNNING:
    os << "UR_EVENT_STATUS_RUNNING";
    break;
  case UR_EVENT_STATUS_SUBMITTED:
    os << "UR_EVENT_STATUS_SUBMITTED";
    break;
  case UR_EVENT_STATUS_QUEUED:
    os << "UR_EVENT_STATUS_QUEUED";
    break;
  case UR_EVENT_STATUS_ERROR:
    os << "UR_EVENT_STATUS_ERROR";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_event_info_t value) {
  switch (value) {
  case UR_EVENT_INFO_COMMAND_QUEUE:
    os << "UR_EVENT_INFO_COMMAND_QUEUE";
    break;
  case UR_EVENT_INFO_CONTEXT:
    os << "UR_EVENT_INFO_CONTEXT";
    break;
  case UR_EVENT_INFO_COMMAND_TYPE:
    os << "UR_EVENT_INFO_COMMAND_TYPE";
    break;
  case UR_EVENT_INFO_COMMAND_EXECUTION_STATUS:
    os << "UR_EVENT_INFO_COMMAND_EXECUTION_STATUS";
    break;
  case UR_EVENT_INFO_REFERENCE_COUNT:
    os << "UR_EVENT_INFO_REFERENCE_COUNT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_event_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_event_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_EVENT_INFO_COMMAND_QUEUE: {
    const ur_queue_handle_t *tptr = (const ur_queue_handle_t *)ptr;
    if (sizeof(ur_queue_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_queue_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_EVENT_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_EVENT_INFO_COMMAND_TYPE: {
    const ur_command_t *tptr = (const ur_command_t *)ptr;
    if (sizeof(ur_command_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_command_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_EVENT_INFO_COMMAND_EXECUTION_STATUS: {
    const ur_event_status_t *tptr = (const ur_event_status_t *)ptr;
    if (sizeof(ur_event_status_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_event_status_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_EVENT_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_profiling_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_profiling_info_t value) {
  switch (value) {
  case UR_PROFILING_INFO_COMMAND_QUEUED:
    os << "UR_PROFILING_INFO_COMMAND_QUEUED";
    break;
  case UR_PROFILING_INFO_COMMAND_SUBMIT:
    os << "UR_PROFILING_INFO_COMMAND_SUBMIT";
    break;
  case UR_PROFILING_INFO_COMMAND_START:
    os << "UR_PROFILING_INFO_COMMAND_START";
    break;
  case UR_PROFILING_INFO_COMMAND_END:
    os << "UR_PROFILING_INFO_COMMAND_END";
    break;
  case UR_PROFILING_INFO_COMMAND_COMPLETE:
    os << "UR_PROFILING_INFO_COMMAND_COMPLETE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_profiling_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_profiling_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_PROFILING_INFO_COMMAND_QUEUED: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROFILING_INFO_COMMAND_SUBMIT: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROFILING_INFO_COMMAND_START: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROFILING_INFO_COMMAND_END: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_PROFILING_INFO_COMMAND_COMPLETE: {
    const uint64_t *tptr = (const uint64_t *)ptr;
    if (sizeof(uint64_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint64_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_event_native_properties_t params) {
  os << "(struct ur_event_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_execution_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_execution_info_t value) {
  switch (value) {
  case UR_EXECUTION_INFO_COMPLETE:
    os << "UR_EXECUTION_INFO_COMPLETE";
    break;
  case UR_EXECUTION_INFO_RUNNING:
    os << "UR_EXECUTION_INFO_RUNNING";
    break;
  case UR_EXECUTION_INFO_SUBMITTED:
    os << "UR_EXECUTION_INFO_SUBMITTED";
    break;
  case UR_EXECUTION_INFO_QUEUED:
    os << "UR_EXECUTION_INFO_QUEUED";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_launch_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_launch_flag_t value) {
  switch (value) {
  case UR_KERNEL_LAUNCH_FLAG_COOPERATIVE:
    os << "UR_KERNEL_LAUNCH_FLAG_COOPERATIVE";
    break;
  case UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE:
    os << "UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_launch_flag_t flag
template <>
inline ur_result_t printFlag<ur_kernel_launch_flag_t>(std::ostream &os,
                                                      uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) ==
      (uint32_t)UR_KERNEL_LAUNCH_FLAG_COOPERATIVE) {
    val ^= (uint32_t)UR_KERNEL_LAUNCH_FLAG_COOPERATIVE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_FLAG_COOPERATIVE;
  }

  if ((val & UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE) ==
      (uint32_t)UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE) {
    val ^= (uint32_t)UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_KERNEL_LAUNCH_FLAG_OPPORTUNISTIC_QUEUE_SERIALIZE;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_launch_ext_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_launch_ext_properties_t params) {
  os << "(struct ur_kernel_launch_ext_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_kernel_launch_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_launch_cluster_property_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_launch_cluster_property_t params) {
  os << "(struct ur_kernel_launch_cluster_property_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".clusterDim = {";
  ur::details::printArray<3>(os, params.clusterDim);
  os << "}";

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_launch_workgroup_property_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_launch_workgroup_property_t params) {
  os << "(struct ur_kernel_launch_workgroup_property_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".workgroup_mem_size = ";

  os << (params.workgroup_mem_size);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_map_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_map_flag_t value) {
  switch (value) {
  case UR_MAP_FLAG_READ:
    os << "UR_MAP_FLAG_READ";
    break;
  case UR_MAP_FLAG_WRITE:
    os << "UR_MAP_FLAG_WRITE";
    break;
  case UR_MAP_FLAG_WRITE_INVALIDATE_REGION:
    os << "UR_MAP_FLAG_WRITE_INVALIDATE_REGION";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_map_flag_t flag
template <>
inline ur_result_t printFlag<ur_map_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_MAP_FLAG_READ) == (uint32_t)UR_MAP_FLAG_READ) {
    val ^= (uint32_t)UR_MAP_FLAG_READ;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MAP_FLAG_READ;
  }

  if ((val & UR_MAP_FLAG_WRITE) == (uint32_t)UR_MAP_FLAG_WRITE) {
    val ^= (uint32_t)UR_MAP_FLAG_WRITE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MAP_FLAG_WRITE;
  }

  if ((val & UR_MAP_FLAG_WRITE_INVALIDATE_REGION) ==
      (uint32_t)UR_MAP_FLAG_WRITE_INVALIDATE_REGION) {
    val ^= (uint32_t)UR_MAP_FLAG_WRITE_INVALIDATE_REGION;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_MAP_FLAG_WRITE_INVALIDATE_REGION;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_migration_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_usm_migration_flag_t value) {
  switch (value) {
  case UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE:
    os << "UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE";
    break;
  case UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST:
    os << "UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_usm_migration_flag_t flag
template <>
inline ur_result_t printFlag<ur_usm_migration_flag_t>(std::ostream &os,
                                                      uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE) ==
      (uint32_t)UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE) {
    val ^= (uint32_t)UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_MIGRATION_FLAG_HOST_TO_DEVICE;
  }

  if ((val & UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST) ==
      (uint32_t)UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST) {
    val ^= (uint32_t)UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_USM_MIGRATION_FLAG_DEVICE_TO_HOST;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_kernel_arg_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_kernel_arg_type_t value) {
  switch (value) {
  case UR_EXP_KERNEL_ARG_TYPE_VALUE:
    os << "UR_EXP_KERNEL_ARG_TYPE_VALUE";
    break;
  case UR_EXP_KERNEL_ARG_TYPE_POINTER:
    os << "UR_EXP_KERNEL_ARG_TYPE_POINTER";
    break;
  case UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ:
    os << "UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ";
    break;
  case UR_EXP_KERNEL_ARG_TYPE_LOCAL:
    os << "UR_EXP_KERNEL_ARG_TYPE_LOCAL";
    break;
  case UR_EXP_KERNEL_ARG_TYPE_SAMPLER:
    os << "UR_EXP_KERNEL_ARG_TYPE_SAMPLER";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_kernel_arg_mem_obj_tuple_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_kernel_arg_mem_obj_tuple_t params) {
  os << "(struct ur_exp_kernel_arg_mem_obj_tuple_t){";

  os << ".hMem = ";

  ur::details::printPtr(os, (params.hMem));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_mem_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
namespace ur::details {

///////////////////////////////////////////////////////////////////////////////
// @brief Print ur_exp_kernel_arg_value_t union
inline ur_result_t printUnion(std::ostream &os,
                              const union ur_exp_kernel_arg_value_t params,
                              const enum ur_exp_kernel_arg_type_t tag) {
  os << "(union ur_exp_kernel_arg_value_t){";

  switch (tag) {
  case UR_EXP_KERNEL_ARG_TYPE_VALUE:

    os << ".value = ";

    ur::details::printPtr(os, (params.value));

    break;
  case UR_EXP_KERNEL_ARG_TYPE_POINTER:

    os << ".pointer = ";

    ur::details::printPtr(os, (params.pointer));

    break;
  case UR_EXP_KERNEL_ARG_TYPE_MEM_OBJ:

    os << ".memObjTuple = ";

    os << (params.memObjTuple);

    break;
  case UR_EXP_KERNEL_ARG_TYPE_SAMPLER:

    os << ".sampler = ";

    ur::details::printPtr(os, (params.sampler));

    break;
  default:
    os << "<unknown>";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  os << "}";
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_kernel_arg_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_kernel_arg_properties_t params) {
  os << "(struct ur_exp_kernel_arg_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".type = ";

  os << (params.type);

  os << ", ";
  os << ".index = ";

  os << (params.index);

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << ", ";
  os << ".value = ";
  ur::details::printUnion(os, (params.value), params.type);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_arg_value_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_arg_value_properties_t params) {
  os << "(struct ur_kernel_arg_value_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_arg_local_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_arg_local_properties_t params) {
  os << "(struct ur_kernel_arg_local_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os, enum ur_kernel_info_t value) {
  switch (value) {
  case UR_KERNEL_INFO_FUNCTION_NAME:
    os << "UR_KERNEL_INFO_FUNCTION_NAME";
    break;
  case UR_KERNEL_INFO_NUM_ARGS:
    os << "UR_KERNEL_INFO_NUM_ARGS";
    break;
  case UR_KERNEL_INFO_REFERENCE_COUNT:
    os << "UR_KERNEL_INFO_REFERENCE_COUNT";
    break;
  case UR_KERNEL_INFO_CONTEXT:
    os << "UR_KERNEL_INFO_CONTEXT";
    break;
  case UR_KERNEL_INFO_PROGRAM:
    os << "UR_KERNEL_INFO_PROGRAM";
    break;
  case UR_KERNEL_INFO_ATTRIBUTES:
    os << "UR_KERNEL_INFO_ATTRIBUTES";
    break;
  case UR_KERNEL_INFO_NUM_REGS:
    os << "UR_KERNEL_INFO_NUM_REGS";
    break;
  case UR_KERNEL_INFO_SPILL_MEM_SIZE:
    os << "UR_KERNEL_INFO_SPILL_MEM_SIZE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_KERNEL_INFO_FUNCTION_NAME: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_KERNEL_INFO_NUM_ARGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_INFO_CONTEXT: {
    const ur_context_handle_t *tptr = (const ur_context_handle_t *)ptr;
    if (sizeof(ur_context_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_context_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_KERNEL_INFO_PROGRAM: {
    const ur_program_handle_t *tptr = (const ur_program_handle_t *)ptr;
    if (sizeof(ur_program_handle_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_program_handle_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    ur::details::printPtr(os, *tptr);

    os << ")";
  } break;
  case UR_KERNEL_INFO_ATTRIBUTES: {

    const char *tptr = (const char *)ptr;
    printPtr(os, tptr);
  } break;
  case UR_KERNEL_INFO_NUM_REGS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_INFO_SPILL_MEM_SIZE: {

    const uint32_t *tptr = (const uint32_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(uint32_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_group_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_group_info_t value) {
  switch (value) {
  case UR_KERNEL_GROUP_INFO_GLOBAL_WORK_SIZE:
    os << "UR_KERNEL_GROUP_INFO_GLOBAL_WORK_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_WORK_GROUP_SIZE:
    os << "UR_KERNEL_GROUP_INFO_WORK_GROUP_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_COMPILE_WORK_GROUP_SIZE:
    os << "UR_KERNEL_GROUP_INFO_COMPILE_WORK_GROUP_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_LOCAL_MEM_SIZE:
    os << "UR_KERNEL_GROUP_INFO_LOCAL_MEM_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_PREFERRED_WORK_GROUP_SIZE_MULTIPLE:
    os << "UR_KERNEL_GROUP_INFO_PREFERRED_WORK_GROUP_SIZE_MULTIPLE";
    break;
  case UR_KERNEL_GROUP_INFO_PRIVATE_MEM_SIZE:
    os << "UR_KERNEL_GROUP_INFO_PRIVATE_MEM_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_COMPILE_MAX_WORK_GROUP_SIZE:
    os << "UR_KERNEL_GROUP_INFO_COMPILE_MAX_WORK_GROUP_SIZE";
    break;
  case UR_KERNEL_GROUP_INFO_COMPILE_MAX_LINEAR_WORK_GROUP_SIZE:
    os << "UR_KERNEL_GROUP_INFO_COMPILE_MAX_LINEAR_WORK_GROUP_SIZE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_group_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_group_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_KERNEL_GROUP_INFO_GLOBAL_WORK_SIZE: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_KERNEL_GROUP_INFO_WORK_GROUP_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_GROUP_INFO_COMPILE_WORK_GROUP_SIZE: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_KERNEL_GROUP_INFO_LOCAL_MEM_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_GROUP_INFO_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_GROUP_INFO_PRIVATE_MEM_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_GROUP_INFO_COMPILE_MAX_WORK_GROUP_SIZE: {

    const size_t *tptr = (const size_t *)ptr;
    os << "{";
    size_t nelems = size / sizeof(size_t);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_KERNEL_GROUP_INFO_COMPILE_MAX_LINEAR_WORK_GROUP_SIZE: {
    const size_t *tptr = (const size_t *)ptr;
    if (sizeof(size_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(size_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_sub_group_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_sub_group_info_t value) {
  switch (value) {
  case UR_KERNEL_SUB_GROUP_INFO_MAX_SUB_GROUP_SIZE:
    os << "UR_KERNEL_SUB_GROUP_INFO_MAX_SUB_GROUP_SIZE";
    break;
  case UR_KERNEL_SUB_GROUP_INFO_MAX_NUM_SUB_GROUPS:
    os << "UR_KERNEL_SUB_GROUP_INFO_MAX_NUM_SUB_GROUPS";
    break;
  case UR_KERNEL_SUB_GROUP_INFO_COMPILE_NUM_SUB_GROUPS:
    os << "UR_KERNEL_SUB_GROUP_INFO_COMPILE_NUM_SUB_GROUPS";
    break;
  case UR_KERNEL_SUB_GROUP_INFO_SUB_GROUP_SIZE_INTEL:
    os << "UR_KERNEL_SUB_GROUP_INFO_SUB_GROUP_SIZE_INTEL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_sub_group_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_sub_group_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_KERNEL_SUB_GROUP_INFO_MAX_SUB_GROUP_SIZE: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_SUB_GROUP_INFO_MAX_NUM_SUB_GROUPS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_SUB_GROUP_INFO_COMPILE_NUM_SUB_GROUPS: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_SUB_GROUP_INFO_SUB_GROUP_SIZE_INTEL: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_cache_config_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_cache_config_t value) {
  switch (value) {
  case UR_KERNEL_CACHE_CONFIG_DEFAULT:
    os << "UR_KERNEL_CACHE_CONFIG_DEFAULT";
    break;
  case UR_KERNEL_CACHE_CONFIG_LARGE_SLM:
    os << "UR_KERNEL_CACHE_CONFIG_LARGE_SLM";
    break;
  case UR_KERNEL_CACHE_CONFIG_LARGE_DATA:
    os << "UR_KERNEL_CACHE_CONFIG_LARGE_DATA";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_exec_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_kernel_exec_info_t value) {
  switch (value) {
  case UR_KERNEL_EXEC_INFO_USM_INDIRECT_ACCESS:
    os << "UR_KERNEL_EXEC_INFO_USM_INDIRECT_ACCESS";
    break;
  case UR_KERNEL_EXEC_INFO_USM_PTRS:
    os << "UR_KERNEL_EXEC_INFO_USM_PTRS";
    break;
  case UR_KERNEL_EXEC_INFO_CACHE_CONFIG:
    os << "UR_KERNEL_EXEC_INFO_CACHE_CONFIG";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_kernel_exec_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_kernel_exec_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_KERNEL_EXEC_INFO_USM_INDIRECT_ACCESS: {
    const ur_bool_t *tptr = (const ur_bool_t *)ptr;
    if (sizeof(ur_bool_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_bool_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_KERNEL_EXEC_INFO_USM_PTRS: {

    const void *const *tptr = (const void *const *)ptr;
    os << "{";
    size_t nelems = size / sizeof(void *);
    for (size_t i = 0; i < nelems; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << tptr[i];
    }
    os << "}";
  } break;
  case UR_KERNEL_EXEC_INFO_CACHE_CONFIG: {
    const ur_kernel_cache_config_t *tptr =
        (const ur_kernel_cache_config_t *)ptr;
    if (sizeof(ur_kernel_cache_config_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_kernel_cache_config_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_arg_pointer_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_arg_pointer_properties_t params) {
  os << "(struct ur_kernel_arg_pointer_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_exec_info_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_exec_info_properties_t params) {
  os << "(struct ur_kernel_exec_info_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_arg_sampler_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_arg_sampler_properties_t params) {
  os << "(struct ur_kernel_arg_sampler_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_arg_mem_obj_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_arg_mem_obj_properties_t params) {
  os << "(struct ur_kernel_arg_mem_obj_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".memoryAccess = ";

  ur::details::printFlag<ur_mem_flag_t>(os, (params.memoryAccess));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_native_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_kernel_native_properties_t params) {
  os << "(struct ur_kernel_native_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isNativeHandleOwned = ";

  os << (params.isNativeHandleOwned);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_device_2d_block_array_capability_flag_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_exp_device_2d_block_array_capability_flag_t value) {
  switch (value) {
  case UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD:
    os << "UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD";
    break;
  case UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE:
    os << "UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_device_2d_block_array_capability_flag_t flag
template <>
inline ur_result_t
printFlag<ur_exp_device_2d_block_array_capability_flag_t>(std::ostream &os,
                                                          uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD) ==
      (uint32_t)UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD) {
    val ^= (uint32_t)UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_LOAD;
  }

  if ((val & UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE) ==
      (uint32_t)UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE) {
    val ^= (uint32_t)UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_DEVICE_2D_BLOCK_ARRAY_CAPABILITY_FLAG_STORE;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_async_usm_alloc_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_async_usm_alloc_flag_t value) {
  switch (value) {
  case UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD:
    os << "UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_async_usm_alloc_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_async_usm_alloc_flag_t>(std::ostream &os,
                                                            uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD) ==
      (uint32_t)UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD) {
    val ^= (uint32_t)UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ASYNC_USM_ALLOC_FLAG_TBD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_async_usm_alloc_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_async_usm_alloc_properties_t params) {
  os << "(struct ur_exp_async_usm_alloc_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_async_usm_alloc_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_buffer_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_usm_pool_buffer_desc_t params) {
  os << "(struct ur_usm_pool_buffer_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, (params.pMem));

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << ", ";
  os << ".memType = ";

  os << (params.memType);

  os << ", ";
  os << ".device = ";

  ur::details::printPtr(os, (params.device));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_image_copy_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_copy_flag_t value) {
  switch (value) {
  case UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE:
    os << "UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE";
    break;
  case UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST:
    os << "UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST";
    break;
  case UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE:
    os << "UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE";
    break;
  case UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST:
    os << "UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_image_copy_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_image_copy_flag_t>(std::ostream &os,
                                                       uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE) ==
      (uint32_t)UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE) {
    val ^= (uint32_t)UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_IMAGE_COPY_FLAG_HOST_TO_DEVICE;
  }

  if ((val & UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST) ==
      (uint32_t)UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST) {
    val ^= (uint32_t)UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_HOST;
  }

  if ((val & UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE) ==
      (uint32_t)UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE) {
    val ^= (uint32_t)UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_IMAGE_COPY_FLAG_DEVICE_TO_DEVICE;
  }

  if ((val & UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST) ==
      (uint32_t)UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST) {
    val ^= (uint32_t)UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_IMAGE_COPY_FLAG_HOST_TO_HOST;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_image_copy_input_types_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_copy_input_types_t value) {
  switch (value) {
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_IMAGE:
    os << "UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_IMAGE";
    break;
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_MEM:
    os << "UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_MEM";
    break;
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_MEM:
    os << "UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_MEM";
    break;
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_IMAGE:
    os << "UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_IMAGE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_sampler_cubemap_filter_mode_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_sampler_cubemap_filter_mode_t value) {
  switch (value) {
  case UR_EXP_SAMPLER_CUBEMAP_FILTER_MODE_DISJOINTED:
    os << "UR_EXP_SAMPLER_CUBEMAP_FILTER_MODE_DISJOINTED";
    break;
  case UR_EXP_SAMPLER_CUBEMAP_FILTER_MODE_SEAMLESS:
    os << "UR_EXP_SAMPLER_CUBEMAP_FILTER_MODE_SEAMLESS";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_external_mem_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_external_mem_type_t value) {
  switch (value) {
  case UR_EXP_EXTERNAL_MEM_TYPE_OPAQUE_FD:
    os << "UR_EXP_EXTERNAL_MEM_TYPE_OPAQUE_FD";
    break;
  case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT:
    os << "UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT";
    break;
  case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX12_RESOURCE:
    os << "UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX12_RESOURCE";
    break;
  case UR_EXP_EXTERNAL_MEM_TYPE_DMA_BUF:
    os << "UR_EXP_EXTERNAL_MEM_TYPE_DMA_BUF";
    break;
  case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX11_RESOURCE:
    os << "UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX11_RESOURCE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_external_semaphore_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_external_semaphore_type_t value) {
  switch (value) {
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_OPAQUE_FD:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_OPAQUE_FD";
    break;
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT";
    break;
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX12_FENCE:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX12_FENCE";
    break;
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_FD:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_FD";
    break;
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_WIN32_NT:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_WIN32_NT";
    break;
  case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX11_FENCE:
    os << "UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX11_FENCE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_image_mem_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_image_mem_type_t value) {
  switch (value) {
  case UR_EXP_IMAGE_MEM_TYPE_USM_POINTER:
    os << "UR_EXP_IMAGE_MEM_TYPE_USM_POINTER";
    break;
  case UR_EXP_IMAGE_MEM_TYPE_OPAQUE_HANDLE:
    os << "UR_EXP_IMAGE_MEM_TYPE_OPAQUE_HANDLE";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_file_descriptor_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_exp_file_descriptor_t params) {
  os << "(struct ur_exp_file_descriptor_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".fd = ";

  os << (params.fd);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_win32_handle_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_exp_win32_handle_t params) {
  os << "(struct ur_exp_win32_handle_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".handle = ";

  ur::details::printPtr(os, (params.handle));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_win32_name_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_exp_win32_name_t params) {
  os << "(struct ur_exp_win32_name_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".name = ";

  ur::details::printPtr(os, (params.name));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_sampler_mip_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_sampler_mip_properties_t params) {
  os << "(struct ur_exp_sampler_mip_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".minMipmapLevelClamp = ";

  os << (params.minMipmapLevelClamp);

  os << ", ";
  os << ".maxMipmapLevelClamp = ";

  os << (params.maxMipmapLevelClamp);

  os << ", ";
  os << ".maxAnisotropy = ";

  os << (params.maxAnisotropy);

  os << ", ";
  os << ".mipFilterMode = ";

  os << (params.mipFilterMode);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_sampler_addr_modes_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_exp_sampler_addr_modes_t params) {
  os << "(struct ur_exp_sampler_addr_modes_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".addrModes = {";
  ur::details::printArray<3>(os, params.addrModes);
  os << "}";

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_sampler_cubemap_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_sampler_cubemap_properties_t params) {
  os << "(struct ur_exp_sampler_cubemap_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".cubemapFilterMode = ";

  os << (params.cubemapFilterMode);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_external_mem_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_exp_external_mem_desc_t params) {
  os << "(struct ur_exp_external_mem_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_external_semaphore_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_external_semaphore_desc_t params) {
  os << "(struct ur_exp_external_semaphore_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_image_copy_region_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_exp_image_copy_region_t params) {
  os << "(struct ur_exp_image_copy_region_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".srcOffset = ";

  os << (params.srcOffset);

  os << ", ";
  os << ".dstOffset = ";

  os << (params.dstOffset);

  os << ", ";
  os << ".copyExtent = ";

  os << (params.copyExtent);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_image_user_pitch_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_image_user_pitch_desc_t params) {
  os << "(struct ur_exp_image_user_pitch_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".rowPitch = ";

  os << (params.rowPitch);

  os << ", ";
  os << ".slicePitch = ";

  os << (params.slicePitch);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_device_binary_format_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_device_binary_format_t value) {
  switch (value) {
  case UR_EXP_DEVICE_BINARY_FORMAT_NATIVE:
    os << "UR_EXP_DEVICE_BINARY_FORMAT_NATIVE";
    break;
  case UR_EXP_DEVICE_BINARY_FORMAT_IL:
    os << "UR_EXP_DEVICE_BINARY_FORMAT_IL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_program_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_program_flag_t value) {
  switch (value) {
  case UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS:
    os << "UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_program_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_program_flag_t>(std::ostream &os,
                                                    uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS) ==
      (uint32_t)UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS) {
    val ^= (uint32_t)UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_PROGRAM_FLAG_ALLOW_UNRESOLVED_SYMBOLS;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_queue_priority_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_queue_priority_properties_t params) {
  os << "(struct ur_exp_queue_priority_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".priority = ";

  os << (params.priority);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_address_range_export_type_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_address_range_export_type_t value) {
  switch (value) {
  case UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_DMA_BUF_FD:
    os << "UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_DMA_BUF_FD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_address_range_export_type_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_exp_address_range_export_type_flag_t value) {
  switch (value) {
  case UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD:
    os << "UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_address_range_export_type_flag_t flag
template <>
inline ur_result_t
printFlag<ur_exp_address_range_export_type_flag_t>(std::ostream &os,
                                                   uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD) ==
      (uint32_t)UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD) {
    val ^= (uint32_t)UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_FLAG_DMA_BUF_FD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_address_range_handle_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_address_range_handle_flag_t value) {
  switch (value) {
  case UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD:
    os << "UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_address_range_handle_flag_t flag
template <>
inline ur_result_t
printFlag<ur_exp_address_range_handle_flag_t>(std::ostream &os, uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD) ==
      (uint32_t)UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD) {
    val ^= (uint32_t)UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ADDRESS_RANGE_HANDLE_FLAG_TBD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_address_range_handle_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_address_range_handle_properties_t params) {
  os << "(struct ur_exp_address_range_handle_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_address_range_handle_flag_t>(os,
                                                             (params.flags));

  os << "}";
  return os;
}
namespace ur::details {

///////////////////////////////////////////////////////////////////////////////
// @brief Print ur_exp_address_range_handle_value_t union
inline ur_result_t
printUnion(std::ostream &os,
           const union ur_exp_address_range_handle_value_t params,
           const enum ur_exp_address_range_export_type_t tag) {
  os << "(union ur_exp_address_range_handle_value_t){";

  switch (tag) {
  case UR_EXP_ADDRESS_RANGE_EXPORT_TYPE_DMA_BUF_FD:

    os << ".fd = ";

    os << (params.fd);

    break;
  default:
    os << "<unknown>";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  os << "}";
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_address_range_export_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_address_range_export_t params) {
  os << "(struct ur_exp_address_range_export_t){";

  os << ".type = ";

  os << (params.type);

  os << ", ";
  os << ".handle = ";
  ur::details::printUnion(os, (params.handle), params.type);

  os << ", ";
  os << ".offset = ";

  os << (params.offset);

  os << ", ";
  os << ".base = ";

  os << (params.base);

  os << ", ";
  os << ".size = ";

  os << (params.size);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_usm_host_alloc_register_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_usm_host_alloc_register_flag_t value) {
  switch (value) {
  case UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY:
    os << "UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_usm_host_alloc_register_flag_t flag
template <>
inline ur_result_t
printFlag<ur_exp_usm_host_alloc_register_flag_t>(std::ostream &os,
                                                 uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY) ==
      (uint32_t)UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY) {
    val ^= (uint32_t)UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_USM_HOST_ALLOC_REGISTER_FLAG_READ_ONLY;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_usm_host_alloc_register_properties_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_usm_host_alloc_register_properties_t params) {
  os << "(struct ur_exp_usm_host_alloc_register_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_usm_host_alloc_register_flag_t>(os,
                                                                (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_peer_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_peer_info_t value) {
  switch (value) {
  case UR_EXP_PEER_INFO_UR_PEER_ACCESS_SUPPORT:
    os << "UR_EXP_PEER_INFO_UR_PEER_ACCESS_SUPPORT";
    break;
  case UR_EXP_PEER_INFO_UR_PEER_ATOMICS_SUPPORT:
    os << "UR_EXP_PEER_INFO_UR_PEER_ATOMICS_SUPPORT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_peer_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_peer_info_t value, size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_EXP_PEER_INFO_UR_PEER_ACCESS_SUPPORT: {
    const int *tptr = (const int *)ptr;
    if (sizeof(int) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_EXP_PEER_INFO_UR_PEER_ATOMICS_SUPPORT: {
    const int *tptr = (const int *)ptr;
    if (sizeof(int) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(int)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_device_command_buffer_update_capability_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           enum ur_device_command_buffer_update_capability_flag_t value) {
  switch (value) {
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS";
    break;
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE";
    break;
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE";
    break;
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET";
    break;
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE";
    break;
  case UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS:
    os << "UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_device_command_buffer_update_capability_flag_t flag
template <>
inline ur_result_t
printFlag<ur_device_command_buffer_update_capability_flag_t>(std::ostream &os,
                                                             uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val &
       UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS) ==
      (uint32_t)
          UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS) {
    val ^= (uint32_t)
        UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_ARGUMENTS;
  }

  if ((val & UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE) ==
      (uint32_t)
          UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE) {
    val ^= (uint32_t)
        UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_LOCAL_WORK_SIZE;
  }

  if ((val &
       UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE) ==
      (uint32_t)
          UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE) {
    val ^= (uint32_t)
        UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_SIZE;
  }

  if ((val &
       UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET) ==
      (uint32_t)
          UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET) {
    val ^= (uint32_t)
        UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_GLOBAL_WORK_OFFSET;
  }

  if ((val & UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE) ==
      (uint32_t)UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE) {
    val ^=
        (uint32_t)UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_KERNEL_HANDLE;
  }

  if ((val & UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS) ==
      (uint32_t)UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS) {
    val ^= (uint32_t)UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_DEVICE_COMMAND_BUFFER_UPDATE_CAPABILITY_FLAG_EVENTS;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_command_buffer_info_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_command_buffer_info_t value) {
  switch (value) {
  case UR_EXP_COMMAND_BUFFER_INFO_REFERENCE_COUNT:
    os << "UR_EXP_COMMAND_BUFFER_INFO_REFERENCE_COUNT";
    break;
  case UR_EXP_COMMAND_BUFFER_INFO_DESCRIPTOR:
    os << "UR_EXP_COMMAND_BUFFER_INFO_DESCRIPTOR";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_command_buffer_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_command_buffer_info_t value,
                               size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_EXP_COMMAND_BUFFER_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  case UR_EXP_COMMAND_BUFFER_INFO_DESCRIPTOR: {
    const ur_exp_command_buffer_desc_t *tptr =
        (const ur_exp_command_buffer_desc_t *)ptr;
    if (sizeof(ur_exp_command_buffer_desc_t) > size) {
      os << "invalid size (is: " << size
         << ", expected: >=" << sizeof(ur_exp_command_buffer_desc_t) << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_command_buffer_command_info_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_command_buffer_command_info_t value) {
  switch (value) {
  case UR_EXP_COMMAND_BUFFER_COMMAND_INFO_REFERENCE_COUNT:
    os << "UR_EXP_COMMAND_BUFFER_COMMAND_INFO_REFERENCE_COUNT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}
namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_command_buffer_command_info_t enum value
template <>
inline ur_result_t printTagged(std::ostream &os, const void *ptr,
                               ur_exp_command_buffer_command_info_t value,
                               size_t size) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  switch (value) {
  case UR_EXP_COMMAND_BUFFER_COMMAND_INFO_REFERENCE_COUNT: {
    const uint32_t *tptr = (const uint32_t *)ptr;
    if (sizeof(uint32_t) > size) {
      os << "invalid size (is: " << size << ", expected: >=" << sizeof(uint32_t)
         << ")";
      return UR_RESULT_ERROR_INVALID_SIZE;
    }
    os << (const void *)(tptr) << " (";

    os << *tptr;

    os << ")";
  } break;
  default:
    os << "unknown enumerator";
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_command_buffer_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, const struct ur_exp_command_buffer_desc_t params) {
  os << "(struct ur_exp_command_buffer_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".isUpdatable = ";

  os << (params.isUpdatable);

  os << ", ";
  os << ".isInOrder = ";

  os << (params.isInOrder);

  os << ", ";
  os << ".enableProfiling = ";

  os << (params.enableProfiling);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_command_buffer_update_memobj_arg_desc_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_command_buffer_update_memobj_arg_desc_t params) {
  os << "(struct ur_exp_command_buffer_update_memobj_arg_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".argIndex = ";

  os << (params.argIndex);

  os << ", ";
  os << ".pProperties = ";

  os << (params.pProperties);

  os << ", ";
  os << ".hNewMemObjArg = ";

  ur::details::printPtr(os, (params.hNewMemObjArg));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_exp_command_buffer_update_pointer_arg_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    const struct ur_exp_command_buffer_update_pointer_arg_desc_t params) {
  os << "(struct ur_exp_command_buffer_update_pointer_arg_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".argIndex = ";

  os << (params.argIndex);

  os << ", ";
  os << ".pProperties = ";

  os << (params.pProperties);

  os << ", ";
  os << ".pNewPointerArg = ";

  os << (params.pNewPointerArg);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_command_buffer_update_value_arg_desc_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_command_buffer_update_value_arg_desc_t params) {
  os << "(struct ur_exp_command_buffer_update_value_arg_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".argIndex = ";

  os << (params.argIndex);

  os << ", ";
  os << ".argSize = ";

  os << (params.argSize);

  os << ", ";
  os << ".pProperties = ";

  os << (params.pProperties);

  os << ", ";
  os << ".pNewValueArg = ";

  os << (params.pNewValueArg);

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_exp_command_buffer_update_kernel_launch_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    const struct ur_exp_command_buffer_update_kernel_launch_desc_t params) {
  os << "(struct ur_exp_command_buffer_update_kernel_launch_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".hCommand = ";

  ur::details::printPtr(os, (params.hCommand));

  os << ", ";
  os << ".hNewKernel = ";

  ur::details::printPtr(os, (params.hNewKernel));

  os << ", ";
  os << ".numNewMemObjArgs = ";

  os << (params.numNewMemObjArgs);

  os << ", ";
  os << ".numNewPointerArgs = ";

  os << (params.numNewPointerArgs);

  os << ", ";
  os << ".numNewValueArgs = ";

  os << (params.numNewValueArgs);

  os << ", ";
  os << ".newWorkDim = ";

  os << (params.newWorkDim);

  os << ", ";
  os << ".pNewMemObjArgList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewMemObjArgList)));
  if ((params.pNewMemObjArgList) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.numNewMemObjArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewMemObjArgList))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pNewPointerArgList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewPointerArgList)));
  if ((params.pNewPointerArgList) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.numNewPointerArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewPointerArgList))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pNewValueArgList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewValueArgList)));
  if ((params.pNewValueArgList) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.numNewValueArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewValueArgList))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pNewGlobalWorkOffset = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewGlobalWorkOffset)));
  if ((params.pNewGlobalWorkOffset) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.newWorkDim; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewGlobalWorkOffset))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pNewGlobalWorkSize = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewGlobalWorkSize)));
  if ((params.pNewGlobalWorkSize) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.newWorkDim; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewGlobalWorkSize))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pNewLocalWorkSize = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>((params.pNewLocalWorkSize)));
  if ((params.pNewLocalWorkSize) != NULL) {
    os << " {";
    for (size_t i = 0; i < params.newWorkDim; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << ((params.pNewLocalWorkSize))[i];
    }
    os << "}";
  }

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_host_task_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_host_task_flag_t value) {
  switch (value) {
  case UR_EXP_HOST_TASK_FLAG_TBD:
    os << "UR_EXP_HOST_TASK_FLAG_TBD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_host_task_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_host_task_flag_t>(std::ostream &os,
                                                      uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_HOST_TASK_FLAG_TBD) ==
      (uint32_t)UR_EXP_HOST_TASK_FLAG_TBD) {
    val ^= (uint32_t)UR_EXP_HOST_TASK_FLAG_TBD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_HOST_TASK_FLAG_TBD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_host_task_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_host_task_properties_t params) {
  os << "(struct ur_exp_host_task_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_host_task_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_enqueue_ext_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_enqueue_ext_flag_t value) {
  switch (value) {
  case UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT:
    os << "UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT";
    break;
  case UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL:
    os << "UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_enqueue_ext_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_enqueue_ext_flag_t>(std::ostream &os,
                                                        uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT) ==
      (uint32_t)UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT) {
    val ^= (uint32_t)UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT;
  }

  if ((val & UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL) ==
      (uint32_t)UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL) {
    val ^= (uint32_t)UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ENQUEUE_EXT_FLAG_GRAPH_EXTERNAL;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_enqueue_ext_properties_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_enqueue_ext_properties_t params) {
  os << "(struct ur_exp_enqueue_ext_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_enqueue_ext_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_enqueue_native_command_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, enum ur_exp_enqueue_native_command_flag_t value) {
  switch (value) {
  case UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD:
    os << "UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_enqueue_native_command_flag_t flag
template <>
inline ur_result_t
printFlag<ur_exp_enqueue_native_command_flag_t>(std::ostream &os,
                                                uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD) ==
      (uint32_t)UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD) {
    val ^= (uint32_t)UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_ENQUEUE_NATIVE_COMMAND_FLAG_TBD;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_enqueue_native_command_properties_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_enqueue_native_command_properties_t params) {
  os << "(struct ur_exp_enqueue_native_command_properties_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_enqueue_native_command_flag_t>(os,
                                                               (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_event_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_event_flag_t value) {
  switch (value) {
  case UR_EXP_EVENT_FLAG_ENABLE_PROFILING:
    os << "UR_EXP_EVENT_FLAG_ENABLE_PROFILING";
    break;
  case UR_EXP_EVENT_FLAG_IPC_EXP:
    os << "UR_EXP_EVENT_FLAG_IPC_EXP";
    break;
  case UR_EXP_EVENT_FLAG_UNPOOLED:
    os << "UR_EXP_EVENT_FLAG_UNPOOLED";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_event_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_event_flag_t>(std::ostream &os,
                                                  uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_EVENT_FLAG_ENABLE_PROFILING) ==
      (uint32_t)UR_EXP_EVENT_FLAG_ENABLE_PROFILING) {
    val ^= (uint32_t)UR_EXP_EVENT_FLAG_ENABLE_PROFILING;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_EVENT_FLAG_ENABLE_PROFILING;
  }

  if ((val & UR_EXP_EVENT_FLAG_IPC_EXP) ==
      (uint32_t)UR_EXP_EVENT_FLAG_IPC_EXP) {
    val ^= (uint32_t)UR_EXP_EVENT_FLAG_IPC_EXP;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_EVENT_FLAG_IPC_EXP;
  }

  if ((val & UR_EXP_EVENT_FLAG_UNPOOLED) ==
      (uint32_t)UR_EXP_EVENT_FLAG_UNPOOLED) {
    val ^= (uint32_t)UR_EXP_EVENT_FLAG_UNPOOLED;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_EVENT_FLAG_UNPOOLED;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_event_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                const struct ur_exp_event_desc_t params) {
  os << "(struct ur_exp_event_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_event_flag_t>(os, (params.flags));

  os << "}";
  return os;
}
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_event_sync_mode_flag_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(std::ostream &os,
                                enum ur_exp_event_sync_mode_flag_t value) {
  switch (value) {
  case UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT:
    os << "UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT";
    break;
  default:
    os << "unknown enumerator";
    break;
  }
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print ur_exp_event_sync_mode_flag_t flag
template <>
inline ur_result_t printFlag<ur_exp_event_sync_mode_flag_t>(std::ostream &os,
                                                            uint32_t flag) {
  uint32_t val = flag;
  bool first = true;

  if ((val & UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT) ==
      (uint32_t)UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT) {
    val ^= (uint32_t)UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT;
    if (!first) {
      os << " | ";
    } else {
      first = false;
    }
    os << UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT;
  }
  if (val != 0) {
    std::bitset<32> bits(val);
    if (!first) {
      os << " | ";
    }
    os << "unknown bit flags " << bits;
  } else if (first) {
    os << "0";
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::details
///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_exp_event_sync_mode_desc_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           const struct ur_exp_event_sync_mode_desc_t params) {
  os << "(struct ur_exp_event_sync_mode_desc_t){";

  os << ".stype = ";

  os << (params.stype);

  os << ", ";
  os << ".pNext = ";

  ur::details::printStruct(os, (params.pNext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_event_sync_mode_flag_t>(os, (params.flags));

  os << "}";
  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_loader_config_create_params_t *params) {

  os << ".phLoaderConfig = ";

  ur::details::printPtr(os, *(params->pphLoaderConfig));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_loader_config_retain_params_t *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_loader_config_release_params_t *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_loader_config_get_info_params_t *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_enable_layer_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_loader_config_enable_layer_params_t
               *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  os << ", ";
  os << ".pLayerName = ";

  ur::details::printPtr(os, *(params->ppLayerName));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_loader_config_set_code_location_callback_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_loader_config_set_code_location_callback_params_t *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  os << ", ";
  os << ".pfnCodeloc = ";

  os << reinterpret_cast<void *>(*(params->ppfnCodeloc));

  os << ", ";
  os << ".pUserData = ";

  ur::details::printPtr(os, *(params->ppUserData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_config_set_mocking_enabled_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_loader_config_set_mocking_enabled_params_t
        *params) {

  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  os << ", ";
  os << ".enable = ";

  os << *(params->penable);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_get_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_adapter_get_params_t *params) {

  os << ".NumEntries = ";

  os << *(params->pNumEntries);

  os << ", ";
  os << ".phAdapters = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphAdapters)));
  if (*(params->pphAdapters) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pNumEntries; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphAdapters))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pNumAdapters = ";

  ur::details::printPtr(os, *(params->ppNumAdapters));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_adapter_release_params_t *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_adapter_retain_params_t *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_get_last_error_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_adapter_get_last_error_params_t *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".ppMessage = ";

  ur::details::printPtr(os, *(params->pppMessage));

  os << ", ";
  os << ".pError = ";

  ur::details::printPtr(os, *(params->ppError));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_adapter_get_info_params_t *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_set_logger_callback_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_adapter_set_logger_callback_params_t
               *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".pfnLoggerCallback = ";

  os << reinterpret_cast<void *>(*(params->ppfnLoggerCallback));

  os << ", ";
  os << ".pUserData = ";

  ur::details::printPtr(os, *(params->ppUserData));

  os << ", ";
  os << ".level = ";

  os << *(params->plevel);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_adapter_set_logger_callback_level_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_adapter_set_logger_callback_level_params_t
        *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".level = ";

  os << *(params->plevel);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_get_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_platform_get_params_t *params) {

  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".NumEntries = ";

  os << *(params->pNumEntries);

  os << ", ";
  os << ".phPlatforms = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphPlatforms)));
  if (*(params->pphPlatforms) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pNumEntries; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphPlatforms))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pNumPlatforms = ";

  ur::details::printPtr(os, *(params->ppNumPlatforms));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_platform_get_info_params_t *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_platform_get_native_handle_params_t
               *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".phNativePlatform = ";

  ur::details::printPtr(os, *(params->pphNativePlatform));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_platform_create_with_native_handle_params_t
        *params) {

  os << ".hNativePlatform = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativePlatform)));

  os << ", ";
  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phPlatform = ";

  ur::details::printPtr(os, *(params->pphPlatform));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_get_api_version_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_platform_get_api_version_params_t
               *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".pVersion = ";

  ur::details::printPtr(os, *(params->ppVersion));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_platform_get_backend_option_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_platform_get_backend_option_params_t
               *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".pFrontendOption = ";

  ur::details::printPtr(os, *(params->ppFrontendOption));

  os << ", ";
  os << ".ppPlatformOption = ";

  ur::details::printPtr(os, *(params->pppPlatformOption));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_create_params_t *params) {

  os << ".DeviceCount = ";

  os << *(params->pDeviceCount);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pDeviceCount; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phContext = ";

  ur::details::printPtr(os, *(params->pphContext));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_retain_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_release_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_get_info_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_context_get_native_handle_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".phNativeContext = ";

  ur::details::printPtr(os, *(params->pphNativeContext));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_context_create_with_native_handle_params_t
        *params) {

  os << ".hNativeContext = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativeContext)));

  os << ", ";
  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".numDevices = ";

  os << *(params->pnumDevices);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phContext = ";

  ur::details::printPtr(os, *(params->pphContext));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_context_set_extended_deleter_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_context_set_extended_deleter_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pfnDeleter = ";

  os << reinterpret_cast<void *>(*(params->ppfnDeleter));

  os << ", ";
  os << ".pUserData = ";

  ur::details::printPtr(os, *(params->ppUserData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_get_info_params_t *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_get_profiling_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_get_profiling_info_params_t
               *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_wait_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_wait_params_t *params) {

  os << ".numEvents = ";

  os << *(params->pnumEvents);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEvents; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_retain_params_t *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_release_params_t *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_event_get_native_handle_params_t *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  os << ", ";
  os << ".phNativeEvent = ";

  ur::details::printPtr(os, *(params->pphNativeEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_event_create_with_native_handle_params_t
        *params) {

  os << ".hNativeEvent = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phNativeEvent)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_set_callback_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_event_set_callback_params_t *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  os << ", ";
  os << ".execStatus = ";

  os << *(params->pexecStatus);

  os << ", ";
  os << ".pfnNotify = ";

  os << reinterpret_cast<void *>(*(params->ppfnNotify));

  os << ", ";
  os << ".pUserData = ";

  ur::details::printPtr(os, *(params->ppUserData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_event_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_event_create_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pEventDesc = ";

  ur::details::printPtr(os, *(params->ppEventDesc));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_create_with_il_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_create_with_il_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pIL = ";

  ur::details::printPtr(os, *(params->ppIL));

  os << ", ";
  os << ".length = ";

  os << *(params->plength);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phProgram = ";

  ur::details::printPtr(os, *(params->pphProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_create_with_binary_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_create_with_binary_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".numDevices = ";

  os << *(params->pnumDevices);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pLengths = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->ppLengths)));
  if (*(params->ppLengths) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppLengths))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".ppBinaries = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pppBinaries)));
  if (*(params->pppBinaries) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pppBinaries))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phProgram = ";

  ur::details::printPtr(os, *(params->pphProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_build_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_build_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_dynamic_link_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_dynamic_link_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".phPrograms = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphPrograms)));
  if (*(params->pphPrograms) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pcount; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphPrograms))[i]);
    }
    os << "}";
  }

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_build_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_build_exp_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".numDevices = ";

  os << *(params->pnumDevices);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_program_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_compile_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_compile_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_compile_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_compile_exp_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".numDevices = ";

  os << *(params->pnumDevices);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_program_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_link_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_link_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".phPrograms = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphPrograms)));
  if (*(params->pphPrograms) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pcount; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphPrograms))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  os << ", ";
  os << ".phProgram = ";

  ur::details::printPtr(os, *(params->pphProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_link_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_link_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".numDevices = ";

  os << *(params->pnumDevices);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_exp_program_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".phPrograms = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphPrograms)));
  if (*(params->pphPrograms) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pcount; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphPrograms))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pOptions = ";

  ur::details::printPtr(os, *(params->ppOptions));

  os << ", ";
  os << ".phProgram = ";

  ur::details::printPtr(os, *(params->pphProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_retain_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_release_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_get_function_pointer_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_get_function_pointer_params_t
        *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pFunctionName = ";

  ur::details::printPtr(os, *(params->ppFunctionName));

  os << ", ";
  os << ".ppFunctionPointer = ";

  ur::details::printPtr(os, *(params->pppFunctionPointer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_program_get_global_variable_pointer_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_program_get_global_variable_pointer_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pGlobalVariableName = ";

  ur::details::printPtr(os, *(params->ppGlobalVariableName));

  os << ", ";
  os << ".pGlobalVariableSizeRet = ";

  ur::details::printPtr(os, *(params->ppGlobalVariableSizeRet));

  os << ", ";
  os << ".ppGlobalVariablePointerRet = ";

  ur::details::printPtr(os, *(params->pppGlobalVariablePointerRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_get_info_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_get_build_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_get_build_info_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_program_set_specialization_constants_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_program_set_specialization_constants_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".pSpecConstants = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->ppSpecConstants)));
  if (*(params->ppSpecConstants) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pcount; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppSpecConstants))[i];
    }
    os << "}";
  }

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_program_get_native_handle_params_t
               *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".phNativeProgram = ";

  ur::details::printPtr(os, *(params->pphNativeProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_program_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_program_create_with_native_handle_params_t
        *params) {

  os << ".hNativeProgram = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativeProgram)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phProgram = ";

  ur::details::printPtr(os, *(params->pphProgram));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_create_params_t *params) {

  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pKernelName = ";

  ur::details::printPtr(os, *(params->ppKernelName));

  os << ", ";
  os << ".phKernel = ";

  ur::details::printPtr(os, *(params->pphKernel));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_get_info_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_get_group_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_get_group_info_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_get_sub_group_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_get_sub_group_info_params_t
               *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_retain_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_release_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_kernel_get_native_handle_params_t
               *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".phNativeKernel = ";

  ur::details::printPtr(os, *(params->pphNativeKernel));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_create_with_native_handle_params_t
        *params) {

  os << ".hNativeKernel = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativeKernel)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phKernel = ";

  ur::details::printPtr(os, *(params->pphKernel));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_kernel_get_suggested_local_work_size_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_kernel_get_suggested_local_work_size_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".numWorkDim = ";

  os << *(params->pnumWorkDim);

  os << ", ";
  os << ".pGlobalWorkOffset = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkOffset));

  os << ", ";
  os << ".pGlobalWorkSize = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkSize));

  os << ", ";
  os << ".pSuggestedLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppSuggestedLocalWorkSize));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_kernel_get_suggested_local_work_size_with_args_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_kernel_get_suggested_local_work_size_with_args_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".numWorkDim = ";

  os << *(params->pnumWorkDim);

  os << ", ";
  os << ".pGlobalWorkOffset = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkOffset));

  os << ", ";
  os << ".pGlobalWorkSize = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkSize));

  os << ", ";
  os << ".numArgs = ";

  os << *(params->pnumArgs);

  os << ", ";
  os << ".pArgs = ";
  ur::details::printPtr(os, reinterpret_cast<const void *>(*(params->ppArgs)));
  if (*(params->ppArgs) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppArgs))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".pSuggestedLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppSuggestedLocalWorkSize));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_kernel_set_exec_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_kernel_set_exec_info_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_kernel_set_specialization_constants_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_kernel_set_specialization_constants_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".pSpecConstants = ";

  ur::details::printPtr(os, *(params->ppSpecConstants));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_kernel_suggest_max_cooperative_group_count_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_kernel_suggest_max_cooperative_group_count_params_t *params) {

  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".workDim = ";

  os << *(params->pworkDim);

  os << ", ";
  os << ".pLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppLocalWorkSize));

  os << ", ";
  os << ".dynamicSharedMemorySize = ";

  os << *(params->pdynamicSharedMemorySize);

  os << ", ";
  os << ".pGroupCountRet = ";

  ur::details::printPtr(os, *(params->ppGroupCountRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_get_info_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phQueue = ";

  ur::details::printPtr(os, *(params->pphQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_retain_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_release_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_get_native_handle_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pDesc = ";

  ur::details::printPtr(os, *(params->ppDesc));

  os << ", ";
  os << ".phNativeQueue = ";

  ur::details::printPtr(os, *(params->pphNativeQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_create_with_native_handle_params_t
        *params) {

  os << ".hNativeQueue = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phNativeQueue)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phQueue = ";

  ur::details::printPtr(os, *(params->pphQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_finish_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_finish_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_flush_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_flush_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_begin_graph_capture_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_begin_graph_capture_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_begin_capture_into_graph_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_begin_capture_into_graph_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_end_graph_capture_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_queue_end_graph_capture_exp_params_t
               *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".phGraph = ";

  ur::details::printPtr(os, *(params->pphGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_is_graph_capture_enabled_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_is_graph_capture_enabled_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pResult = ";

  ur::details::printPtr(os, *(params->ppResult));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_queue_get_graph_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_queue_get_graph_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".phGraph = ";

  ur::details::printPtr(os, *(params->pphGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pDesc = ";

  ur::details::printPtr(os, *(params->ppDesc));

  os << ", ";
  os << ".phSampler = ";

  ur::details::printPtr(os, *(params->pphSampler));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_retain_params_t *params) {

  os << ".hSampler = ";

  ur::details::printPtr(os, *(params->phSampler));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_release_params_t *params) {

  os << ".hSampler = ";

  ur::details::printPtr(os, *(params->phSampler));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_get_info_params_t *params) {

  os << ".hSampler = ";

  ur::details::printPtr(os, *(params->phSampler));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_sampler_get_native_handle_params_t
               *params) {

  os << ".hSampler = ";

  ur::details::printPtr(os, *(params->phSampler));

  os << ", ";
  os << ".phNativeSampler = ";

  ur::details::printPtr(os, *(params->pphNativeSampler));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_sampler_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_sampler_create_with_native_handle_params_t
        *params) {

  os << ".hNativeSampler = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativeSampler)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phSampler = ";

  ur::details::printPtr(os, *(params->pphSampler));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_image_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_image_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_mem_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pHost = ";

  ur::details::printPtr(os, *(params->ppHost));

  os << ", ";
  os << ".phMem = ";

  ur::details::printPtr(os, *(params->pphMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_buffer_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_mem_buffer_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_mem_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phBuffer = ";

  ur::details::printPtr(os, *(params->pphBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_retain_params_t *params) {

  os << ".hMem = ";

  ur::details::printPtr(os, *(params->phMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_release_params_t *params) {

  os << ".hMem = ";

  ur::details::printPtr(os, *(params->phMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_buffer_partition_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_mem_buffer_partition_params_t *params) {

  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_mem_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".bufferCreateType = ";

  os << *(params->pbufferCreateType);

  os << ", ";
  os << ".pRegion = ";

  ur::details::printPtr(os, *(params->ppRegion));

  os << ", ";
  os << ".phMem = ";

  ur::details::printPtr(os, *(params->pphMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_mem_get_native_handle_params_t *params) {

  os << ".hMem = ";

  ur::details::printPtr(os, *(params->phMem));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".phNativeMem = ";

  ur::details::printPtr(os, *(params->pphNativeMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_mem_buffer_create_with_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_mem_buffer_create_with_native_handle_params_t *params) {

  os << ".hNativeMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phNativeMem)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phMem = ";

  ur::details::printPtr(os, *(params->pphMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_mem_image_create_with_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_mem_image_create_with_native_handle_params_t *params) {

  os << ".hNativeMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phNativeMem)));

  os << ", ";
  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phMem = ";

  ur::details::printPtr(os, *(params->pphMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_mem_get_info_params_t *params) {

  os << ".hMemory = ";

  ur::details::printPtr(os, *(params->phMemory));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_mem_image_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_mem_image_get_info_params_t *params) {

  os << ".hMemory = ";

  ur::details::printPtr(os, *(params->phMemory));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_physical_mem_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phPhysicalMem = ";

  ur::details::printPtr(os, *(params->pphPhysicalMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_physical_mem_retain_params_t *params) {

  os << ".hPhysicalMem = ";

  ur::details::printPtr(os, *(params->phPhysicalMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_physical_mem_release_params_t *params) {

  os << ".hPhysicalMem = ";

  ur::details::printPtr(os, *(params->phPhysicalMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_physical_mem_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_physical_mem_get_info_params_t *params) {

  os << ".hPhysicalMem = ";

  ur::details::printPtr(os, *(params->phPhysicalMem));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_events_wait_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_events_wait_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_events_wait_with_barrier_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_events_wait_with_barrier_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_read_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_read_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".blockingRead = ";

  os << *(params->pblockingRead);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_write_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_enqueue_mem_buffer_write_params_t
               *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".blockingWrite = ";

  os << *(params->pblockingWrite);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_read_rect_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_read_rect_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".blockingRead = ";

  os << *(params->pblockingRead);

  os << ", ";
  os << ".bufferOrigin = ";

  os << *(params->pbufferOrigin);

  os << ", ";
  os << ".hostOrigin = ";

  os << *(params->phostOrigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".bufferRowPitch = ";

  os << *(params->pbufferRowPitch);

  os << ", ";
  os << ".bufferSlicePitch = ";

  os << *(params->pbufferSlicePitch);

  os << ", ";
  os << ".hostRowPitch = ";

  os << *(params->phostRowPitch);

  os << ", ";
  os << ".hostSlicePitch = ";

  os << *(params->phostSlicePitch);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_write_rect_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_write_rect_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".blockingWrite = ";

  os << *(params->pblockingWrite);

  os << ", ";
  os << ".bufferOrigin = ";

  os << *(params->pbufferOrigin);

  os << ", ";
  os << ".hostOrigin = ";

  os << *(params->phostOrigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".bufferRowPitch = ";

  os << *(params->pbufferRowPitch);

  os << ", ";
  os << ".bufferSlicePitch = ";

  os << *(params->pbufferSlicePitch);

  os << ", ";
  os << ".hostRowPitch = ";

  os << *(params->phostRowPitch);

  os << ", ";
  os << ".hostSlicePitch = ";

  os << *(params->phostSlicePitch);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_copy_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_copy_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBufferSrc = ";

  ur::details::printPtr(os, *(params->phBufferSrc));

  os << ", ";
  os << ".hBufferDst = ";

  ur::details::printPtr(os, *(params->phBufferDst));

  os << ", ";
  os << ".srcOffset = ";

  os << *(params->psrcOffset);

  os << ", ";
  os << ".dstOffset = ";

  os << *(params->pdstOffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_copy_rect_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_copy_rect_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBufferSrc = ";

  ur::details::printPtr(os, *(params->phBufferSrc));

  os << ", ";
  os << ".hBufferDst = ";

  ur::details::printPtr(os, *(params->phBufferDst));

  os << ", ";
  os << ".srcOrigin = ";

  os << *(params->psrcOrigin);

  os << ", ";
  os << ".dstOrigin = ";

  os << *(params->pdstOrigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".srcRowPitch = ";

  os << *(params->psrcRowPitch);

  os << ", ";
  os << ".srcSlicePitch = ";

  os << *(params->psrcSlicePitch);

  os << ", ";
  os << ".dstRowPitch = ";

  os << *(params->pdstRowPitch);

  os << ", ";
  os << ".dstSlicePitch = ";

  os << *(params->pdstSlicePitch);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_fill_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_fill_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".pPattern = ";

  ur::details::printPtr(os, *(params->ppPattern));

  os << ", ";
  os << ".patternSize = ";

  os << *(params->ppatternSize);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_image_read_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_image_read_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hImage = ";

  ur::details::printPtr(os, *(params->phImage));

  os << ", ";
  os << ".blockingRead = ";

  os << *(params->pblockingRead);

  os << ", ";
  os << ".origin = ";

  os << *(params->porigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".rowPitch = ";

  os << *(params->prowPitch);

  os << ", ";
  os << ".slicePitch = ";

  os << *(params->pslicePitch);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_image_write_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_image_write_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hImage = ";

  ur::details::printPtr(os, *(params->phImage));

  os << ", ";
  os << ".blockingWrite = ";

  os << *(params->pblockingWrite);

  os << ", ";
  os << ".origin = ";

  os << *(params->porigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".rowPitch = ";

  os << *(params->prowPitch);

  os << ", ";
  os << ".slicePitch = ";

  os << *(params->pslicePitch);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_image_copy_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_image_copy_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hImageSrc = ";

  ur::details::printPtr(os, *(params->phImageSrc));

  os << ", ";
  os << ".hImageDst = ";

  ur::details::printPtr(os, *(params->phImageDst));

  os << ", ";
  os << ".srcOrigin = ";

  os << *(params->psrcOrigin);

  os << ", ";
  os << ".dstOrigin = ";

  os << *(params->pdstOrigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_buffer_map_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_buffer_map_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".blockingMap = ";

  os << *(params->pblockingMap);

  os << ", ";
  os << ".mapFlags = ";

  ur::details::printFlag<ur_map_flag_t>(os, *(params->pmapFlags));

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".ppRetMap = ";

  ur::details::printPtr(os, *(params->pppRetMap));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_mem_unmap_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_mem_unmap_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hMem = ";

  ur::details::printPtr(os, *(params->phMem));

  os << ", ";
  os << ".pMappedPtr = ";

  ur::details::printPtr(os, *(params->ppMappedPtr));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_fill_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_enqueue_usm_fill_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".patternSize = ";

  os << *(params->ppatternSize);

  os << ", ";
  os << ".pPattern = ";

  ur::details::printPtr(os, *(params->ppPattern));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_memcpy_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_memcpy_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".blocking = ";

  os << *(params->pblocking);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_prefetch_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_prefetch_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_usm_migration_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_advise_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_advise_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".advice = ";

  ur::details::printFlag<ur_usm_advice_flag_t>(os, *(params->padvice));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_fill_2d_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_fill_2d_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".pitch = ";

  os << *(params->ppitch);

  os << ", ";
  os << ".patternSize = ";

  os << *(params->ppatternSize);

  os << ", ";
  os << ".pPattern = ";

  ur::details::printPtr(os, *(params->ppPattern));

  os << ", ";
  os << ".width = ";

  os << *(params->pwidth);

  os << ", ";
  os << ".height = ";

  os << *(params->pheight);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_memcpy_2d_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_memcpy_2d_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".blocking = ";

  os << *(params->pblocking);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".dstPitch = ";

  os << *(params->pdstPitch);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".srcPitch = ";

  os << *(params->psrcPitch);

  os << ", ";
  os << ".width = ";

  os << *(params->pwidth);

  os << ", ";
  os << ".height = ";

  os << *(params->pheight);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_enqueue_device_global_variable_write_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_enqueue_device_global_variable_write_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".name = ";

  ur::details::printPtr(os, *(params->pname));

  os << ", ";
  os << ".blockingWrite = ";

  os << *(params->pblockingWrite);

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_enqueue_device_global_variable_read_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_enqueue_device_global_variable_read_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".name = ";

  ur::details::printPtr(os, *(params->pname));

  os << ", ";
  os << ".blockingRead = ";

  os << *(params->pblockingRead);

  os << ", ";
  os << ".count = ";

  os << *(params->pcount);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_read_host_pipe_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_read_host_pipe_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pipe_symbol = ";

  ur::details::printPtr(os, *(params->ppipe_symbol));

  os << ", ";
  os << ".blocking = ";

  os << *(params->pblocking);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_write_host_pipe_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_write_host_pipe_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hProgram = ";

  ur::details::printPtr(os, *(params->phProgram));

  os << ", ";
  os << ".pipe_symbol = ";

  ur::details::printPtr(os, *(params->ppipe_symbol));

  os << ", ";
  os << ".blocking = ";

  os << *(params->pblocking);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_enqueue_kernel_launch_with_args_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_enqueue_kernel_launch_with_args_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".workDim = ";

  os << *(params->pworkDim);

  os << ", ";
  os << ".pGlobalWorkOffset = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkOffset));

  os << ", ";
  os << ".pGlobalWorkSize = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkSize));

  os << ", ";
  os << ".pLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppLocalWorkSize));

  os << ", ";
  os << ".numArgs = ";

  os << *(params->pnumArgs);

  os << ", ";
  os << ".pArgs = ";
  ur::details::printPtr(os, reinterpret_cast<const void *>(*(params->ppArgs)));
  if (*(params->ppArgs) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppArgs))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".launchPropList = ";

  ur::details::printPtr(os, *(params->plaunchPropList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_enqueue_events_wait_with_barrier_ext_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_enqueue_events_wait_with_barrier_ext_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_device_alloc_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_device_alloc_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_shared_alloc_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_shared_alloc_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_host_alloc_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_enqueue_usm_host_alloc_exp_params_t
               *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_usm_free_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_usm_free_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_timestamp_recording_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_timestamp_recording_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".blocking = ";

  os << *(params->pblocking);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_command_buffer_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_enqueue_command_buffer_exp_params_t
               *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_host_task_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_host_task_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pfnHostTask = ";

  os << reinterpret_cast<void *>(*(params->ppfnHostTask));

  os << ", ";
  os << ".data = ";

  ur::details::printPtr(os, *(params->pdata));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_native_command_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_enqueue_native_command_exp_params_t
               *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pfnNativeEnqueue = ";

  os << reinterpret_cast<void *>(*(params->ppfnNativeEnqueue));

  os << ", ";
  os << ".data = ";

  ur::details::printPtr(os, *(params->pdata));

  os << ", ";
  os << ".numMemsInMemList = ";

  os << *(params->pnumMemsInMemList);

  os << ", ";
  os << ".phMemList = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphMemList)));
  if (*(params->pphMemList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumMemsInMemList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphMemList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_enqueue_graph_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_enqueue_graph_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_host_alloc_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_host_alloc_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pUSMDesc = ";

  ur::details::printPtr(os, *(params->ppUSMDesc));

  os << ", ";
  os << ".pool = ";

  ur::details::printPtr(os, *(params->ppool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_device_alloc_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_device_alloc_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pUSMDesc = ";

  ur::details::printPtr(os, *(params->ppUSMDesc));

  os << ", ";
  os << ".pool = ";

  ur::details::printPtr(os, *(params->ppool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_shared_alloc_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_shared_alloc_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pUSMDesc = ";

  ur::details::printPtr(os, *(params->ppUSMDesc));

  os << ", ";
  os << ".pool = ";

  ur::details::printPtr(os, *(params->ppool));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_free_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_free_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_get_mem_alloc_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_get_mem_alloc_info_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_create_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_create_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pPoolDesc = ";

  ur::details::printPtr(os, *(params->ppPoolDesc));

  os << ", ";
  os << ".ppPool = ";

  ur::details::printPtr(os, *(params->pppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_retain_params_t *params) {

  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_pool_release_params_t *params) {

  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_get_info_params_t *params) {

  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_create_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pPoolDesc = ";

  ur::details::printPtr(os, *(params->ppPoolDesc));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_destroy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_destroy_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_usm_pool_get_default_device_pool_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_usm_pool_get_default_device_pool_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_get_info_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_get_info_exp_params_t *params) {

  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".pPropValue = ";

  ur::details::printPtr(os, *(params->ppPropValue));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_set_info_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_set_info_exp_params_t *params) {

  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".pPropValue = ";

  ur::details::printPtr(os, *(params->ppPropValue));

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_set_device_pool_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_set_device_pool_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_get_device_pool_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_get_device_pool_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pPool = ";

  ur::details::printPtr(os, *(params->ppPool));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pool_trim_to_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pool_trim_to_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hPool = ";

  ur::details::printPtr(os, *(params->phPool));

  os << ", ";
  os << ".minBytesToKeep = ";

  os << *(params->pminBytesToKeep);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_pitched_alloc_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_pitched_alloc_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pUSMDesc = ";

  ur::details::printPtr(os, *(params->ppUSMDesc));

  os << ", ";
  os << ".pool = ";

  ur::details::printPtr(os, *(params->ppool));

  os << ", ";
  os << ".widthInBytes = ";

  os << *(params->pwidthInBytes);

  os << ", ";
  os << ".height = ";

  os << *(params->pheight);

  os << ", ";
  os << ".elementSizeBytes = ";

  os << *(params->pelementSizeBytes);

  os << ", ";
  os << ".ppMem = ";

  ur::details::printPtr(os, *(params->pppMem));

  os << ", ";
  os << ".pResultPitch = ";

  ur::details::printPtr(os, *(params->ppResultPitch));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_usm_get_handle_for_address_range_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_usm_get_handle_for_address_range_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".exportType = ";

  os << *(params->pexportType);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".pExport = ";

  ur::details::printPtr(os, *(params->ppExport));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_context_memcpy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_context_memcpy_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_host_alloc_unregister_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_host_alloc_unregister_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pHostMem = ";

  ur::details::printPtr(os, *(params->ppHostMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_host_alloc_register_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_host_alloc_register_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pHostMem = ";

  ur::details::printPtr(os, *(params->ppHostMem));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_import_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_import_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_release_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_usm_release_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  ur::details::printPtr(os, *(params->ppMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_unsampled_image_handle_destroy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_bindless_images_unsampled_image_handle_destroy_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImage = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImage)));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_sampled_image_handle_destroy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_bindless_images_sampled_image_handle_destroy_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImage = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImage)));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_bindless_images_image_allocate_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_bindless_images_image_allocate_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".phImageMem = ";

  ur::details::printPtr(os, *(params->pphImageMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_bindless_images_image_free_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_bindless_images_image_free_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImageMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImageMem)));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_unsampled_image_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_unsampled_image_create_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImageMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImageMem)));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".phImage = ";

  ur::details::printPtr(os, *(params->pphImage));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_sampled_image_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_sampled_image_create_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImageMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImageMem)));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pSamplerDesc = ";

  ur::details::printPtr(os, *(params->ppSamplerDesc));

  os << ", ";
  os << ".phImage = ";

  ur::details::printPtr(os, *(params->pphImage));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_bindless_images_image_copy_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_bindless_images_image_copy_exp_params_t
        *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".pSrcImageDesc = ";

  ur::details::printPtr(os, *(params->ppSrcImageDesc));

  os << ", ";
  os << ".pDstImageDesc = ";

  ur::details::printPtr(os, *(params->ppDstImageDesc));

  os << ", ";
  os << ".pSrcImageFormat = ";

  ur::details::printPtr(os, *(params->ppSrcImageFormat));

  os << ", ";
  os << ".pDstImageFormat = ";

  ur::details::printPtr(os, *(params->ppDstImageFormat));

  os << ", ";
  os << ".pCopyRegion = ";

  ur::details::printPtr(os, *(params->ppCopyRegion));

  os << ", ";
  os << ".imageCopyFlags = ";

  ur::details::printFlag<ur_exp_image_copy_flag_t>(os,
                                                   *(params->pimageCopyFlags));

  os << ", ";
  os << ".imageCopyInputTypes = ";

  os << *(params->pimageCopyInputTypes);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_bindless_images_image_get_info_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_bindless_images_image_get_info_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hImageMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImageMem)));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".pPropValue = ";

  ur::details::printPtr(os, *(params->ppPropValue));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_get_image_memory_handle_type_support_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_get_image_memory_handle_type_support_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".imageMemHandleType = ";

  os << *(params->pimageMemHandleType);

  os << ", ";
  os << ".pSupportedRet = ";

  ur::details::printPtr(os, *(params->ppSupportedRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_get_image_unsampled_handle_support_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_get_image_unsampled_handle_support_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".imageMemHandleType = ";

  os << *(params->pimageMemHandleType);

  os << ", ";
  os << ".pSupportedRet = ";

  ur::details::printPtr(os, *(params->ppSupportedRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_get_image_sampled_handle_support_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_bindless_images_get_image_sampled_handle_support_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".imageMemHandleType = ";

  os << *(params->pimageMemHandleType);

  os << ", ";
  os << ".pSupportedRet = ";

  ur::details::printPtr(os, *(params->ppSupportedRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_mipmap_get_level_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_mipmap_get_level_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hImageMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phImageMem)));

  os << ", ";
  os << ".mipmapLevel = ";

  os << *(params->pmipmapLevel);

  os << ", ";
  os << ".phImageMem = ";

  ur::details::printPtr(os, *(params->pphImageMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_bindless_images_mipmap_free_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_bindless_images_mipmap_free_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hMem = ";

  ur::details::printPtr(os, reinterpret_cast<void *>(*(params->phMem)));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_import_external_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_import_external_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".memHandleType = ";

  os << *(params->pmemHandleType);

  os << ", ";
  os << ".pExternalMemDesc = ";

  ur::details::printPtr(os, *(params->ppExternalMemDesc));

  os << ", ";
  os << ".phExternalMem = ";

  ur::details::printPtr(os, *(params->pphExternalMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_map_external_array_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_map_external_array_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pImageFormat = ";

  ur::details::printPtr(os, *(params->ppImageFormat));

  os << ", ";
  os << ".pImageDesc = ";

  ur::details::printPtr(os, *(params->ppImageDesc));

  os << ", ";
  os << ".hExternalMem = ";

  ur::details::printPtr(os, *(params->phExternalMem));

  os << ", ";
  os << ".phImageMem = ";

  ur::details::printPtr(os, *(params->pphImageMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_map_external_linear_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_map_external_linear_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".hExternalMem = ";

  ur::details::printPtr(os, *(params->phExternalMem));

  os << ", ";
  os << ".ppRetMem = ";

  ur::details::printPtr(os, *(params->pppRetMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_release_external_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_release_external_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hExternalMem = ";

  ur::details::printPtr(os, *(params->phExternalMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_free_mapped_linear_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_free_mapped_linear_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_supports_importing_handle_type_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_bindless_images_supports_importing_handle_type_exp_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".memHandleType = ";

  os << *(params->pmemHandleType);

  os << ", ";
  os << ".pSupportedRet = ";

  ur::details::printPtr(os, *(params->ppSupportedRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_import_external_semaphore_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_import_external_semaphore_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".semHandleType = ";

  os << *(params->psemHandleType);

  os << ", ";
  os << ".pExternalSemaphoreDesc = ";

  ur::details::printPtr(os, *(params->ppExternalSemaphoreDesc));

  os << ", ";
  os << ".phExternalSemaphore = ";

  ur::details::printPtr(os, *(params->pphExternalSemaphore));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_release_external_semaphore_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_release_external_semaphore_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".hExternalSemaphore = ";

  ur::details::printPtr(os, *(params->phExternalSemaphore));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_wait_external_semaphore_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_wait_external_semaphore_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hSemaphore = ";

  ur::details::printPtr(os, *(params->phSemaphore));

  os << ", ";
  os << ".hasWaitValue = ";

  os << *(params->phasWaitValue);

  os << ", ";
  os << ".waitValue = ";

  os << *(params->pwaitValue);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_bindless_images_signal_external_semaphore_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_bindless_images_signal_external_semaphore_exp_params_t *params) {

  os << ".hQueue = ";

  ur::details::printPtr(os, *(params->phQueue));

  os << ", ";
  os << ".hSemaphore = ";

  ur::details::printPtr(os, *(params->phSemaphore));

  os << ", ";
  os << ".hasSignalValue = ";

  os << *(params->phasSignalValue);

  os << ", ";
  os << ".signalValue = ";

  os << *(params->psignalValue);

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_command_buffer_create_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pCommandBufferDesc = ";

  ur::details::printPtr(os, *(params->ppCommandBufferDesc));

  os << ", ";
  os << ".phCommandBuffer = ";

  ur::details::printPtr(os, *(params->pphCommandBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_retain_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_command_buffer_retain_exp_params_t
               *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_release_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_command_buffer_release_exp_params_t
               *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_finalize_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_command_buffer_finalize_exp_params_t
               *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_kernel_launch_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_kernel_launch_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".workDim = ";

  os << *(params->pworkDim);

  os << ", ";
  os << ".pGlobalWorkOffset = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkOffset));

  os << ", ";
  os << ".pGlobalWorkSize = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkSize));

  os << ", ";
  os << ".pLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppLocalWorkSize));

  os << ", ";
  os << ".numKernelAlternatives = ";

  os << *(params->pnumKernelAlternatives);

  os << ", ";
  os << ".phKernelAlternatives = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphKernelAlternatives)));
  if (*(params->pphKernelAlternatives) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumKernelAlternatives; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphKernelAlternatives))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_kernel_launch_with_args_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_command_buffer_append_kernel_launch_with_args_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hKernel = ";

  ur::details::printPtr(os, *(params->phKernel));

  os << ", ";
  os << ".workDim = ";

  os << *(params->pworkDim);

  os << ", ";
  os << ".pGlobalWorkOffset = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkOffset));

  os << ", ";
  os << ".pGlobalWorkSize = ";

  ur::details::printPtr(os, *(params->ppGlobalWorkSize));

  os << ", ";
  os << ".pLocalWorkSize = ";

  ur::details::printPtr(os, *(params->ppLocalWorkSize));

  os << ", ";
  os << ".numArgs = ";

  os << *(params->pnumArgs);

  os << ", ";
  os << ".pArgs = ";
  ur::details::printPtr(os, reinterpret_cast<const void *>(*(params->ppArgs)));
  if (*(params->ppArgs) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumArgs; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppArgs))[i];
    }
    os << "}";
  }

  os << ", ";
  os << ".numKernelAlternatives = ";

  os << *(params->pnumKernelAlternatives);

  os << ", ";
  os << ".phKernelAlternatives = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphKernelAlternatives)));
  if (*(params->pphKernelAlternatives) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumKernelAlternatives; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphKernelAlternatives))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_usm_memcpy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_usm_memcpy_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_append_usm_fill_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_command_buffer_append_usm_fill_exp_params_t
        *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".pMemory = ";

  ur::details::printPtr(os, *(params->ppMemory));

  os << ", ";
  os << ".pPattern = ";

  ur::details::printPtr(os, *(params->ppPattern));

  os << ", ";
  os << ".patternSize = ";

  os << *(params->ppatternSize);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_copy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_copy_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hSrcMem = ";

  ur::details::printPtr(os, *(params->phSrcMem));

  os << ", ";
  os << ".hDstMem = ";

  ur::details::printPtr(os, *(params->phDstMem));

  os << ", ";
  os << ".srcOffset = ";

  os << *(params->psrcOffset);

  os << ", ";
  os << ".dstOffset = ";

  os << *(params->pdstOffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_write_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_write_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_read_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_read_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_copy_rect_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_copy_rect_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hSrcMem = ";

  ur::details::printPtr(os, *(params->phSrcMem));

  os << ", ";
  os << ".hDstMem = ";

  ur::details::printPtr(os, *(params->phDstMem));

  os << ", ";
  os << ".srcOrigin = ";

  os << *(params->psrcOrigin);

  os << ", ";
  os << ".dstOrigin = ";

  os << *(params->pdstOrigin);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".srcRowPitch = ";

  os << *(params->psrcRowPitch);

  os << ", ";
  os << ".srcSlicePitch = ";

  os << *(params->psrcSlicePitch);

  os << ", ";
  os << ".dstRowPitch = ";

  os << *(params->pdstRowPitch);

  os << ", ";
  os << ".dstSlicePitch = ";

  os << *(params->pdstSlicePitch);

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_write_rect_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os, [[maybe_unused]] const struct
    ur_command_buffer_append_mem_buffer_write_rect_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".bufferOffset = ";

  os << *(params->pbufferOffset);

  os << ", ";
  os << ".hostOffset = ";

  os << *(params->phostOffset);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".bufferRowPitch = ";

  os << *(params->pbufferRowPitch);

  os << ", ";
  os << ".bufferSlicePitch = ";

  os << *(params->pbufferSlicePitch);

  os << ", ";
  os << ".hostRowPitch = ";

  os << *(params->phostRowPitch);

  os << ", ";
  os << ".hostSlicePitch = ";

  os << *(params->phostSlicePitch);

  os << ", ";
  os << ".pSrc = ";

  ur::details::printPtr(os, *(params->ppSrc));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_read_rect_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_read_rect_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".bufferOffset = ";

  os << *(params->pbufferOffset);

  os << ", ";
  os << ".hostOffset = ";

  os << *(params->phostOffset);

  os << ", ";
  os << ".region = ";

  os << *(params->pregion);

  os << ", ";
  os << ".bufferRowPitch = ";

  os << *(params->pbufferRowPitch);

  os << ", ";
  os << ".bufferSlicePitch = ";

  os << *(params->pbufferSlicePitch);

  os << ", ";
  os << ".hostRowPitch = ";

  os << *(params->phostRowPitch);

  os << ", ";
  os << ".hostSlicePitch = ";

  os << *(params->phostSlicePitch);

  os << ", ";
  os << ".pDst = ";

  ur::details::printPtr(os, *(params->ppDst));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_mem_buffer_fill_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_mem_buffer_fill_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".hBuffer = ";

  ur::details::printPtr(os, *(params->phBuffer));

  os << ", ";
  os << ".pPattern = ";

  ur::details::printPtr(os, *(params->ppPattern));

  os << ", ";
  os << ".patternSize = ";

  os << *(params->ppatternSize);

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_usm_prefetch_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_usm_prefetch_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".pMemory = ";

  ur::details::printPtr(os, *(params->ppMemory));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_usm_migration_flag_t>(os, *(params->pflags));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_usm_advise_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_usm_advise_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".pMemory = ";

  ur::details::printPtr(os, *(params->ppMemory));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".advice = ";

  ur::details::printFlag<ur_usm_advice_flag_t>(os, *(params->padvice));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  os << ", ";
  os << ".phCommand = ";

  ur::details::printPtr(os, *(params->pphCommand));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_append_native_command_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_append_native_command_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".pfnNativeCommand = ";

  os << reinterpret_cast<void *>(*(params->ppfnNativeCommand));

  os << ", ";
  os << ".pData = ";

  ur::details::printPtr(os, *(params->ppData));

  os << ", ";
  os << ".hChildCommandBuffer = ";

  ur::details::printPtr(os, *(params->phChildCommandBuffer));

  os << ", ";
  os << ".numSyncPointsInWaitList = ";

  os << *(params->pnumSyncPointsInWaitList);

  os << ", ";
  os << ".pSyncPointWaitList = ";

  ur::details::printPtr(os, *(params->ppSyncPointWaitList));

  os << ", ";
  os << ".pSyncPoint = ";

  ur::details::printPtr(os, *(params->ppSyncPoint));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_update_kernel_launch_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_update_kernel_launch_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".numKernelUpdates = ";

  os << *(params->pnumKernelUpdates);

  os << ", ";
  os << ".pUpdateKernelLaunch = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->ppUpdateKernelLaunch)));
  if (*(params->ppUpdateKernelLaunch) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumKernelUpdates; ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << (*(params->ppUpdateKernelLaunch))[i];
    }
    os << "}";
  }

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_update_signal_event_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_update_signal_event_exp_params_t *params) {

  os << ".hCommand = ";

  ur::details::printPtr(os, *(params->phCommand));

  os << ", ";
  os << ".phSignalEvent = ";

  ur::details::printPtr(os, *(params->pphSignalEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_update_wait_events_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_update_wait_events_exp_params_t *params) {

  os << ".hCommand = ";

  ur::details::printPtr(os, *(params->phCommand));

  os << ", ";
  os << ".numEventsInWaitList = ";

  os << *(params->pnumEventsInWaitList);

  os << ", ";
  os << ".phEventWaitList = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphEventWaitList)));
  if (*(params->pphEventWaitList) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pnumEventsInWaitList; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphEventWaitList))[i]);
    }
    os << "}";
  }

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_command_buffer_get_info_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_command_buffer_get_info_exp_params_t
               *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_command_buffer_get_native_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_command_buffer_get_native_handle_exp_params_t *params) {

  os << ".hCommandBuffer = ";

  ur::details::printPtr(os, *(params->phCommandBuffer));

  os << ", ";
  os << ".phNativeCommandBuffer = ";

  ur::details::printPtr(os, *(params->pphNativeCommandBuffer));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_create_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_graph_create_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".phGraph = ";

  ur::details::printPtr(os, *(params->pphGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_instantiate_graph_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_graph_instantiate_graph_exp_params_t
               *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".phExecGraph = ";

  ur::details::printPtr(os, *(params->pphExecGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_destroy_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_graph_destroy_exp_params_t *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_executable_graph_destroy_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_graph_executable_graph_destroy_exp_params_t
        *params) {

  os << ".hExecutableGraph = ";

  ur::details::printPtr(os, *(params->phExecutableGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_is_empty_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_graph_is_empty_exp_params_t *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".pResult = ";

  ur::details::printPtr(os, *(params->ppResult));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_get_id_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_graph_get_id_exp_params_t *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".pGraphId = ";

  ur::details::printPtr(os, *(params->ppGraphId));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_set_destruction_callback_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_graph_set_destruction_callback_exp_params_t
        *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".pfnCallback = ";

  os << reinterpret_cast<void *>(*(params->ppfnCallback));

  os << ", ";
  os << ".pUserData = ";

  ur::details::printPtr(os, *(params->ppUserData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_dump_contents_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_graph_dump_contents_exp_params_t *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".filePath = ";

  ur::details::printPtr(os, *(params->pfilePath));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_graph_get_native_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_graph_get_native_handle_exp_params_t
               *params) {

  os << ".hGraph = ";

  ur::details::printPtr(os, *(params->phGraph));

  os << ", ";
  os << ".phNativeGraph = ";

  ur::details::printPtr(os, *(params->pphNativeGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_graph_executable_graph_get_native_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_graph_executable_graph_get_native_handle_exp_params_t *params) {

  os << ".hExecutableGraph = ";

  ur::details::printPtr(os, *(params->phExecutableGraph));

  os << ", ";
  os << ".phNativeExecutableGraph = ";

  ur::details::printPtr(os, *(params->pphNativeExecutableGraph));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_get_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_ipc_get_mem_handle_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  os << ", ";
  os << ".ppIPCMemHandleData = ";

  ur::details::printPtr(os, *(params->pppIPCMemHandleData));

  os << ", ";
  os << ".pIPCMemHandleDataSizeRet = ";

  ur::details::printPtr(os, *(params->ppIPCMemHandleDataSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_put_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_ipc_put_mem_handle_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pIPCMemHandleData = ";

  ur::details::printPtr(os, *(params->ppIPCMemHandleData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_open_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_ipc_open_mem_handle_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pIPCMemHandleData = ";

  os << *(params->ppIPCMemHandleData);

  os << ", ";
  os << ".ipcMemHandleDataSize = ";

  os << *(params->pipcMemHandleDataSize);

  os << ", ";
  os << ".ppMem = ";

  os << *(params->pppMem);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_close_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_close_mem_handle_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_get_phys_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_get_phys_mem_handle_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hPhysMem = ";

  ur::details::printPtr(os, *(params->phPhysMem));

  os << ", ";
  os << ".ppIPCPhysMemHandleData = ";

  ur::details::printPtr(os, *(params->pppIPCPhysMemHandleData));

  os << ", ";
  os << ".pIPCPhysMemHandleDataSizeRet = ";

  ur::details::printPtr(os, *(params->ppIPCPhysMemHandleDataSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_put_phys_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_put_phys_mem_handle_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pIPCPhysMemHandleData = ";

  ur::details::printPtr(os, *(params->ppIPCPhysMemHandleData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_open_phys_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_ipc_open_phys_mem_handle_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pIPCPhysMemHandleData = ";

  os << *(params->ppIPCPhysMemHandleData);

  os << ", ";
  os << ".ipcPhysMemHandleDataSize = ";

  os << *(params->pipcPhysMemHandleDataSize);

  os << ", ";
  os << ".phPhysMem = ";

  ur::details::printPtr(os, *(params->pphPhysMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_close_phys_mem_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_ipc_close_phys_mem_handle_exp_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hPhysMem = ";

  ur::details::printPtr(os, *(params->phPhysMem));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_get_event_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_get_event_handle_exp_params_t
               *params) {

  os << ".hEvent = ";

  ur::details::printPtr(os, *(params->phEvent));

  os << ", ";
  os << ".ppIPCEventHandleData = ";

  ur::details::printPtr(os, *(params->pppIPCEventHandleData));

  os << ", ";
  os << ".pIPCEventHandleDataSizeRet = ";

  ur::details::printPtr(os, *(params->ppIPCEventHandleDataSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_put_event_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_put_event_handle_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pIPCEventHandleData = ";

  ur::details::printPtr(os, *(params->ppIPCEventHandleData));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_ipc_open_event_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_ipc_open_event_handle_exp_params_t
               *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pIPCEventHandleData = ";

  os << *(params->ppIPCEventHandleData);

  os << ", ";
  os << ".ipcEventHandleDataSize = ";

  os << *(params->pipcEventHandleDataSize);

  os << ", ";
  os << ".phEvent = ";

  ur::details::printPtr(os, *(params->pphEvent));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_memory_export_alloc_exportable_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_memory_export_alloc_exportable_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".alignment = ";

  os << *(params->palignment);

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".handleTypeToExport = ";

  os << *(params->phandleTypeToExport);

  os << ", ";
  os << ".ppMem = ";

  os << *(params->pppMem);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_memory_export_free_exportable_memory_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_memory_export_free_exportable_memory_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_memory_export_export_memory_handle_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_memory_export_export_memory_handle_exp_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".handleTypeToExport = ";

  os << *(params->phandleTypeToExport);

  os << ", ";
  os << ".pMem = ";

  os << *(params->ppMem);

  os << ", ";
  os << ".pMemHandleRet = ";

  os << *(params->ppMemHandleRet);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_p2p_enable_peer_access_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_p2p_enable_peer_access_exp_params_t
        *params) {

  os << ".commandDevice = ";

  ur::details::printPtr(os, *(params->pcommandDevice));

  os << ", ";
  os << ".peerDevice = ";

  ur::details::printPtr(os, *(params->ppeerDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_p2p_disable_peer_access_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_p2p_disable_peer_access_exp_params_t
        *params) {

  os << ".commandDevice = ";

  ur::details::printPtr(os, *(params->pcommandDevice));

  os << ", ";
  os << ".peerDevice = ";

  ur::details::printPtr(os, *(params->ppeerDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_usm_p2p_peer_access_get_info_exp_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_usm_p2p_peer_access_get_info_exp_params_t
        *params) {

  os << ".commandDevice = ";

  ur::details::printPtr(os, *(params->pcommandDevice));

  os << ", ";
  os << ".peerDevice = ";

  ur::details::printPtr(os, *(params->ppeerDevice));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_init_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_loader_init_params_t *params) {

  os << ".device_flags = ";

  ur::details::printFlag<ur_device_init_flag_t>(os, *(params->pdevice_flags));

  os << ", ";
  os << ".hLoaderConfig = ";

  ur::details::printPtr(os, *(params->phLoaderConfig));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_loader_tear_down_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_loader_tear_down_params_t *params) {

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_granularity_get_info_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_virtual_mem_granularity_get_info_params_t
        *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".allocationSize = ";

  os << *(params->pallocationSize);

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_reserve_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_virtual_mem_reserve_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".ppStart = ";

  ur::details::printPtr(os, *(params->pppStart));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_free_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_virtual_mem_free_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_map_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_virtual_mem_map_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".hPhysicalMem = ";

  ur::details::printPtr(os, *(params->phPhysicalMem));

  os << ", ";
  os << ".offset = ";

  os << *(params->poffset);

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_virtual_mem_access_flag_t>(os, *(params->pflags));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_unmap_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_virtual_mem_unmap_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_set_access_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_virtual_mem_set_access_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".flags = ";

  ur::details::printFlag<ur_virtual_mem_access_flag_t>(os, *(params->pflags));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_virtual_mem_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_virtual_mem_get_info_params_t *params) {

  os << ".hContext = ";

  ur::details::printPtr(os, *(params->phContext));

  os << ", ";
  os << ".pStart = ";

  ur::details::printPtr(os, *(params->ppStart));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_get_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_get_params_t *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".DeviceType = ";

  os << *(params->pDeviceType);

  os << ", ";
  os << ".NumEntries = ";

  os << *(params->pNumEntries);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pNumEntries; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pNumDevices = ";

  ur::details::printPtr(os, *(params->ppNumDevices));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_get_selected_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_device_get_selected_params_t *params) {

  os << ".hPlatform = ";

  ur::details::printPtr(os, *(params->phPlatform));

  os << ", ";
  os << ".DeviceType = ";

  os << *(params->pDeviceType);

  os << ", ";
  os << ".NumEntries = ";

  os << *(params->pNumEntries);

  os << ", ";
  os << ".phDevices = ";
  ur::details::printPtr(os,
                        reinterpret_cast<const void *>(*(params->pphDevices)));
  if (*(params->pphDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pNumEntries; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pNumDevices = ";

  ur::details::printPtr(os, *(params->ppNumDevices));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_get_info_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_get_info_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".propName = ";

  os << *(params->ppropName);

  os << ", ";
  os << ".propSize = ";

  os << *(params->ppropSize);

  os << ", ";
  os << ".pPropValue = ";
  ur::details::printTagged(os, *(params->ppPropValue), *(params->ppropName),
                           *(params->ppropSize));

  os << ", ";
  os << ".pPropSizeRet = ";

  ur::details::printPtr(os, *(params->ppPropSizeRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_retain_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_retain_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_release_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_release_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_partition_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_partition_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".NumDevices = ";

  os << *(params->pNumDevices);

  os << ", ";
  os << ".phSubDevices = ";
  ur::details::printPtr(
      os, reinterpret_cast<const void *>(*(params->pphSubDevices)));
  if (*(params->pphSubDevices) != NULL) {
    os << " {";
    for (size_t i = 0; i < *params->pNumDevices; ++i) {
      if (i != 0) {
        os << ", ";
      }

      ur::details::printPtr(os, (*(params->pphSubDevices))[i]);
    }
    os << "}";
  }

  os << ", ";
  os << ".pNumDevicesRet = ";

  ur::details::printPtr(os, *(params->ppNumDevicesRet));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_select_binary_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_device_select_binary_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pBinaries = ";

  ur::details::printPtr(os, *(params->ppBinaries));

  os << ", ";
  os << ".NumBinaries = ";

  os << *(params->pNumBinaries);

  os << ", ";
  os << ".pSelectedBinary = ";

  ur::details::printPtr(os, *(params->ppSelectedBinary));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_get_native_handle_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_get_native_handle_params_t
               *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".phNativeDevice = ";

  ur::details::printPtr(os, *(params->pphNativeDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_create_with_native_handle_params_t
/// type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_device_create_with_native_handle_params_t
        *params) {

  os << ".hNativeDevice = ";

  ur::details::printPtr(os,
                        reinterpret_cast<void *>(*(params->phNativeDevice)));

  os << ", ";
  os << ".hAdapter = ";

  ur::details::printPtr(os, *(params->phAdapter));

  os << ", ";
  os << ".pProperties = ";

  ur::details::printPtr(os, *(params->ppProperties));

  os << ", ";
  os << ".phDevice = ";

  ur::details::printPtr(os, *(params->pphDevice));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_get_global_timestamps_params_t type
/// @returns
///     std::ostream &
inline std::ostream &operator<<(
    std::ostream &os,
    [[maybe_unused]] const struct ur_device_get_global_timestamps_params_t
        *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".pDeviceTimestamp = ";

  ur::details::printPtr(os, *(params->ppDeviceTimestamp));

  os << ", ";
  os << ".pHostTimestamp = ";

  ur::details::printPtr(os, *(params->ppHostTimestamp));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the
/// ur_device_check_binary_compatibility_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os, [[maybe_unused]] const struct
           ur_device_check_binary_compatibility_exp_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  os << ", ";
  os << ".format = ";

  os << *(params->pformat);

  os << ", ";
  os << ".pBinary = ";

  ur::details::printPtr(os, *(params->ppBinary));

  os << ", ";
  os << ".size = ";

  os << *(params->psize);

  os << ", ";
  os << ".pIsCompatible = ";

  ur::details::printPtr(os, *(params->ppIsCompatible));

  return os;
}

///////////////////////////////////////////////////////////////////////////////
/// @brief Print operator for the ur_device_wait_exp_params_t type
/// @returns
///     std::ostream &
inline std::ostream &
operator<<(std::ostream &os,
           [[maybe_unused]] const struct ur_device_wait_exp_params_t *params) {

  os << ".hDevice = ";

  ur::details::printPtr(os, *(params->phDevice));

  return os;
}

inline std::ostream &operator<<(std::ostream &os,
                                [[maybe_unused]] const ur_bool_t value) {
  os << (value ? "true" : "false");
  return os;
}

namespace ur::details {
///////////////////////////////////////////////////////////////////////////////
// @brief Print pointer value
template <typename T>
inline ur_result_t printPtr(std::ostream &os, const T *ptr) {
  if (ptr == nullptr) {
    os << "nullptr";
  } else if constexpr (std::is_pointer_v<T>) {
    os << (const void *)(ptr) << " (";
    printPtr(os, *ptr);
    os << ")";
  } else if constexpr (std::is_void_v<T> || is_handle_v<T *>) {
    os << (const void *)ptr;
  } else if constexpr (std::is_same_v<std::remove_cv_t<T>, char>) {
    os << (const void *)(ptr) << " (";
    os << ptr;
    os << ")";
  } else {
    os << (const void *)(ptr) << " (";
    os << *ptr;
    os << ")";
  }

  return UR_RESULT_SUCCESS;
}

///////////////////////////////////////////////////////////////////////////////
// @brief Print array of literals
template <size_t size, typename T>
inline ur_result_t printArray(std::ostream &os, const T *ptr) {
  if (ptr == NULL) {
    return printPtr(os, ptr);
  }

  for (size_t i = 0; i < size; i++) {
    if (i != 0) {
      os << ", ";
    }

    os << ptr[i];
  }

  return UR_RESULT_SUCCESS;
}
} // namespace ur::details

namespace ur::extras {
///////////////////////////////////////////////////////////////////////////////
/// @brief Print function parameters
/// @returns
///     - ::UR_RESULT_SUCCESS
///     - ::UR_RESULT_ERROR_INVALID_ENUMERATION
///     - ::UR_RESULT_ERROR_INVALID_NULL_POINTER
///         - `NULL == params`
inline ur_result_t UR_APICALL printFunctionParams(std::ostream &os,
                                                  ur_function_t function,
                                                  const void *params) {
  if (!params) {
    return UR_RESULT_ERROR_INVALID_NULL_POINTER;
  }

  switch (function) {
  case UR_FUNCTION_LOADER_CONFIG_CREATE: {
    os << (const struct ur_loader_config_create_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_RETAIN: {
    os << (const struct ur_loader_config_retain_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_RELEASE: {
    os << (const struct ur_loader_config_release_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_GET_INFO: {
    os << (const struct ur_loader_config_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_ENABLE_LAYER: {
    os << (const struct ur_loader_config_enable_layer_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_SET_CODE_LOCATION_CALLBACK: {
    os << (const struct ur_loader_config_set_code_location_callback_params_t *)
            params;
  } break;
  case UR_FUNCTION_LOADER_CONFIG_SET_MOCKING_ENABLED: {
    os << (const struct ur_loader_config_set_mocking_enabled_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_GET: {
    os << (const struct ur_adapter_get_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_RELEASE: {
    os << (const struct ur_adapter_release_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_RETAIN: {
    os << (const struct ur_adapter_retain_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_GET_LAST_ERROR: {
    os << (const struct ur_adapter_get_last_error_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_GET_INFO: {
    os << (const struct ur_adapter_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK: {
    os << (const struct ur_adapter_set_logger_callback_params_t *)params;
  } break;
  case UR_FUNCTION_ADAPTER_SET_LOGGER_CALLBACK_LEVEL: {
    os << (const struct ur_adapter_set_logger_callback_level_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_GET: {
    os << (const struct ur_platform_get_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_GET_INFO: {
    os << (const struct ur_platform_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_GET_NATIVE_HANDLE: {
    os << (const struct ur_platform_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_platform_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_GET_API_VERSION: {
    os << (const struct ur_platform_get_api_version_params_t *)params;
  } break;
  case UR_FUNCTION_PLATFORM_GET_BACKEND_OPTION: {
    os << (const struct ur_platform_get_backend_option_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_CREATE: {
    os << (const struct ur_context_create_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_RETAIN: {
    os << (const struct ur_context_retain_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_RELEASE: {
    os << (const struct ur_context_release_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_GET_INFO: {
    os << (const struct ur_context_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_GET_NATIVE_HANDLE: {
    os << (const struct ur_context_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_context_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_CONTEXT_SET_EXTENDED_DELETER: {
    os << (const struct ur_context_set_extended_deleter_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_GET_INFO: {
    os << (const struct ur_event_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_GET_PROFILING_INFO: {
    os << (const struct ur_event_get_profiling_info_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_WAIT: {
    os << (const struct ur_event_wait_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_RETAIN: {
    os << (const struct ur_event_retain_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_RELEASE: {
    os << (const struct ur_event_release_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_GET_NATIVE_HANDLE: {
    os << (const struct ur_event_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_event_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_SET_CALLBACK: {
    os << (const struct ur_event_set_callback_params_t *)params;
  } break;
  case UR_FUNCTION_EVENT_CREATE_EXP: {
    os << (const struct ur_event_create_exp_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_IL: {
    os << (const struct ur_program_create_with_il_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_BINARY: {
    os << (const struct ur_program_create_with_binary_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_BUILD: {
    os << (const struct ur_program_build_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_DYNAMIC_LINK_EXP: {
    os << (const struct ur_program_dynamic_link_exp_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_BUILD_EXP: {
    os << (const struct ur_program_build_exp_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_COMPILE: {
    os << (const struct ur_program_compile_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_COMPILE_EXP: {
    os << (const struct ur_program_compile_exp_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_LINK: {
    os << (const struct ur_program_link_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_LINK_EXP: {
    os << (const struct ur_program_link_exp_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_RETAIN: {
    os << (const struct ur_program_retain_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_RELEASE: {
    os << (const struct ur_program_release_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_GET_FUNCTION_POINTER: {
    os << (const struct ur_program_get_function_pointer_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_GET_GLOBAL_VARIABLE_POINTER: {
    os << (const struct ur_program_get_global_variable_pointer_params_t *)
            params;
  } break;
  case UR_FUNCTION_PROGRAM_GET_INFO: {
    os << (const struct ur_program_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_GET_BUILD_INFO: {
    os << (const struct ur_program_get_build_info_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_SET_SPECIALIZATION_CONSTANTS: {
    os << (const struct ur_program_set_specialization_constants_params_t *)
            params;
  } break;
  case UR_FUNCTION_PROGRAM_GET_NATIVE_HANDLE: {
    os << (const struct ur_program_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_PROGRAM_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_program_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_CREATE: {
    os << (const struct ur_kernel_create_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_GET_INFO: {
    os << (const struct ur_kernel_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_GET_GROUP_INFO: {
    os << (const struct ur_kernel_get_group_info_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_GET_SUB_GROUP_INFO: {
    os << (const struct ur_kernel_get_sub_group_info_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_RETAIN: {
    os << (const struct ur_kernel_retain_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_RELEASE: {
    os << (const struct ur_kernel_release_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_GET_NATIVE_HANDLE: {
    os << (const struct ur_kernel_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_kernel_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE: {
    os << (const struct ur_kernel_get_suggested_local_work_size_params_t *)
            params;
  } break;
  case UR_FUNCTION_KERNEL_GET_SUGGESTED_LOCAL_WORK_SIZE_WITH_ARGS: {
    os << (const struct
           ur_kernel_get_suggested_local_work_size_with_args_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_SET_EXEC_INFO: {
    os << (const struct ur_kernel_set_exec_info_params_t *)params;
  } break;
  case UR_FUNCTION_KERNEL_SET_SPECIALIZATION_CONSTANTS: {
    os << (const struct ur_kernel_set_specialization_constants_params_t *)
            params;
  } break;
  case UR_FUNCTION_KERNEL_SUGGEST_MAX_COOPERATIVE_GROUP_COUNT: {
    os << (const struct ur_kernel_suggest_max_cooperative_group_count_params_t
               *)params;
  } break;
  case UR_FUNCTION_QUEUE_GET_INFO: {
    os << (const struct ur_queue_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_CREATE: {
    os << (const struct ur_queue_create_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_RETAIN: {
    os << (const struct ur_queue_retain_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_RELEASE: {
    os << (const struct ur_queue_release_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_GET_NATIVE_HANDLE: {
    os << (const struct ur_queue_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_queue_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_FINISH: {
    os << (const struct ur_queue_finish_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_FLUSH: {
    os << (const struct ur_queue_flush_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_BEGIN_GRAPH_CAPTURE_EXP: {
    os << (const struct ur_queue_begin_graph_capture_exp_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_BEGIN_CAPTURE_INTO_GRAPH_EXP: {
    os << (const struct ur_queue_begin_capture_into_graph_exp_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_END_GRAPH_CAPTURE_EXP: {
    os << (const struct ur_queue_end_graph_capture_exp_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_IS_GRAPH_CAPTURE_ENABLED_EXP: {
    os << (const struct ur_queue_is_graph_capture_enabled_exp_params_t *)params;
  } break;
  case UR_FUNCTION_QUEUE_GET_GRAPH_EXP: {
    os << (const struct ur_queue_get_graph_exp_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_CREATE: {
    os << (const struct ur_sampler_create_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_RETAIN: {
    os << (const struct ur_sampler_retain_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_RELEASE: {
    os << (const struct ur_sampler_release_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_GET_INFO: {
    os << (const struct ur_sampler_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_GET_NATIVE_HANDLE: {
    os << (const struct ur_sampler_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_SAMPLER_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_sampler_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_IMAGE_CREATE: {
    os << (const struct ur_mem_image_create_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_BUFFER_CREATE: {
    os << (const struct ur_mem_buffer_create_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_RETAIN: {
    os << (const struct ur_mem_retain_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_RELEASE: {
    os << (const struct ur_mem_release_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_BUFFER_PARTITION: {
    os << (const struct ur_mem_buffer_partition_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_GET_NATIVE_HANDLE: {
    os << (const struct ur_mem_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_BUFFER_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_mem_buffer_create_with_native_handle_params_t *)
            params;
  } break;
  case UR_FUNCTION_MEM_IMAGE_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_mem_image_create_with_native_handle_params_t *)
            params;
  } break;
  case UR_FUNCTION_MEM_GET_INFO: {
    os << (const struct ur_mem_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_MEM_IMAGE_GET_INFO: {
    os << (const struct ur_mem_image_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_PHYSICAL_MEM_CREATE: {
    os << (const struct ur_physical_mem_create_params_t *)params;
  } break;
  case UR_FUNCTION_PHYSICAL_MEM_RETAIN: {
    os << (const struct ur_physical_mem_retain_params_t *)params;
  } break;
  case UR_FUNCTION_PHYSICAL_MEM_RELEASE: {
    os << (const struct ur_physical_mem_release_params_t *)params;
  } break;
  case UR_FUNCTION_PHYSICAL_MEM_GET_INFO: {
    os << (const struct ur_physical_mem_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT: {
    os << (const struct ur_enqueue_events_wait_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER: {
    os << (const struct ur_enqueue_events_wait_with_barrier_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ: {
    os << (const struct ur_enqueue_mem_buffer_read_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE: {
    os << (const struct ur_enqueue_mem_buffer_write_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_READ_RECT: {
    os << (const struct ur_enqueue_mem_buffer_read_rect_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_WRITE_RECT: {
    os << (const struct ur_enqueue_mem_buffer_write_rect_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY: {
    os << (const struct ur_enqueue_mem_buffer_copy_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_COPY_RECT: {
    os << (const struct ur_enqueue_mem_buffer_copy_rect_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_FILL: {
    os << (const struct ur_enqueue_mem_buffer_fill_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_READ: {
    os << (const struct ur_enqueue_mem_image_read_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_WRITE: {
    os << (const struct ur_enqueue_mem_image_write_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_IMAGE_COPY: {
    os << (const struct ur_enqueue_mem_image_copy_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_BUFFER_MAP: {
    os << (const struct ur_enqueue_mem_buffer_map_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_MEM_UNMAP: {
    os << (const struct ur_enqueue_mem_unmap_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_FILL: {
    os << (const struct ur_enqueue_usm_fill_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_MEMCPY: {
    os << (const struct ur_enqueue_usm_memcpy_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_PREFETCH: {
    os << (const struct ur_enqueue_usm_prefetch_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_ADVISE: {
    os << (const struct ur_enqueue_usm_advise_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_FILL_2D: {
    os << (const struct ur_enqueue_usm_fill_2d_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_MEMCPY_2D: {
    os << (const struct ur_enqueue_usm_memcpy_2d_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_WRITE: {
    os << (const struct ur_enqueue_device_global_variable_write_params_t *)
            params;
  } break;
  case UR_FUNCTION_ENQUEUE_DEVICE_GLOBAL_VARIABLE_READ: {
    os << (const struct ur_enqueue_device_global_variable_read_params_t *)
            params;
  } break;
  case UR_FUNCTION_ENQUEUE_READ_HOST_PIPE: {
    os << (const struct ur_enqueue_read_host_pipe_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_WRITE_HOST_PIPE: {
    os << (const struct ur_enqueue_write_host_pipe_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_KERNEL_LAUNCH_WITH_ARGS_EXP: {
    os << (const struct ur_enqueue_kernel_launch_with_args_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_ENQUEUE_EVENTS_WAIT_WITH_BARRIER_EXT: {
    os << (const struct ur_enqueue_events_wait_with_barrier_ext_params_t *)
            params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_DEVICE_ALLOC_EXP: {
    os << (const struct ur_enqueue_usm_device_alloc_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_SHARED_ALLOC_EXP: {
    os << (const struct ur_enqueue_usm_shared_alloc_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_HOST_ALLOC_EXP: {
    os << (const struct ur_enqueue_usm_host_alloc_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_USM_FREE_EXP: {
    os << (const struct ur_enqueue_usm_free_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_TIMESTAMP_RECORDING_EXP: {
    os << (const struct ur_enqueue_timestamp_recording_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_COMMAND_BUFFER_EXP: {
    os << (const struct ur_enqueue_command_buffer_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_HOST_TASK_EXP: {
    os << (const struct ur_enqueue_host_task_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_NATIVE_COMMAND_EXP: {
    os << (const struct ur_enqueue_native_command_exp_params_t *)params;
  } break;
  case UR_FUNCTION_ENQUEUE_GRAPH_EXP: {
    os << (const struct ur_enqueue_graph_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_HOST_ALLOC: {
    os << (const struct ur_usm_host_alloc_params_t *)params;
  } break;
  case UR_FUNCTION_USM_DEVICE_ALLOC: {
    os << (const struct ur_usm_device_alloc_params_t *)params;
  } break;
  case UR_FUNCTION_USM_SHARED_ALLOC: {
    os << (const struct ur_usm_shared_alloc_params_t *)params;
  } break;
  case UR_FUNCTION_USM_FREE: {
    os << (const struct ur_usm_free_params_t *)params;
  } break;
  case UR_FUNCTION_USM_GET_MEM_ALLOC_INFO: {
    os << (const struct ur_usm_get_mem_alloc_info_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_CREATE: {
    os << (const struct ur_usm_pool_create_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_RETAIN: {
    os << (const struct ur_usm_pool_retain_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_RELEASE: {
    os << (const struct ur_usm_pool_release_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_GET_INFO: {
    os << (const struct ur_usm_pool_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_CREATE_EXP: {
    os << (const struct ur_usm_pool_create_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_DESTROY_EXP: {
    os << (const struct ur_usm_pool_destroy_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_GET_DEFAULT_DEVICE_POOL_EXP: {
    os << (const struct ur_usm_pool_get_default_device_pool_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_USM_POOL_GET_INFO_EXP: {
    os << (const struct ur_usm_pool_get_info_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_SET_INFO_EXP: {
    os << (const struct ur_usm_pool_set_info_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_SET_DEVICE_POOL_EXP: {
    os << (const struct ur_usm_pool_set_device_pool_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_GET_DEVICE_POOL_EXP: {
    os << (const struct ur_usm_pool_get_device_pool_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_POOL_TRIM_TO_EXP: {
    os << (const struct ur_usm_pool_trim_to_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_PITCHED_ALLOC_EXP: {
    os << (const struct ur_usm_pitched_alloc_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_GET_HANDLE_FOR_ADDRESS_RANGE_EXP: {
    os << (const struct ur_usm_get_handle_for_address_range_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_USM_CONTEXT_MEMCPY_EXP: {
    os << (const struct ur_usm_context_memcpy_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_HOST_ALLOC_UNREGISTER_EXP: {
    os << (const struct ur_usm_host_alloc_unregister_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_HOST_ALLOC_REGISTER_EXP: {
    os << (const struct ur_usm_host_alloc_register_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_IMPORT_EXP: {
    os << (const struct ur_usm_import_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_RELEASE_EXP: {
    os << (const struct ur_usm_release_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_HANDLE_DESTROY_EXP: {
    os << (const struct
           ur_bindless_images_unsampled_image_handle_destroy_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_HANDLE_DESTROY_EXP: {
    os << (const struct
           ur_bindless_images_sampled_image_handle_destroy_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_ALLOCATE_EXP: {
    os << (const struct ur_bindless_images_image_allocate_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_FREE_EXP: {
    os << (const struct ur_bindless_images_image_free_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_UNSAMPLED_IMAGE_CREATE_EXP: {
    os << (const struct ur_bindless_images_unsampled_image_create_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_SAMPLED_IMAGE_CREATE_EXP: {
    os << (const struct ur_bindless_images_sampled_image_create_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_COPY_EXP: {
    os << (const struct ur_bindless_images_image_copy_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMAGE_GET_INFO_EXP: {
    os << (const struct ur_bindless_images_image_get_info_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_MEMORY_HANDLE_TYPE_SUPPORT_EXP: {
    os << (const struct
           ur_bindless_images_get_image_memory_handle_type_support_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_UNSAMPLED_HANDLE_SUPPORT_EXP: {
    os << (const struct
           ur_bindless_images_get_image_unsampled_handle_support_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_GET_IMAGE_SAMPLED_HANDLE_SUPPORT_EXP: {
    os << (const struct
           ur_bindless_images_get_image_sampled_handle_support_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_GET_LEVEL_EXP: {
    os << (const struct ur_bindless_images_mipmap_get_level_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_MIPMAP_FREE_EXP: {
    os << (const struct ur_bindless_images_mipmap_free_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_MEMORY_EXP: {
    os << (const struct ur_bindless_images_import_external_memory_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_ARRAY_EXP: {
    os << (const struct ur_bindless_images_map_external_array_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_MAP_EXTERNAL_LINEAR_MEMORY_EXP: {
    os << (const struct
           ur_bindless_images_map_external_linear_memory_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_MEMORY_EXP: {
    os << (const struct ur_bindless_images_release_external_memory_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_FREE_MAPPED_LINEAR_MEMORY_EXP: {
    os << (const struct
           ur_bindless_images_free_mapped_linear_memory_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_SUPPORTS_IMPORTING_HANDLE_TYPE_EXP: {
    os << (const struct
           ur_bindless_images_supports_importing_handle_type_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_IMPORT_EXTERNAL_SEMAPHORE_EXP: {
    os << (const struct
           ur_bindless_images_import_external_semaphore_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_RELEASE_EXTERNAL_SEMAPHORE_EXP: {
    os << (const struct
           ur_bindless_images_release_external_semaphore_exp_params_t *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_WAIT_EXTERNAL_SEMAPHORE_EXP: {
    os << (const struct ur_bindless_images_wait_external_semaphore_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_BINDLESS_IMAGES_SIGNAL_EXTERNAL_SEMAPHORE_EXP: {
    os << (const struct
           ur_bindless_images_signal_external_semaphore_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_CREATE_EXP: {
    os << (const struct ur_command_buffer_create_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_RETAIN_EXP: {
    os << (const struct ur_command_buffer_retain_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_RELEASE_EXP: {
    os << (const struct ur_command_buffer_release_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_FINALIZE_EXP: {
    os << (const struct ur_command_buffer_finalize_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_EXP: {
    os << (const struct ur_command_buffer_append_kernel_launch_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_KERNEL_LAUNCH_WITH_ARGS_EXP: {
    os << (const struct
           ur_command_buffer_append_kernel_launch_with_args_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_MEMCPY_EXP: {
    os << (const struct ur_command_buffer_append_usm_memcpy_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_FILL_EXP: {
    os << (const struct ur_command_buffer_append_usm_fill_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_EXP: {
    os << (const struct ur_command_buffer_append_mem_buffer_copy_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_EXP: {
    os << (const struct ur_command_buffer_append_mem_buffer_write_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_EXP: {
    os << (const struct ur_command_buffer_append_mem_buffer_read_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_COPY_RECT_EXP: {
    os << (const struct
           ur_command_buffer_append_mem_buffer_copy_rect_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_WRITE_RECT_EXP: {
    os << (const struct
           ur_command_buffer_append_mem_buffer_write_rect_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_READ_RECT_EXP: {
    os << (const struct
           ur_command_buffer_append_mem_buffer_read_rect_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_MEM_BUFFER_FILL_EXP: {
    os << (const struct ur_command_buffer_append_mem_buffer_fill_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_PREFETCH_EXP: {
    os << (const struct ur_command_buffer_append_usm_prefetch_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_USM_ADVISE_EXP: {
    os << (const struct ur_command_buffer_append_usm_advise_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_APPEND_NATIVE_COMMAND_EXP: {
    os << (const struct ur_command_buffer_append_native_command_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_KERNEL_LAUNCH_EXP: {
    os << (const struct ur_command_buffer_update_kernel_launch_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_SIGNAL_EVENT_EXP: {
    os << (const struct ur_command_buffer_update_signal_event_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_UPDATE_WAIT_EVENTS_EXP: {
    os << (const struct ur_command_buffer_update_wait_events_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_GET_INFO_EXP: {
    os << (const struct ur_command_buffer_get_info_exp_params_t *)params;
  } break;
  case UR_FUNCTION_COMMAND_BUFFER_GET_NATIVE_HANDLE_EXP: {
    os << (const struct ur_command_buffer_get_native_handle_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_GRAPH_CREATE_EXP: {
    os << (const struct ur_graph_create_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_INSTANTIATE_GRAPH_EXP: {
    os << (const struct ur_graph_instantiate_graph_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_DESTROY_EXP: {
    os << (const struct ur_graph_destroy_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_DESTROY_EXP: {
    os << (const struct ur_graph_executable_graph_destroy_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_IS_EMPTY_EXP: {
    os << (const struct ur_graph_is_empty_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_GET_ID_EXP: {
    os << (const struct ur_graph_get_id_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_SET_DESTRUCTION_CALLBACK_EXP: {
    os << (const struct ur_graph_set_destruction_callback_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_DUMP_CONTENTS_EXP: {
    os << (const struct ur_graph_dump_contents_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_GET_NATIVE_HANDLE_EXP: {
    os << (const struct ur_graph_get_native_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_GRAPH_EXECUTABLE_GRAPH_GET_NATIVE_HANDLE_EXP: {
    os << (const struct ur_graph_executable_graph_get_native_handle_exp_params_t
               *)params;
  } break;
  case UR_FUNCTION_IPC_GET_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_get_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_PUT_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_put_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_OPEN_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_open_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_CLOSE_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_close_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_GET_PHYS_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_get_phys_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_PUT_PHYS_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_put_phys_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_OPEN_PHYS_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_open_phys_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_CLOSE_PHYS_MEM_HANDLE_EXP: {
    os << (const struct ur_ipc_close_phys_mem_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_GET_EVENT_HANDLE_EXP: {
    os << (const struct ur_ipc_get_event_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_PUT_EVENT_HANDLE_EXP: {
    os << (const struct ur_ipc_put_event_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_IPC_OPEN_EVENT_HANDLE_EXP: {
    os << (const struct ur_ipc_open_event_handle_exp_params_t *)params;
  } break;
  case UR_FUNCTION_MEMORY_EXPORT_ALLOC_EXPORTABLE_MEMORY_EXP: {
    os << (const struct ur_memory_export_alloc_exportable_memory_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_MEMORY_EXPORT_FREE_EXPORTABLE_MEMORY_EXP: {
    os << (const struct ur_memory_export_free_exportable_memory_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_MEMORY_EXPORT_EXPORT_MEMORY_HANDLE_EXP: {
    os << (const struct ur_memory_export_export_memory_handle_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_USM_P2P_ENABLE_PEER_ACCESS_EXP: {
    os << (const struct ur_usm_p2p_enable_peer_access_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_P2P_DISABLE_PEER_ACCESS_EXP: {
    os << (const struct ur_usm_p2p_disable_peer_access_exp_params_t *)params;
  } break;
  case UR_FUNCTION_USM_P2P_PEER_ACCESS_GET_INFO_EXP: {
    os << (const struct ur_usm_p2p_peer_access_get_info_exp_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_INIT: {
    os << (const struct ur_loader_init_params_t *)params;
  } break;
  case UR_FUNCTION_LOADER_TEAR_DOWN: {
    os << (const struct ur_loader_tear_down_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_GRANULARITY_GET_INFO: {
    os << (const struct ur_virtual_mem_granularity_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_RESERVE: {
    os << (const struct ur_virtual_mem_reserve_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_FREE: {
    os << (const struct ur_virtual_mem_free_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_MAP: {
    os << (const struct ur_virtual_mem_map_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_UNMAP: {
    os << (const struct ur_virtual_mem_unmap_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_SET_ACCESS: {
    os << (const struct ur_virtual_mem_set_access_params_t *)params;
  } break;
  case UR_FUNCTION_VIRTUAL_MEM_GET_INFO: {
    os << (const struct ur_virtual_mem_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_GET: {
    os << (const struct ur_device_get_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_GET_SELECTED: {
    os << (const struct ur_device_get_selected_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_GET_INFO: {
    os << (const struct ur_device_get_info_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_RETAIN: {
    os << (const struct ur_device_retain_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_RELEASE: {
    os << (const struct ur_device_release_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_PARTITION: {
    os << (const struct ur_device_partition_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_SELECT_BINARY: {
    os << (const struct ur_device_select_binary_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_GET_NATIVE_HANDLE: {
    os << (const struct ur_device_get_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_CREATE_WITH_NATIVE_HANDLE: {
    os << (const struct ur_device_create_with_native_handle_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_GET_GLOBAL_TIMESTAMPS: {
    os << (const struct ur_device_get_global_timestamps_params_t *)params;
  } break;
  case UR_FUNCTION_DEVICE_CHECK_BINARY_COMPATIBILITY_EXP: {
    os << (const struct ur_device_check_binary_compatibility_exp_params_t *)
            params;
  } break;
  case UR_FUNCTION_DEVICE_WAIT_EXP: {
    os << (const struct ur_device_wait_exp_params_t *)params;
  } break;
  default:
    return UR_RESULT_ERROR_INVALID_ENUMERATION;
  }
  return UR_RESULT_SUCCESS;
}
} // namespace ur::extras

#endif /* UR_PRINT_HPP */
