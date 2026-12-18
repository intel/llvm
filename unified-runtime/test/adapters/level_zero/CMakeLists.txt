# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

add_ur_lit_testsuite(level_zero)
add_dependencies(check-unified-runtime-adapter check-unified-runtime-level_zero)

# Level Zero tests use the ShTest runner rather than the gtest runner since many tests
# have requirements and special options

function(add_l0_loader_kernels_test name)
    add_conformance_kernels_test(${name} ${ARGN})
    target_link_libraries(${name}-test PRIVATE
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    target_include_directories(${name}-test PRIVATE
        LevelZeroLoader-Headers
    )
endfunction()

function(add_l0_loader_devices_test name)
    add_conformance_devices_test(${name} ${ARGN})
    target_link_libraries(${name}-test PRIVATE
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    target_include_directories(${name}-test PRIVATE
        LevelZeroLoader-Headers
    )
endfunction()

if(NOT UR_FOUND_DPCXX)
    # Tests that require kernels can't be used if we aren't generating
    # device binaries
    message(WARNING
        "UR_DPCXX is not defined, skipping kernels' tests for L0")
else()
    add_conformance_kernels_test(link urProgramLink.cpp)
    add_l0_loader_kernels_test(kernel_create urKernelCreateWithNativeHandle.cpp)
    add_l0_loader_kernels_test(event_create urEventCreateWithNativeHandle.cpp)
    add_conformance_kernels_test(enqueue_alloc enqueue_alloc.cpp)
    add_conformance_kernels_test(usm_ops_ordering_l0 urEnqueueUSMOperationsOrderingL0.cpp)
endif()

add_testing_binary(confirm_version confirm_version.cpp)

add_gtest_test(sysman_free_memory sysman_free_memory.cpp)
target_link_libraries(sysman_free_memory-test PRIVATE LevelZeroLoader-Headers)
target_include_directories(sysman_free_memory-test PRIVATE
    "${PROJECT_SOURCE_DIR}/source/adapters/level_zero/common")

add_l0_loader_devices_test(ze_calls event_cache_tests.cpp)
add_l0_loader_devices_test(context_destroy_error context_destroy_error_tests.cpp)
add_l0_loader_devices_test(multi_queue multi_device_event_cache_tests.cpp)
add_l0_loader_devices_test(float_atomics_ext urDeviceGetInfoFloatAtomics.cpp)
add_l0_loader_devices_test(free_memory_info urDeviceGetInfoFreeMemory.cpp)
add_l0_loader_devices_test(bindless_images_info urDeviceGetInfoBindlessImages.cpp)
add_l0_loader_devices_test(queue_priority_v1 queue_priority.cpp)
add_l0_loader_devices_test(command_buffer_wait_list command_buffer_wait_list.cpp)

add_conformance_devices_test(ipc ipc.cpp)
target_link_libraries(ipc-test PRIVATE ur_umf)

add_conformance_devices_test(mem_buffer_map urEnqueueMemBufferMapHostPtr.cpp)
add_conformance_devices_test(device_select_binary urDeviceSelectBinary.cpp)
add_conformance_devices_test(cross_queue_wait urEnqueueCrossQueueWaitFinish.cpp)
add_conformance_devices_test(immediate_waits_on_batched_event urEnqueueImmediateWaitsOnBatchedEvent.cpp)

add_l0_loader_devices_test(mem_buffer_create_with_native_handle urMemBufferCreateWithNativeHandleShared.cpp)

if(UR_BUILD_ADAPTER_L0_V2)
    add_subdirectory(v2)
endif()
