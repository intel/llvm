# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

function(link_l0_v2_adapter_sources test)
    if(NOT UR_STATIC_ADAPTER_L0_V2)
        target_sources(${test}-test PRIVATE
            $<TARGET_PROPERTY:ur_adapter_level_zero_v2,SOURCES>
        )
        target_link_libraries(${test}-test PRIVATE ur_adapter_level_zero_common)
    endif()

    target_link_libraries(${test}-test PRIVATE
        ${PROJECT_NAME}::umf
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    target_include_directories(${test}-test PRIVATE
        $<TARGET_PROPERTY:ur_adapter_level_zero_v2,INCLUDE_DIRECTORIES>
        ${PROJECT_SOURCE_DIR}/source/adapters
        ${PROJECT_SOURCE_DIR}/source/adapters/level_zero/v2
    )
endfunction()

function(add_l0_v2_devices_test test)
    add_conformance_devices_test(${test} ${ARGN})
    link_l0_v2_adapter_sources(${test})
endfunction()

function(add_l0_v2_kernels_test test)
    add_conformance_kernels_test(${test} ${ARGN})
    link_l0_v2_adapter_sources(${test})
endfunction()

add_l0_v2_devices_test(command_list_cache
    command_list_cache_test.cpp
)

add_l0_v2_devices_test(event_pool
    event_pool_test.cpp
)

add_l0_v2_devices_test(memory_residency
    memory_residency.cpp
)

add_l0_v2_devices_test(memory_alloc_device
    memory_alloc_device_test.cpp
)

add_l0_v2_devices_test(urIPCOpenPhysMemHandleExpInvalidHandleData
    urIPCOpenPhysMemHandleExpInvalidHandleData.cpp
)
target_include_directories(urIPCOpenPhysMemHandleExpInvalidHandleData-test PRIVATE
    ${UR_CONFORMANCE_TEST_DIR}/virtual_memory
)

add_l0_v2_devices_test(batched_queue
    batched_queue_test.cpp
)

add_l0_v2_devices_test(queue_priority
    queue_priority_test.cpp
)

add_l0_loader_devices_test(graph_external_events graph_external_events.cpp)

# Calls the L0v2 adapter entry points directly, bypassing the UR loader.
add_gtest_test(adapter_get_no_platforms urAdapterGetNoPlatforms.cpp)
link_l0_v2_adapter_sources(adapter_get_no_platforms)

if(NOT UR_FOUND_DPCXX)
    # Tests that require kernels can't be used if we aren't generating
    # device binaries
    message(WARNING
        "UR_DPCXX is not defined, skipping kernels' tests for L0v2")
else()
    add_l0_v2_kernels_test(deferred_kernel
        deferred_kernel.cpp
    )
    add_l0_loader_kernels_test(barrier_optimization barrier_optimization.cpp)
endif()
