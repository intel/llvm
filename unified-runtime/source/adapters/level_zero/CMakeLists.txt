# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(UR_BUILD_ADAPTER_L0 OR UR_BUILD_ADAPTER_L0_V2)
    set(UR_L0_COMMON_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/common/device.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/platform.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/usm_pooling_disabled.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/ze_intel_ext.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/adapter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/device.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/platform.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/program.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/image_common.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/virtual_mem.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/sampler.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/enqueued_pool.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/memory_export.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/address_range_handle.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../ur/ur.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/kernel_helpers.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/memory_helpers.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/mutable_helpers.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/shared_helpers.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/command_buffer_command.cpp
    )

    add_library(ur_adapter_level_zero_common OBJECT ${UR_L0_COMMON_SOURCES})

    add_ur_target_compile_options(ur_adapter_level_zero_common)

    # The common code needs the same include paths as adapters
    target_include_directories(ur_adapter_level_zero_common PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../"
        "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ur"
        LevelZeroLoader-Headers
    )

    # If shared code depends on this define, keep it here so both adapters inherit
    target_compile_definitions(ur_adapter_level_zero_common PUBLIC
        UR_STATIC_LEVEL_ZERO
    )

    # Keep the warning suppression that applied to the shared code
    target_compile_options(ur_adapter_level_zero_common PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/wd4805 /wd4244>
    )

    target_link_libraries(ur_adapter_level_zero_common PUBLIC
        ${PROJECT_NAME}::headers
        ${PROJECT_NAME}::common
        umf::umf
        umf::headers
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    set_target_properties(ur_adapter_level_zero_common PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )
endif()

if(UR_STANDALONE_BUILD AND (UR_STATIC_ADAPTER_L0 OR UR_STATIC_ADAPTER_L0_V2))
    set(ADAPTER_L0_TARGETS_TO_INSTALL LevelZeroLoader LevelZeroLoader-Headers)
    # 'utils' target from 'level-zero-loader' includes path which is prefixed
    # in the source directory, this breaks the installation of 'utils' target.
    if(TARGET level_zero_utils)
        set_target_properties(level_zero_utils PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "")
        list(APPEND ADAPTER_L0_TARGETS_TO_INSTALL level_zero_utils)
    endif()
    if(TARGET ze_loader)
        list(APPEND ADAPTER_L0_TARGETS_TO_INSTALL ze_loader)
    endif()
    # Use the 'unified-runtime' component so a component-scoped install (the
    # Windows debug sub-build) captures the debug-CRT ze_loader: a static
    # adapter doesn't absorb its PRIVATE ze_loader dep, so the consumer links it.
    install(TARGETS ${ADAPTER_L0_TARGETS_TO_INSTALL}
        EXPORT ${PROJECT_NAME}-targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT unified-runtime
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT unified-runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT unified-runtime
    )

    install(TARGETS ur_adapter_level_zero_common
        EXPORT ${PROJECT_NAME}-targets
        OBJECTS DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

if(UR_BUILD_ADAPTER_L0)
    set(ADAPTER_LIB_TYPE SHARED)
    if(UR_STATIC_ADAPTER_L0)
        set(ADAPTER_LIB_TYPE STATIC)
    endif()

    add_ur_adapter(ur_adapter_level_zero ${ADAPTER_LIB_TYPE}
        ${CMAKE_CURRENT_SOURCE_DIR}/common.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/program.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/image_common.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/physical_mem.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/sampler.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/kernel_helpers.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/memory_helpers.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/common/helpers/mutable_helpers.hpp

        ${CMAKE_CURRENT_SOURCE_DIR}/adapter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/async_alloc.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/command_buffer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/context.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/enqueue_native.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ur_interface_loader_common_forwarders.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ur_interface_loader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/event.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/usm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/memory.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/queue.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/image.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/graph.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/physical_mem.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/usm_p2p.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ur_level_zero.cpp
    )
    install_ur_library(ur_adapter_level_zero)

    target_link_libraries(ur_adapter_level_zero PRIVATE
        ur_adapter_level_zero_common
    )

    target_compile_definitions(ur_adapter_level_zero PUBLIC UR_STATIC_LEVEL_ZERO)
    if(UR_STATIC_ADAPTER_L0)
        target_compile_definitions(ur_adapter_level_zero PUBLIC UR_STATIC_ADAPTER_LEVEL_ZERO)
        # Neutralize dllexport/dllimport annotations on MSVC: the generated .cpp
        # files use UR_APIEXPORT/UR_APICALL but a static library must not have
        # __declspec(dllimport) on definitions (causes C2375) and does not need
        # __declspec(dllexport) either.
        target_compile_definitions(ur_adapter_level_zero PRIVATE
            UR_APIEXPORT=
            UR_APICALL=
            UR_DLLEXPORT=
        )
    endif()

    # Ensure UR flags are propagated to level zero
    # Note: UR compile options cause issues under MSVC
    if(NOT MSVC)
        foreach(TARGET IN ITEMS ze_loader ze_validation_layer ze_tracing_layer ze_null)
            if (TARGET ${TARGET})
                add_ur_target_compile_options(${TARGET})
                add_ur_target_link_options(${TARGET})
                target_compile_options(${TARGET} PRIVATE
                    $<$<CXX_COMPILER_ID:GNU,Clang,Intel,IntelLLVM>:-Wno-error -Wno-unused-parameter>
                    $<$<CXX_COMPILER_ID:MSVC>:/WX- /UUNICODE>
                )
            endif()
        endforeach()
    endif()

    # TODO: fix level_zero adapter conversion warnings
    target_compile_options(ur_adapter_level_zero PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/wd4805 /wd4244>
    )

    set_target_properties(ur_adapter_level_zero PROPERTIES
        VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
        SOVERSION "${PROJECT_VERSION_MAJOR}"
    )

    target_link_libraries(ur_adapter_level_zero PRIVATE
        ${PROJECT_NAME}::headers
        ${PROJECT_NAME}::common
        ${PROJECT_NAME}::umf
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    target_include_directories(ur_adapter_level_zero PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../"
        LevelZeroLoader-Headers
    )
endif()

if(UR_BUILD_ADAPTER_L0_V2)
    set(ADAPTER_V2_LIB_TYPE SHARED)
    if(UR_STATIC_ADAPTER_L0_V2)
        set(ADAPTER_V2_LIB_TYPE STATIC)
    endif()

    add_ur_adapter(ur_adapter_level_zero_v2 ${ADAPTER_V2_LIB_TYPE}
        # v2-only sources
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_buffer.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_list_cache.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_list_manager.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/context.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_pool_cache.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_pool.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_provider_counter.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_provider_normal.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_provider.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/graph.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/kernel.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/memory.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/physical_mem.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/lockable.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_api.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_batched.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_immediate_in_order.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_immediate_out_of_order.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/usm.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/api.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_buffer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_list_cache.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/command_list_manager.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/context.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_pool_cache.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_pool.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_provider_counter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event_provider_normal.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/event.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/ipc_event.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/kernel.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/memory.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/physical_mem.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_api.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_batched.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_create.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_immediate_in_order.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/queue_immediate_out_of_order.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/usm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/usm_p2p.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/ur_interface_loader_common_forwarders.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/ur_interface_loader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/adapter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/device.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/v2/platform.cpp
    )
    install_ur_library(ur_adapter_level_zero_v2)

    target_link_libraries(ur_adapter_level_zero_v2 PRIVATE
        ur_adapter_level_zero_common
    )

    if(NOT WIN32)
        # api.cpp contains NOT_SUPPORTED functions-only
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/v2/api.cpp
            PROPERTIES APPEND_STRING PROPERTY COMPILE_FLAGS "-Wno-unused-parameter")
    endif()

    target_compile_definitions(ur_adapter_level_zero_v2 PUBLIC UR_STATIC_LEVEL_ZERO)
    if(UR_STATIC_ADAPTER_L0_V2)
        target_compile_definitions(ur_adapter_level_zero_v2 PUBLIC UR_STATIC_ADAPTER_LEVEL_ZERO_V2)
        # Neutralize dllexport/dllimport annotations on MSVC: the generated .cpp
        # files use UR_APIEXPORT/UR_APICALL but a static library must not have
        # __declspec(dllimport) on definitions (causes C2375) and does not need
        # __declspec(dllexport) either.
        target_compile_definitions(ur_adapter_level_zero_v2 PRIVATE
            UR_APIEXPORT=
            UR_APICALL=
            UR_DLLEXPORT=
        )
    endif()

    # TODO: fix level_zero adapter conversion warnings
    target_compile_options(ur_adapter_level_zero_v2 PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/wd4805 /wd4244>
    )

    set_target_properties(ur_adapter_level_zero_v2 PROPERTIES
        VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
        SOVERSION "${PROJECT_VERSION_MAJOR}"
    )

    target_link_libraries(ur_adapter_level_zero_v2 PRIVATE
        ${PROJECT_NAME}::headers
        ${PROJECT_NAME}::common
        ${PROJECT_NAME}::umf
        LevelZeroLoader
        LevelZeroLoader-Headers
    )

    target_include_directories(ur_adapter_level_zero_v2 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../.."
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ur"
        LevelZeroLoader-Headers
    )
endif()
