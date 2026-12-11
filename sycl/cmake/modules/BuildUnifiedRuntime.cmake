# Builds in-tree UR

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../unified-runtime/cmake")
include(helpers)

# TODO: taken from sycl/plugins/CMakeLists.txt - maybe we should handle this
# within UR (although it is an obscure warning that the build system here
# seems to specifically enable)
if ("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang|IntelLLVM" )
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-covered-switch-default")
endif()


option(SYCL_UR_BUILD_TESTS "Build tests for UR" OFF)
set(UR_BUILD_TESTS "${SYCL_UR_BUILD_TESTS}" CACHE BOOL "" FORCE)
# UR tests require the examples to be built
set(UR_BUILD_EXAMPLES "${SYCL_UR_BUILD_TESTS}" CACHE BOOL "" FORCE)

option(SYCL_UR_FORMAT_CPP_STYLE "Format code style of UR C++ sources" OFF)
set(UR_FORMAT_CPP_STYLE "${SYCL_UR_FORMAT_CPP_STYLE}" CACHE BOOL "" FORCE)

option(SYCL_UR_ENABLE_ASSERTIONS "Enable assertions for all UR build types" OFF)
set(UR_ENABLE_ASSERTIONS "${SYCL_UR_ENABLE_ASSERTIONS}" CACHE BOOL "" FORCE)

# Here we override the defaults to unified-runtime
set(UR_BUILD_XPTI_LIBS OFF CACHE BOOL "")
set(UR_ENABLE_SYMBOLIZER ON CACHE BOOL "Enable symbolizer for sanitizer layer.")
set(UR_ENABLE_TRACING ON CACHE BOOL "")

set(UR_EXTERNAL_DEPENDENCIES "sycl-headers" CACHE STRING
  "List of external CMake targets for executables/libraries to depend on" FORCE)

# Force fetch Level Zero loader and headers from github.com
option(SYCL_UR_FORCE_FETCH_LEVEL_ZERO "Force fetching Level Zero even if preinstalled loader is found" OFF)
set(UR_FORCE_FETCH_LEVEL_ZERO "${SYCL_UR_FORCE_FETCH_LEVEL_ZERO}" CACHE BOOL "" FORCE)

if("level_zero" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_L0 ON)
endif()
if("level_zero_v2" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_L0_V2 ON)
endif()
if("cuda" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_CUDA ON)
endif()
if("hip" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_HIP ON)
  if (SYCL_ENABLE_EXTENSION_JIT)
    set(UR_ENABLE_COMGR ON)
  endif()
endif()
if("opencl" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_OPENCL ON)
endif()
if("native_cpu" IN_LIST SYCL_ENABLE_BACKENDS)
  set(UR_BUILD_ADAPTER_NATIVE_CPU ON)
endif()

# Disable errors from warnings while building the UR.
# And remember origin flags before doing that.
set(CMAKE_CXX_FLAGS_BAK "${CMAKE_CXX_FLAGS}")
if(WIN32)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /WX-")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /WX-")
  # FIXME: Unified runtime build fails with /DUNICODE
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /UUNICODE")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /UUNICODE")
  # USE_Z7 forces use of /Z7 instead of /Zi which is broken with (s)ccache
  set(USE_Z7 ON)
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wno-error")
endif()

set(UR_INTREE_SOURCE_DIR "${LLVM_SOURCE_DIR}/../unified-runtime")
cmake_path(NORMAL_PATH UR_INTREE_SOURCE_DIR OUTPUT_VARIABLE UR_INTREE_SOURCE_DIR)

if(NOT IS_DIRECTORY "${UR_INTREE_SOURCE_DIR}")
  message(FATAL_ERROR "unified-runtime folder not found at repo root")
endif()

set(UR_INTREE_BINARY_DIR ${LLVM_BINARY_DIR}/unified-runtime)
set(UNIFIED_RUNTIME_SOURCE_DIR
  "${UR_INTREE_SOURCE_DIR}" CACHE PATH
  "Path to Unified Runtime Headers" FORCE)
set(UMF_BUILD_EXAMPLES OFF CACHE INTERNAL "EXAMPLES")
# Due to the use of dependentloadflag and no installer for UMF and hwloc we need
# to link statically on windows
if(WIN32)
  set(UMF_BUILD_SHARED_LIBRARY OFF CACHE INTERNAL "Build UMF shared library")
  set(UMF_LINK_HWLOC_STATICALLY ON CACHE INTERNAL "static HWLOC")
endif()


# Initialize UR_STATIC_LOADER before the XPTI check.
# If not set, UR initializes it later, inside add_subdirectory().
option(UR_STATIC_LOADER "Build loader as a static library" ON)

# The in-tree static UR libraries use /MD even in Debug configurations,
# so force the release CRT XPTI library.
if(WIN32 AND UR_STATIC_LOADER)
  set(UR_XPTI_TARGET xpti)
endif()

add_subdirectory(${UNIFIED_RUNTIME_SOURCE_DIR} ${UR_INTREE_BINARY_DIR})

# Restore original flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS_BAK}")

if(WIN32 AND UR_STATIC_LOADER)
  # ur_loader/ur_common go into the /MD sycl runtime, so everything linked with
  # them must match. Create a list of the adapters for all enabled backends that
  # need to be updated.
  list(TRANSFORM SYCL_ENABLE_BACKENDS PREPEND "ur_adapter_"
    OUTPUT_VARIABLE _ur_crt_targets)
  # Add the remaining targets that don't match the "ur_adapter_*" pattern.
  list(APPEND _ur_crt_targets
    ur_loader ur_common ur_adapter_level_zero_common ze_loader level_zero_utils
    urinfo ur_collector collector test_collector hwloc
    # The level-zero loader's own sample links directly against ze_loader, so
    # it needs the same forced CRT or lld-link rejects the CRT mismatch.
    zello_world)
  foreach(_ur_target IN LISTS _ur_crt_targets)
    if(TARGET ${_ur_target})
      # Force the release CRT (/MD), even in Debug builds.
      set_target_properties(${_ur_target} PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    endif()
  endforeach()
  foreach(_umf_target umf umf_ba umf_coarse umf_utils)
    if(TARGET ${_umf_target})
      get_target_property(_umf_compile_options ${_umf_target} COMPILE_OPTIONS)
      string(REPLACE "/MD$<$<CONFIG:Debug>:d>" "/MD"
        _umf_compile_options "${_umf_compile_options}")
      set_target_properties(${_umf_target} PROPERTIES
        COMPILE_OPTIONS "${_umf_compile_options}")
    endif()
  endforeach()
endif()

set(UNIFIED_RUNTIME_INCLUDE_DIR "${UNIFIED_RUNTIME_SOURCE_DIR}/include")
set(UNIFIED_RUNTIME_SRC_INCLUDE_DIR "${UNIFIED_RUNTIME_SOURCE_DIR}/source")
set(UNIFIED_RUNTIME_COMMON_INCLUDE_DIR "${UNIFIED_RUNTIME_SOURCE_DIR}/source/common")

add_library(UnifiedRuntimeLoader ALIAS ur_loader)
add_library(UnifiedRuntimeCommon ALIAS ur_common)
# ur_umf only exists when some enabled backend actually links UMF (see
# UR_UMF_REQUIRED in unified-runtime/source/common/CMakeLists.txt).
if(TARGET ur_umf)
  add_library(UnifiedMemoryFramework ALIAS ur_umf)
endif()

add_library(UnifiedRuntime-Headers INTERFACE)

target_include_directories(UnifiedRuntime-Headers
  INTERFACE
    "${UNIFIED_RUNTIME_INCLUDE_DIR}"
)

find_package(Threads REQUIRED)

if(TARGET UnifiedRuntimeLoader)
  get_target_property(_ur_loader_type ur_loader TYPE)
  # If the UR loader is built as a static lib, it is linked into the SYCL
  # runtime, so do not install it.
  if(NOT _ur_loader_type STREQUAL "STATIC_LIBRARY")
    install(TARGETS ur_loader
      LIBRARY DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT unified-runtime-loader
      ARCHIVE DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT unified-runtime-loader
      RUNTIME DESTINATION "bin" COMPONENT unified-runtime-loader
    )
  endif()

  # The loader dlopen()s its shared layers from its own directory, so they have
  # to be installed alongside it.
  if(TARGET ur_sanitizer_layer)
    install(TARGETS ur_sanitizer_layer
      LIBRARY DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT unified-runtime-loader
      RUNTIME DESTINATION "bin" COMPONENT unified-runtime-loader
    )
  endif()
endif()

add_custom_target(UnifiedRuntimeAdapters)

function(add_sycl_ur_adapter NAME)
  add_dependencies(UnifiedRuntimeAdapters ur_adapter_${NAME})

  ur_adapter_is_static(${NAME} adapter_is_static)
  # A static adapter is linked into the UR loader, so do not install it.
  if(NOT adapter_is_static)
    install(TARGETS ur_adapter_${NAME}
      LIBRARY DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT ur_adapter_${NAME}
      RUNTIME DESTINATION "bin" COMPONENT ur_adapter_${NAME})

    set_property(GLOBAL APPEND PROPERTY
      SYCL_TOOLCHAIN_INSTALL_COMPONENTS ur_adapter_${NAME})
  endif()
endfunction()

if("level_zero" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(level_zero)

  # TODO: L0 adapter does other... things in its cmake - make sure they get
  # added to the new build system
endif()

if("level_zero_v2" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(level_zero_v2)
endif()

if("cuda" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(cuda)
endif()

if("hip" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(hip)
endif()

if("opencl" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(opencl)
endif()

if("native_cpu" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(native_cpu)

  # Deal with OCK option
  option(NATIVECPU_USE_OCK "Use the oneAPI Construction Kit for Native CPU" ON)

  if(NATIVECPU_USE_OCK)
    message(STATUS "Compiling Native CPU adapter with OCK support.")
    target_compile_definitions(ur_adapter_native_cpu PRIVATE NATIVECPU_USE_OCK)
  else()
    message(WARNING "Compiling Native CPU adapter without OCK support.
    Some valid SYCL programs may not build or may have low performance.")
  endif()
endif()

if("offload" IN_LIST SYCL_ENABLE_BACKENDS)
  add_sycl_ur_adapter(offload)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL Windows)
  # On Windows, also build/install debug libraries with the d suffix that are
  # compiled with /MDd so users can link against these in debug builds.
  include(ExternalProject)
  set(URD_BINARY_DIR ${CMAKE_BINARY_DIR}/unified-runtimed)
  set(URD_INSTALL_DIR ${URD_BINARY_DIR}/install)

  # Adapters built by the subbuild. UR_BUILD_ADAPTER_OFFLOAD isn't forwarded to
  # it, so there is no debug offload adapter.
  set(_urd_adapters ${SYCL_ENABLE_BACKENDS})
  list(REMOVE_ITEM _urd_adapters offload)

  # Files installed by the subbuild. These are declared as byproducts so that
  # the copy commands below can depend on them.
  set(URD_BYPRODUCTS)
  list(APPEND URD_BYPRODUCTS ${URD_INSTALL_DIR}/lib/ur_loaderd.lib)
  # Static adapters that are linked into the static loader, and whether any of
  # them is a Level Zero adapter (which additionally needs ze_loader).
  set(_urd_static_adapters)
  set(_urd_static_l0 FALSE)
  if(UR_STATIC_LOADER)
    list(APPEND URD_BYPRODUCTS ${URD_INSTALL_DIR}/lib/ur_commond.lib)
    foreach(adapter ${_urd_adapters})
      ur_adapter_is_static(${adapter} adapter_is_static)
      # The Level Zero adapters use the abbreviated build flags
      # UR_BUILD_ADAPTER_L0 / _L0_V2 rather than the backend name.
      string(TOUPPER "${adapter}" adapter_upper)
      if(adapter_upper STREQUAL "LEVEL_ZERO")
        set(build_var "UR_BUILD_ADAPTER_L0")
      elseif(adapter_upper STREQUAL "LEVEL_ZERO_V2")
        set(build_var "UR_BUILD_ADAPTER_L0_V2")
      else()
        set(build_var "UR_BUILD_ADAPTER_${adapter_upper}")
      endif()
      if(adapter_is_static AND DEFINED ${build_var} AND ${build_var})
        list(APPEND _urd_static_adapters ${adapter})
        if(build_var STREQUAL "UR_BUILD_ADAPTER_L0" OR
           build_var STREQUAL "UR_BUILD_ADAPTER_L0_V2")
          set(_urd_static_l0 TRUE)
        endif()
      endif()
    endforeach()
    if(_urd_static_l0)
      list(APPEND URD_BYPRODUCTS ${URD_INSTALL_DIR}/lib/ze_loader.lib)
    endif()
  endif()
  # A static UMF and its private helper archives aren't installed, but are
  # copied from the subbuild's lib directory.
  if(NOT UMF_BUILD_SHARED_LIBRARY)
    foreach(_umf_lib umf umf_ba umf_utils umf_coarse)
      list(APPEND URD_BYPRODUCTS ${URD_BINARY_DIR}/lib/${_umf_lib}.lib)
    endforeach()
  endif()
  if(NOT UR_STATIC_LOADER)
    list(APPEND URD_BYPRODUCTS ${URD_INSTALL_DIR}/bin/ur_loaderd.dll)
  endif()
  # The .lib is the static archive of a static adapter or the import library of
  # a shared one; only shared adapters have a DLL.
  foreach(adapter ${_urd_adapters})
    list(APPEND URD_BYPRODUCTS
      ${URD_INSTALL_DIR}/lib/ur_adapter_${adapter}d.lib)
    ur_adapter_is_static(${adapter} adapter_is_static)
    if(NOT adapter_is_static)
      list(APPEND URD_BYPRODUCTS
        ${URD_INSTALL_DIR}/bin/ur_adapter_${adapter}d.dll)
    endif()
  endforeach()
  if(UMF_BUILD_SHARED_LIBRARY)
    list(APPEND URD_BYPRODUCTS
      ${URD_INSTALL_DIR}/bin/umfd.dll
      ${URD_INSTALL_DIR}/lib/umfd.lib)
  endif()

  # This creates a subbuild which can be used in dependencies with the
  # unified-runtimed target. It builds all targets and then invokes the
  # install-unified-runtime-libraries target to install the UR runtime
  # libraries. The full build is required because the install target does not
  # depend on everything it installs, e.g. umfd.lib.
  #
  # Both steps are part of the build step, rather than the install step, so
  # that the installed files can be declared with BUILD_BYPRODUCTS
  # (INSTALL_BYPRODUCTS requires CMake 3.26).
  #
  # BUILD_ALWAYS makes the subbuild run on every build, so that it checks
  # whether its own sources are out of date. Without it, the build step only
  # re-runs when its stamp file is outdated, and changes to UR would not cause
  # the debug libraries to be rebuilt. llvm_ExternalProject_Add does the same
  # for the in-tree LLVM runtimes.
  ExternalProject_Add(unified-runtimed
    SOURCE_DIR ${UNIFIED_RUNTIME_SOURCE_DIR}
    BINARY_DIR ${URD_BINARY_DIR}
    INSTALL_DIR ${URD_INSTALL_DIR}
    BUILD_ALWAYS ON
    BUILD_BYPRODUCTS ${URD_BYPRODUCTS}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config Debug
    COMMAND ${CMAKE_COMMAND}
      --build <BINARY_DIR> --config Debug
      --target install-unified-runtime-libraries
    INSTALL_COMMAND ""
    CMAKE_CACHE_ARGS
      -DCMAKE_BUILD_TYPE:STRING=Debug
      -DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreadedDebugDLL
      -DCMAKE_INSTALL_PREFIX:STRING=<INSTALL_DIR>
      # Enable d suffix on libraries
      -DUR_USE_DEBUG_POSTFIX:BOOL=ON
      # Don't build unnecessary targets in subbuild.
      -DUR_BUILD_EXAMPLES:BOOL=OFF
      -DUR_BUILD_TESTS:BOOL=OFF
      -DUR_BUILD_TOOLS:BOOL=OFF
      # Sanitizer layer is not supported on Windows.
      -DUR_ENABLE_SYMBOLIZER:BOOL=OFF
      # Inherit settings from parent build.
      -DUR_ENABLE_TRACING:BOOL=${UR_ENABLE_TRACING}
      -DUR_ENABLE_COMGR:BOOL=${UR_ENABLE_COMGR}
      -DUR_BUILD_ADAPTER_L0:BOOL=${UR_BUILD_ADAPTER_L0}
      -DUR_BUILD_ADAPTER_L0_V2:BOOL=${UR_BUILD_ADAPTER_L0_V2}
      -DUR_BUILD_ADAPTER_OPENCL:BOOL=${UR_BUILD_ADAPTER_OPENCL}
      -DUR_BUILD_ADAPTER_CUDA:BOOL=${UR_BUILD_ADAPTER_CUDA}
      -DUR_BUILD_ADAPTER_HIP:BOOL=${UR_BUILD_ADAPTER_HIP}
      -DUR_BUILD_ADAPTER_NATIVE_CPU:BOOL=${UR_BUILD_ADAPTER_NATIVE_CPU}
      -DUR_STATIC_LOADER:BOOL=${UR_STATIC_LOADER}
      -DUR_STATIC_ADAPTER_L0:BOOL=${UR_STATIC_ADAPTER_L0}
      -DUR_STATIC_ADAPTER_L0_V2:BOOL=${UR_STATIC_ADAPTER_L0_V2}
      -DUR_STATIC_ADAPTER_OPENCL:BOOL=${UR_STATIC_ADAPTER_OPENCL}
      -DUMF_BUILD_EXAMPLES:BOOL=${UMF_BUILD_EXAMPLES}
      -DUMF_BUILD_SHARED_LIBRARY:BOOL=${UMF_BUILD_SHARED_LIBRARY}
      -DUMF_LINK_HWLOC_STATICALLY:BOOL=${UMF_LINK_HWLOC_STATICALLY}
      -DUMF_DISABLE_HWLOC:BOOL=${UMF_DISABLE_HWLOC}
      # Enable d suffix in UMF. This configures and builds UMF again in a nested
      # Debug build, which is only needed for a shared UMF: its DLL can't just
      # be renamed. A static UMF is copied from this subbuild below.
      -DUMF_USE_DEBUG_POSTFIX:BOOL=${UMF_BUILD_SHARED_LIBRARY}
  )

  # Copy the debug UR runtime libraries to <build>/bin & <build>/lib for use in
  # the parent build, e.g. integration testing.
  set(URD_COPY_FILES)
  macro(urd_copy_library_to_build library shared)
    if(${shared})
      list(APPEND URD_COPY_FILES
        ${LLVM_BINARY_DIR}/bin/${library}.dll
      )
      add_custom_command(
        OUTPUT
          ${LLVM_BINARY_DIR}/bin/${library}.dll
        COMMAND ${CMAKE_COMMAND} -E copy
          ${URD_INSTALL_DIR}/bin/${library}.dll
          ${LLVM_BINARY_DIR}/bin/${library}.dll
        DEPENDS ${URD_INSTALL_DIR}/bin/${library}.dll
      )
    endif()

    list(APPEND URD_COPY_FILES
      ${LLVM_BINARY_DIR}/lib/${library}.lib
    )
    add_custom_command(
      OUTPUT
        ${LLVM_BINARY_DIR}/lib/${library}.lib
      COMMAND ${CMAKE_COMMAND} -E copy
        ${URD_INSTALL_DIR}/lib/${library}.lib
        ${LLVM_BINARY_DIR}/lib/${library}.lib
      DEPENDS ${URD_INSTALL_DIR}/lib/${library}.lib
    )
  endmacro()

  urd_copy_library_to_build(ur_loaderd "NOT;${UR_STATIC_LOADER}")
  if(UR_STATIC_LOADER)
    # sycld can't reuse the release UnifiedRuntimeLoader target (CRT
    # mismatch). Bundle static debug deps as INTERFACE so we can
    # link using one name.
    urd_copy_library_to_build(ur_commond FALSE)
    add_library(UnifiedRuntimeLoaderDebug INTERFACE)
    target_link_libraries(UnifiedRuntimeLoaderDebug INTERFACE
      ${LLVM_BINARY_DIR}/lib/ur_loaderd.lib
      ${LLVM_BINARY_DIR}/lib/ur_commond.lib
      dbghelp)
    # Link static adapters into the loader
    foreach(adapter ${_urd_static_adapters})
      target_link_libraries(UnifiedRuntimeLoaderDebug INTERFACE
        ${LLVM_BINARY_DIR}/lib/ur_adapter_${adapter}d.lib)
    endforeach()
    # A static umfd.lib does not absorb its private helper archives, so link
    # them too. umfd and the helpers are copied below.
    target_link_libraries(UnifiedRuntimeLoaderDebug INTERFACE
      ${LLVM_BINARY_DIR}/lib/umfd.lib
      ${LLVM_BINARY_DIR}/lib/umf_bad.lib
      ${LLVM_BINARY_DIR}/lib/umf_utilsd.lib
      ${LLVM_BINARY_DIR}/lib/umf_coarsed.lib)
    if(_urd_static_l0)
      # The static L0 adapters need ze_loader. Copy the debug-CRT ze_loader
      # from the debug sub-build under a 'd' name (it has no debug postfix, so
      # copying it as-is would collide with the release in-tree ze_loader.lib).
      list(APPEND URD_COPY_FILES ${LLVM_BINARY_DIR}/lib/ze_loaderd.lib)
      add_custom_command(
        OUTPUT ${LLVM_BINARY_DIR}/lib/ze_loaderd.lib
        COMMAND ${CMAKE_COMMAND} -E copy
          ${URD_INSTALL_DIR}/lib/ze_loader.lib
          ${LLVM_BINARY_DIR}/lib/ze_loaderd.lib
        DEPENDS ${URD_INSTALL_DIR}/lib/ze_loader.lib
      )
      target_link_libraries(UnifiedRuntimeLoaderDebug INTERFACE
        ${LLVM_BINARY_DIR}/lib/ze_loaderd.lib)
    endif()
  endif()
  foreach(adapter ${_urd_adapters})
    ur_adapter_is_static(${adapter} adapter_is_static)
    if(adapter_is_static)
      set(shared FALSE)
    else()
      set(shared TRUE)
    endif()
    urd_copy_library_to_build(ur_adapter_${adapter}d "${shared}")
  endforeach()
  if(UMF_BUILD_SHARED_LIBRARY)
    # Also copy umfd.dll/umfd.lib
    urd_copy_library_to_build(umfd TRUE)
  else()
    # A static umf.lib doesn't absorb its private helper archives (umf_ba /
    # umf_utils / umf_coarse), so a consumer linking umfd.lib must link them
    # too. None of them are installed, but the debug sub-build produces them
    # (debug CRT) at ${URD_BINARY_DIR}/lib without a 'd' postfix, so copy them
    # under a 'd' name.
    foreach(_umf_lib umf umf_ba umf_utils umf_coarse)
      list(APPEND URD_COPY_FILES ${LLVM_BINARY_DIR}/lib/${_umf_lib}d.lib)
      add_custom_command(
        OUTPUT ${LLVM_BINARY_DIR}/lib/${_umf_lib}d.lib
        COMMAND ${CMAKE_COMMAND} -E copy
          ${URD_BINARY_DIR}/lib/${_umf_lib}.lib
          ${LLVM_BINARY_DIR}/lib/${_umf_lib}d.lib
        DEPENDS ${URD_BINARY_DIR}/lib/${_umf_lib}.lib
      )
    endforeach()
  endif()

  add_custom_target(unified-runtimed-build ALL DEPENDS ${URD_COPY_FILES})
  add_dependencies(unified-runtimed-build unified-runtimed)

  # Add the debug UR runtime libraries to the parent install.
  if(NOT UR_STATIC_LOADER)
    install(
      FILES ${URD_INSTALL_DIR}/bin/ur_loaderd.dll
      DESTINATION "bin" COMPONENT unified-runtime-loader)
  endif()
  foreach(adapter ${_urd_adapters})
    ur_adapter_is_static(${adapter} adapter_is_static)
    if(NOT adapter_is_static)
      install(
        FILES ${URD_INSTALL_DIR}/bin/ur_adapter_${adapter}d.dll
        DESTINATION "bin" COMPONENT ur_adapter_${adapter})
    endif()
  endforeach()
  if(UMF_BUILD_SHARED_LIBRARY)
    # Also install umfd.dll
    install(
      FILES ${URD_INSTALL_DIR}/bin/umfd.dll
      DESTINATION "bin" COMPONENT unified-memory-framework)
  endif()
endif()

if(TARGET umf)
  get_target_property(_umf_type umf TYPE)
  # If UMF is built as a static lib, it is linked into its consumers (the UR
  # loader and adapters), so do not install it.
  if(NOT _umf_type STREQUAL "STATIC_LIBRARY")
    install(TARGETS umf
      LIBRARY DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT unified-memory-framework
      ARCHIVE DESTINATION "lib${LLVM_LIBDIR_SUFFIX}" COMPONENT unified-memory-framework
      RUNTIME DESTINATION "bin" COMPONENT unified-memory-framework)
  endif()
endif()
