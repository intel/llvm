

set(SYCL_JIT_RESOURCE_CPP "${CMAKE_CURRENT_BINARY_DIR}/resource.cpp")
set(SYCL_JIT_RESOURCE_OBJ "${CMAKE_CURRENT_BINARY_DIR}/resource.cpp.o")
set(SYCL_JIT_RESOURCE_SHARD_DIR "${CMAKE_CURRENT_BINARY_DIR}/resource-shards")
set(SYCL_JIT_RESOURCE_NUM_SHARDS 16)
# `generate.py` packs #embed'd files into fixed resource-shard-N.cpp units for
# parallel compilation. This count allows path declaration at configure time.
set(SYCL_JIT_RESOURCE_SHARD_CPPS)
math(EXPR SYCL_JIT_RESOURCE_LAST_SHARD "${SYCL_JIT_RESOURCE_NUM_SHARDS} - 1")
foreach(shard_index RANGE 0 ${SYCL_JIT_RESOURCE_LAST_SHARD})
  list(APPEND SYCL_JIT_RESOURCE_SHARD_CPPS "${SYCL_JIT_RESOURCE_SHARD_DIR}/resource-shard-${shard_index}.cpp")
endforeach()

if (WIN32)
set(SYCL_JIT_VIRTUAL_TOOLCHAIN_ROOT "c:/sycl-jit-toolchain/")
else()
set(SYCL_JIT_VIRTUAL_TOOLCHAIN_ROOT "/sycl-jit-toolchain/")
endif()


if (NOT "libdevice" IN_LIST LLVM_ENABLE_PROJECTS)
  message(FATAL_ERROR "libdevice is required for jit-compiler but not present in LLVM_ENABLE_PROJECTS")
endif()

set(SYCL_JIT_RESOURCE_INSTALL_COMPONENTS
  sycl-headers
  OpenCL-Headers
  clang-resource-headers
  libsycldevice)

include(GetTargetsBuildingLLVMRuntime)
get_targets_building_llvm_runtime(libclc libclc_targets)
get_targets_building_llvm_runtime(compiler-rt compiler-rt_targets)
get_targets_building_llvm_runtime(libc libc_targets)

foreach(tgt IN LISTS libclc_targets)
  # If some targets required `libclc` then we should embed it for the
  # `sycl-jit`.
  # We need a special component name to refer to libspirv, see the comment in sycl/CMakeLists.txt
  # for an explanation on the format and the reason behind it.
  list(APPEND SYCL_JIT_RESOURCE_INSTALL_COMPONENTS "runtimes-${tgt}::libspirv-builtins")
endforeach()

# We only enable compiler-rt builtin library and libc for spirv64 target.
foreach(tgt IN LISTS libc_targets)
  list(APPEND SYCL_JIT_RESOURCE_INSTALL_COMPONENTS "runtimes-${tgt}::libc")
endforeach()

foreach(tgt IN LISTS compiler-rt_targets)
  list(APPEND SYCL_JIT_RESOURCE_INSTALL_COMPONENTS builtins-${tgt})
endforeach()

set(SYCL_JIT_RESOURCE_INSTALL_DIR ${CMAKE_CURRENT_BINARY_DIR}/rtc-resources-install)

set(SYCL_JIT_PREPARE_RESOURCE_COMMANDS)

function(sycl_jit_add_install_command component binary_dir)
  set(stamp_dir "${ARGV2}")
  if(stamp_dir AND CMAKE_GENERATOR MATCHES "Make")
    # file name must match with the name used in llvm_ExternalProject_BuildCmd.
    set(install_cmd ${CMAKE_COMMAND} "-DLOCK_FILE_PATH=${stamp_dir}/cmake.lock"
                    "-DCOMMAND=${CMAKE_COMMAND}@--install@${binary_dir}@--prefix@${SYCL_JIT_RESOURCE_INSTALL_DIR}@--component@${component}"
                    "-P" "${LLVM_CMAKE_DIR}/FileLock.cmake")
  else()
    set(install_cmd ${CMAKE_COMMAND} --install ${binary_dir} --prefix ${SYCL_JIT_RESOURCE_INSTALL_DIR} --component "${component}")
  endif()
  list(APPEND SYCL_JIT_PREPARE_RESOURCE_COMMANDS COMMAND ${install_cmd})
  set(SYCL_JIT_PREPARE_RESOURCE_COMMANDS "${SYCL_JIT_PREPARE_RESOURCE_COMMANDS}" PARENT_SCOPE)
endfunction()

foreach(component IN LISTS SYCL_JIT_RESOURCE_INSTALL_COMPONENTS)
  if("${component}" MATCHES "^runtimes-(.*)::(.*)")
    set(tgt "${CMAKE_MATCH_1}")
    set(component "${CMAKE_MATCH_2}")
    list(APPEND SYCL_JIT_RESOURCE_DEPS runtimes-${tgt})
    if("${component}" STREQUAL "libc")
      sycl_jit_add_install_command("libc" "${CMAKE_BINARY_DIR}/runtimes/runtimes-${tgt}-bins/"
                                   "${CMAKE_BINARY_DIR}/runtimes/runtimes-${tgt}-stamps")
    else()
      sycl_jit_add_install_command("${component}" "${CMAKE_BINARY_DIR}/runtimes/runtimes-${tgt}-bins/libclc"
                                   "${CMAKE_BINARY_DIR}/runtimes/runtimes-${tgt}-stamps")
    endif()
  elseif("${component}" STREQUAL "builtins-spirv64-unknown-unknown")
    list(APPEND SYCL_JIT_RESOURCE_DEPS builtins-spirv64-unknown-unknown)
    sycl_jit_add_install_command("clang_rt.builtins-spirv64" "${CMAKE_BINARY_DIR}/runtimes/builtins-spirv64-unknown-unknown-bins/")
  else()
    list(APPEND SYCL_JIT_RESOURCE_DEPS ${component})
    sycl_jit_add_install_command("${component}" "${CMAKE_BINARY_DIR}")
  endif()
endforeach()

  # OpenCL-Headers doesn't have a corresponding build target:
list(FILTER SYCL_JIT_RESOURCE_DEPS EXCLUDE REGEX "^OpenCL-Headers$")

# This is very hacky and I don't quite know what I'm doing, but it's necessary
# to have `resource.cpp` re-generated/re-built when some SYCL header changes.
#
# The manifest holds the installed files' hashes, rewritten only on change.
set(SYCL_JIT_RESOURCE_FILES "${CMAKE_CURRENT_BINARY_DIR}/rtc-resources-manifest.txt")

add_custom_target(rtc-prepare-resources
  DEPENDS ${SYCL_JIT_RESOURCE_DEPS}
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${SYCL_JIT_RESOURCE_INSTALL_DIR}
  ${SYCL_JIT_PREPARE_RESOURCE_COMMANDS}
  COMMAND ${CMAKE_COMMAND} -DDIR=${SYCL_JIT_RESOURCE_INSTALL_DIR} -DMANIFEST=${SYCL_JIT_RESOURCE_FILES} -P ${CMAKE_CURRENT_SOURCE_DIR}/utils/resource-manifest.cmake
  BYPRODUCTS
  ${SYCL_JIT_RESOURCE_FILES}
)

add_custom_command(
  OUTPUT ${SYCL_JIT_RESOURCE_CPP} ${SYCL_JIT_RESOURCE_SHARD_CPPS}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/utils/generate.py --toolchain-dir ${SYCL_JIT_RESOURCE_INSTALL_DIR} --output ${SYCL_JIT_RESOURCE_CPP} --prefix ${SYCL_JIT_VIRTUAL_TOOLCHAIN_ROOT} --shard-dir ${SYCL_JIT_RESOURCE_SHARD_DIR} --num-shards ${SYCL_JIT_RESOURCE_NUM_SHARDS}
  DEPENDS
  rtc-prepare-resources
  ${SYCL_JIT_RESOURCE_DEPS}
  ${SYCL_JIT_RESOURCE_FILES}
  ${CMAKE_CURRENT_SOURCE_DIR}/utils/generate.py
)

# We use C23/C++26's `#embed` to implement this resource creation, and "current"
# CMAKE_CXX_COMPILER might not have support for it. As such, use freshly built
# `clang++` instead.
if (WIN32)
  set(clang_exe ${CMAKE_BINARY_DIR}/bin/clang-cl.exe)
  set(SYCL_JIT_RESOURCE_CXX_FLAGS /O2 /std:c++17 /W0)

  # Determine if we should use static (/MT) or dynamic (/MD) runtime
  set(USE_STATIC_RUNTIME 0)
  if(CMAKE_MSVC_RUNTIME_LIBRARY AND NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
    set(USE_STATIC_RUNTIME 1)
  endif()

  list(APPEND SYCL_JIT_RESOURCE_CXX_FLAGS /M$<IF:${USE_STATIC_RUNTIME},T,D>$<$<CONFIG:Debug>:d>)
else()
  get_host_tool_path( clang CLANG clang_exe clang_target )
  set(SYCL_JIT_RESOURCE_CXX_FLAGS -O2 -Wno-c23-extensions -std=c++17 -fPIC -fvisibility=hidden)

  if (CMAKE_CXX_FLAGS MATCHES "-fcf-protection=full")
    list(APPEND SYCL_JIT_RESOURCE_CXX_FLAGS -fcf-protection=full)
  endif()

  if (CMAKE_SYSTEM_NAME MATCHES "Darwin")
    # Hack based on the information at
    # https://cmake.org/cmake/help/latest/variable/CMAKE_OSX_SYSROOT.html
    execute_process(COMMAND xcrun --sdk macosx --show-sdk-path OUTPUT_VARIABLE SYCL_JIT_OSX_SYSROOT)
    list(APPEND SYCL_JIT_RESOURCE_CXX_FLAGS -isysroot ${SYCL_JIT_OSX_SYSROOT})
  endif()
endif()

# Compile each of the fixed set of resource-shard-N.cpp files (declared above).
set(SYCL_JIT_RESOURCE_SHARD_OBJS)
foreach(shard_cpp IN LISTS SYCL_JIT_RESOURCE_SHARD_CPPS)
  set(shard_obj "${shard_cpp}.o")
  add_custom_command(
    OUTPUT ${shard_obj}
    COMMAND
    ${clang_exe} --target=${LLVM_HOST_TRIPLE} ${shard_cpp} -I ${CMAKE_CURRENT_SOURCE_DIR}/include -c -o ${shard_obj} ${SYCL_JIT_RESOURCE_CXX_FLAGS}
    DEPENDS
    ${shard_cpp}
    ${SYCL_JIT_RESOURCE_CPP}
  )
  list(APPEND SYCL_JIT_RESOURCE_SHARD_OBJS ${shard_obj})
endforeach()

add_custom_command(
  OUTPUT ${SYCL_JIT_RESOURCE_OBJ}
  COMMAND
  # ${clang_exe}'s default target is not necessarily ${LLVM_HOST_TRIPLE}: when
  # cross compiling, it will be whatever the host tools were configured with,
  # and when building a cross compiler, it will be
  # ${LLVM_DEFAULT_TARGET_TRIPLE}. Rather than special casing these, just always
  # specify --target=${LLVM_HOST_TRIPLE}.
  ${clang_exe} --target=${LLVM_HOST_TRIPLE} ${SYCL_JIT_RESOURCE_CPP} -I ${CMAKE_CURRENT_SOURCE_DIR}/include -c -o ${SYCL_JIT_RESOURCE_OBJ} ${SYCL_JIT_RESOURCE_CXX_FLAGS}
  DEPENDS
  ${SYCL_JIT_RESOURCE_CPP}
  ${SYCL_JIT_RESOURCE_DEPS}
  ${SYCL_JIT_RESOURCE_FILES}
  ${CMAKE_CURRENT_SOURCE_DIR}/include/Resource.h
)

add_llvm_library(sycl-jit
   lib/translation/JITContext.cpp
   lib/translation/SPIRVLLVMTranslation.cpp
   lib/translation/Translation.cpp
   lib/materializer/MaterializerPipeline.cpp
   lib/materializer/Materializer.cpp
   lib/rtc/DeviceCompilation.cpp
   lib/rtc/ESIMD.cpp
   lib/rtc/RTC.cpp
   lib/helper/ConfigHelper.cpp
   lib/helper/ErrorHelper.cpp

   ${SYCL_JIT_RESOURCE_OBJ}
   ${SYCL_JIT_RESOURCE_SHARD_OBJS}

   SHARED

   DEPENDS
   intrinsics_gen

   LINK_COMPONENTS
   BitReader
   BitWriter
   Core
   Support
   Option
   Analysis
   IPO
   TransformUtils
   Passes
   IRReader
   Linker
   ScalarOpts
   InstCombine
   Target
   TargetParser
   MC
   SYCLLowerIR
   SYCLPostLink
   SPIRVLib
   ${LLVM_TARGETS_TO_BUILD}

# INTEL_CUSTOMIZATION
# Reusing PCH for Core would cause extra warnings in ADT
  DISABLE_PCH_REUSE
#end INTEL_CUSTOMIZATION

   LINK_LIBS
   clangBasic
   clangDriver
   clangOptions
   clangFrontend
   clangCodeGen
   clangTooling
   clangSerialization
)

if(WIN32)
  target_link_libraries(sycl-jit PRIVATE Shlwapi)
endif()

sycl_jit_apply_target_warning_flags(sycl-jit)

# Mark LLVM and SPIR-V headers as system headers to ignore warnigns in them.
# This classification remains intact even if the same paths are added as normal
# include paths in GCC and Clang.
target_include_directories(sycl-jit
  SYSTEM PRIVATE
  ${LLVM_MAIN_INCLUDE_DIR}
  ${LLVM_SPIRV_INCLUDE_DIRS}
  ${LLVM_EXTERNAL_CLANG_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/tools/clang/include
)
target_include_directories(sycl-jit
  PUBLIC
  $<INSTALL_INTERFACE:include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

# getSPIRVKernelInfo uses the SPIRV-Tools binary parser. Without it, the SYCL
# runtime does not validate set_arg sizes of runtime-compiled SPIR-V kernels.
option(SYCL_JIT_ENABLE_SPIRV_TOOLS
  "Use SPIRV-Tools to validate argument sizes of runtime-compiled SPIR-V" ON)
if(SYCL_JIT_ENABLE_SPIRV_TOOLS AND CMAKE_VERSION VERSION_LESS 3.22.1)
  message(STATUS "sycl-jit: SPIRV-Tools requires CMake 3.22.1 or newer; "
                 "SPIR-V kernel argument size validation is disabled")
elseif(SYCL_JIT_ENABLE_SPIRV_TOOLS)
  include(FetchContent)
  # The SPIRV-Headers revision is the one this SPIRV-Tools release expects.
  set(SYCL_JIT_SPIRV_TOOLS_TAG "vulkan-sdk-1.4.363.0")
  set(SYCL_JIT_SPIRV_HEADERS_REV "496543121ce6419f23d6fa5d7194ba66c36212d2")

  # A non-existent SOURCE_SUBDIR keeps the headers from being added as a project,
  # whose SPIRV-Headers target would clash with the one from llvm-spirv.
  FetchContent_Declare(sycl_jit_spirv_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
    GIT_TAG ${SYCL_JIT_SPIRV_HEADERS_REV}
    SOURCE_SUBDIR no-cmake-project
  )
  FetchContent_MakeAvailable(sycl_jit_spirv_headers)

  set(SPIRV-Headers_SOURCE_DIR ${sycl_jit_spirv_headers_SOURCE_DIR})
  set(SPIRV_SKIP_EXECUTABLES ON)
  set(SPIRV_SKIP_TESTS ON)
  set(SPIRV_WERROR OFF)
  set(SPIRV_TOOLS_BUILD_STATIC ON)
  set(SKIP_SPIRV_TOOLS_INSTALL ON)
  FetchContent_Declare(sycl_jit_spirv_tools
    GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Tools.git
    GIT_TAG ${SYCL_JIT_SPIRV_TOOLS_TAG}
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(sycl_jit_spirv_tools)
  set_property(DIRECTORY ${sycl_jit_spirv_tools_SOURCE_DIR}
    PROPERTY EXCLUDE_FROM_ALL TRUE)

  target_link_libraries(sycl-jit PRIVATE SPIRV-Tools-static)
  target_include_directories(sycl-jit SYSTEM PRIVATE
    ${sycl_jit_spirv_tools_SOURCE_DIR}/include
    ${sycl_jit_spirv_headers_SOURCE_DIR}/include)
  target_compile_definitions(sycl-jit PRIVATE SYCL_JIT_HAVE_SPIRV_TOOLS)
endif()

find_package(Threads REQUIRED)

target_link_libraries(sycl-jit
  PRIVATE
  SYCLJITPasses
  ${CMAKE_THREAD_LIBS_INIT}
)

# In LLVM_LINK_LLVM_DYLIB builds sycl-jit links libLLVM.so rather than the LLVM
# component libraries, so it does not inherit their INTERFACE properties:
#  - LLVMSPIRVLib is not part of libLLVM.so, so the SPIRVLib component listed
#    above resolves to the dylib (which lacks its symbols); link it explicitly.
#  - rtc/ESIMD.cpp includes a vc-intrinsics header (GenXSPIRVWriterAdaptor.h),
#    so add the LLVMGenXIntrinsics INTERFACE include directories explicitly,
#    together with VC_INTR_LLVM_VERSION_MAJOR.
# The first mirrors llvm-spirv; the second mirrors sycl-post-link.
if (LLVM_LINK_LLVM_DYLIB)
  target_link_libraries(sycl-jit PRIVATE LLVMSPIRVLib)
  target_include_directories(sycl-jit PRIVATE
    $<TARGET_PROPERTY:LLVMGenXIntrinsics,INTERFACE_INCLUDE_DIRECTORIES>)
# vc-intrinsics' add_compile_definitions(VC_INTR_LLVM_VERSION_MAJOR=...) in
# its top-level CMakeLists.txt is directory-scoped and does not propagate to
# sycl-jit.
# FIXME: Remove this once https://github.com/intel/vc-intrinsics is fixed.  
  target_compile_definitions(sycl-jit PRIVATE
    VC_INTR_LLVM_VERSION_MAJOR=${LLVM_VERSION_MAJOR})
endif()

add_dependencies(sycl-jit sycl-headers)

if("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)
  target_compile_definitions(sycl-jit PRIVATE JIT_SUPPORT_PTX)
endif()

if("AMDGPU" IN_LIST LLVM_TARGETS_TO_BUILD)
  target_compile_definitions(sycl-jit PRIVATE JIT_SUPPORT_AMDGCN)
endif()

if(NOT MSVC AND NOT APPLE)
  # Manage symbol visibility through the linker to make sure no LLVM symbols
  # are exported and confuse the drivers.
  set(linker_script "${CMAKE_CURRENT_SOURCE_DIR}/ld-version-script.txt")
  target_link_libraries(
    sycl-jit PRIVATE "-Wl,--version-script=${linker_script}")
  set_target_properties(sycl-jit PROPERTIES LINK_DEPENDS ${linker_script})
endif()
