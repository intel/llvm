//==-------- compiler.hpp - Interface between compiler and runtime ---------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cstddef>
#include <cstdint>

/// Target identification strings
///
/// A device type represented by a particular target
/// triple requires specific binary images. We need
/// to map the image type onto the device target triple
///
#define __SYCL_DEVICE_BINARY_TARGET_UNKNOWN "<unknown>"
/// SPIR-V 32-bit image <-> "spir", 32-bit OpenCL device
#define __SYCL_DEVICE_BINARY_TARGET_SPIRV32 "spir"
/// SPIR-V 64-bit image <-> "spir64", 64-bit OpenCL device
#define __SYCL_DEVICE_BINARY_TARGET_SPIRV64 "spir64"
/// When compiling with --offload-arch for IGCA targets, all images get the
/// "spirv64" target regardless of their format (SPIR-V, native, archive,
/// etc.). The runtime finds these images by their [SYCL/igca metadata]
/// property set, not by the target, and handles them differently from
/// "spir64" and "spir64_gen" images: they only match Level Zero GPUs that
/// support their IGCA target or native code, and they are passed to Level Zero
/// as is, which picks the sub-module that fits the device.
#define __SYCL_DEVICE_BINARY_TARGET_IGCA_SPIRV64 "spirv64"
/// Device-specific binary images produced from SPIR-V 64-bit <->
/// various "spir64_*" triples for specific 64-bit OpenCL devices
#define __SYCL_DEVICE_BINARY_TARGET_SPIRV64_X86_64 "spir64_x86_64"
#define __SYCL_DEVICE_BINARY_TARGET_SPIRV64_GEN "spir64_gen"
/// PTX 64-bit image <-> "nvptx64", 64-bit NVIDIA PTX device
#define __SYCL_DEVICE_BINARY_TARGET_NVPTX64 "nvptx64"
#define __SYCL_DEVICE_BINARY_TARGET_AMDGCN "amdgcn"
#define __SYCL_DEVICE_BINARY_TARGET_NATIVE_CPU "native_cpu"
// JIT compilation targets for CUDA & HIP devices.
#define __SYCL_DEVICE_BINARY_TARGET_LLVM_NVPTX64 "llvm_nvptx64"
#define __SYCL_DEVICE_BINARY_TARGET_LLVM_AMDGCN "llvm_amdgcn"

/// Device binary image property set names recognized by the SYCL runtime.
/// Name must be consistent with
/// PropertySetRegistry::SYCL_SPECIALIZATION_CONSTANTS defined in
/// PropertySetIO.h
#define __SYCL_PROPERTY_SET_SPEC_CONST_MAP "SYCL/specialization constants"
/// PropertySetRegistry::SYCL_SPEC_CONSTANTS_DEFAULT_VALUES defined in
/// PropertySetIO.h
#define __SYCL_PROPERTY_SET_SPEC_CONST_DEFAULT_VALUES_MAP                      \
  "SYCL/specialization constants default values"
/// PropertySetRegistry::SYCL_SPEC_CONSTANTS_SET_VALUES defined in
/// PropertySetIO.h
#define __SYCL_PROPERTY_SET_SPEC_CONST_SET_VALUES_MAP                          \
  "SYCL/specialization constants set values"
/// PropertySetRegistry::SYCL_DEVICELIB_METADATA defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_DEVICELIB_METADATA "SYCL/devicelib metadata"
/// PropertySetRegistry::SYCL_KERNEL_PARAM_OPT_INFO defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_KERNEL_PARAM_OPT_INFO "SYCL/kernel param opt"
/// PropertySetRegistry::SYCL_KERNEL_PROGRAM_METADATA defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_PROGRAM_METADATA "SYCL/program metadata"
/// PropertySetRegistry::SYCL_MISC_PROP defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_MISC_PROP "SYCL/misc properties"
/// Mirrors llvm::offloading::OriginalFormatPropName in SYCLOffloadWrapper.h
#define __SYCL_PROPERTY_ORIGINAL_FORMAT "originalFormat"
/// PropertySetRegistry::SYCL_KERNEL_NAMES defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_KERNEL_NAMES "SYCL/kernel names"
/// PropertySetRegistry::SYCL_EXPORTED_SYMBOLS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_EXPORTED_SYMBOLS "SYCL/exported symbols"
/// PropertySetRegistry::SYCL_IMPORTED_SYMBOLS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_IMPORTED_SYMBOLS "SYCL/imported symbols"
/// PropertySetRegistry::SYCL_DEVICE_GLOBALS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_DEVICE_GLOBALS "SYCL/device globals"
/// PropertySetRegistry::SYCL_DEVICE_REQUIREMENTS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_DEVICE_REQUIREMENTS "SYCL/device requirements"
/// PropertySetRegistry::SYCL_VIRTUAL_FUNCTIONS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_VIRTUAL_FUNCTIONS "SYCL/virtual functions"
/// PropertySetRegistry::SYCL_IMPLICIT_LOCAL_ARG defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_IMPLICIT_LOCAL_ARG "SYCL/implicit local arg"
/// PropertySetRegistry::SYCL_WORK_GROUP_DYNAMIC_LOCAL_MEM defined in
/// PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_WORK_GROUP_DYNAMIC_LOCAL_MEM                  \
  "SYCL/work group dynamic local mem"
/// PropertySetRegistry::SYCL_REGISTERED_KERNELS defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_REGISTERED_KERNELS "SYCL/registered kernels"
/// PropertySetRegistry::SYCL_IGCA_METADATA defined in PropertySetIO.h
#define __SYCL_PROPERTY_SET_SYCL_IGCA_METADATA "SYCL/igca metadata"

/// Program metadata tags recognized by the PI backends. For kernels the tag
/// must appear after the kernel name.
#define __SYCL_PROGRAM_METADATA_TAG_REQD_WORK_GROUP_SIZE "@reqd_work_group_size"
#define __SYCL_PROGRAM_METADATA_GLOBAL_ID_MAPPING "@global_id_mapping"

#define __SYCL_PROGRAM_METADATA_TAG_NEED_FINALIZATION "Requires finalization"

// New entry type after
// https://github.com/llvm/llvm-project/pull/124018
// This is a replica of the EntryTy data structure in
// llvm/include/llvm/Frontend/Offloading/Utility.h.
struct _sycl_offload_entry_struct_new {
  /// Reserved bytes used to detect an older version of the struct, always zero.
  uint64_t Reserved;
  /// The current version of the struct for runtime forward compatibility.
  uint16_t Version;
  /// The expected consumer of this entry, e.g. CUDA or OpenMP.
  uint16_t Kind;
  /// Flags associated with the global.
  uint32_t Flags;
  /// The address of the global to be registered by the runtime.
  void *Address;
  /// The name of the symbol in the device image.
  char *SymbolName;
  /// The number of bytes the symbol takes.
  uint64_t Size;
  /// Extra generic data used to register this entry.
  uint64_t Data;
  /// An extra pointer, usually null.
  void *AuxAddr;
};
using sycl_offload_entry_new = _sycl_offload_entry_struct_new *;

// Entry type, matches OpenMP for compatibility
struct _sycl_offload_entry_struct {
  void *addr;
  char *name;
  size_t size;
  int32_t flags;
  int32_t reserved;

  inline bool IsNewOffloadEntryType() {
    // Assume this is the new version of the struct.
    auto newStruct = reinterpret_cast<sycl_offload_entry_new>(this);
    // See llvm/include/llvm/Object/OffloadBinary.h
    // #define OFK_SYCL  (1 << 3)
    // Check if first 64 bits is equal to 0, next 16 bits is equal to 1, next 16
    // bits is equal to 8 (OFK_SYCL), and check if Flags are zero. If all these
    // conditions are met, then this is a newer version of the struct.
    // We can not just rely on checking the first 64 bits, because even for the
    // older version of the struct, the first 64 bits (void* addr) are zero.
    return newStruct->Reserved == 0 && newStruct->Version == 1 &&
           newStruct->Kind == 8 && newStruct->Flags == 0;
  }

  // Name is the only field that's used in SYCL.
  inline char *GetName() {
    if (IsNewOffloadEntryType())
      return reinterpret_cast<sycl_offload_entry_new>(this)->SymbolName;

    return name;
  }

  // Increment the pointer to the next entry. A mix of old and new offload entry
  // types is not supported.
  inline _sycl_offload_entry_struct *Increment() {
    if (IsNewOffloadEntryType())
      return reinterpret_cast<_sycl_offload_entry_struct *>(
          reinterpret_cast<sycl_offload_entry_new>(this) + 1);

    return this + 1;
  }
};
using sycl_offload_entry = _sycl_offload_entry_struct *;

// A type of a binary image property.
enum sycl_property_type {
  SYCL_PROPERTY_TYPE_UNKNOWN,
  SYCL_PROPERTY_TYPE_UINT32,     // 32-bit integer
  SYCL_PROPERTY_TYPE_BYTE_ARRAY, // byte array
  SYCL_PROPERTY_TYPE_STRING      // null-terminated string
};

// Device binary image property.
// If the type size of the property value is fixed and is no greater than
// 64 bits, then ValAddr is 0 and the value is stored in the ValSize field.
// Example - PI_PROPERTY_TYPE_UINT32, which is 32-bit
struct _sycl_device_binary_property_struct {
  char *Name;       // null-terminated property name
  void *ValAddr;    // address of property value
  uint32_t Type;    // _pi_property_type
  uint64_t ValSize; // size of property value in bytes
};
using sycl_device_binary_property = _sycl_device_binary_property_struct *;

// Named array of properties.
struct _sycl_device_binary_property_set_struct {
  char *Name;                                  // the name
  sycl_device_binary_property PropertiesBegin; // array start
  sycl_device_binary_property PropertiesEnd;   // array end
};
using sycl_device_binary_property_set =
    _sycl_device_binary_property_set_struct *;

/// Types of device binary.
enum sycl_device_binary_type : uint8_t {
  SYCL_DEVICE_BINARY_TYPE_NONE = 0,   // undetermined
  SYCL_DEVICE_BINARY_TYPE_NATIVE = 1, // specific to a device
  SYCL_DEVICE_BINARY_TYPE_SPIRV = 2,
  SYCL_DEVICE_BINARY_TYPE_LLVMIR_BITCODE = 3,
  SYCL_DEVICE_BINARY_TYPE_COMPRESSED_NONE = 4
};

// Device binary descriptor version supported by this library.
static const uint16_t SYCL_DEVICE_BINARY_VERSION = 3;

// The kind of offload model the binary employs; must be 4 for SYCL
static const uint8_t SYCL_DEVICE_BINARY_OFFLOAD_KIND_SYCL = 4;

/// This struct is a record of the device binary information. If the Kind field
/// denotes a portable binary type (SPIR-V or LLVM IR), the DeviceTargetSpec
/// field can still be specific and denote e.g. GEN GPU device target. It must
/// match the
/// __tgt_device_image structure generated by the clang-offload-wrapper tool
/// when their Version field match.
struct sycl_device_binary_struct {
  /// version of this structure - for backward compatibility;
  /// all modifications which change order/type/offsets of existing fields
  /// should increment the version.
  uint16_t Version;
  /// the type of offload model the binary employs; must be 4 for SYCL
  uint8_t Kind;
  /// format of the binary data - SPIR-V, LLVM IR bitcode,...
  uint8_t Format;
  /// null-terminated string representation of the device's target architecture
  /// which holds one of:
  /// __SYCL_DEVICE_BINARY_TARGET_UNKNOWN - unknown
  /// __SYCL_DEVICE_BINARY_TARGET_SPIRV32 - general value for 32-bit OpenCL
  /// devices
  /// __SYCL_DEVICE_BINARY_TARGET_SPIRV64 - general value for 64-bit OpenCL
  /// devices
  /// __SYCL_DEVICE_BINARY_TARGET_SPIRV64_X86_64 - 64-bit OpenCL CPU device
  /// __SYCL_DEVICE_BINARY_TARGET_SPIRV64_GEN - GEN GPU device (64-bit
  /// OpenCL)
  const char *DeviceTargetSpec;
  /// a null-terminated string; target- and compiler-specific options
  /// which are suggested to use to "compile" program at runtime
  const char *CompileOptions;
  /// a null-terminated string; target- and compiler-specific options
  /// which are suggested to use to "link" program at runtime
  const char *LinkOptions;
  /// Pointer to the target code start
  const unsigned char *BinaryStart;
  /// Pointer to the target code end
  const unsigned char *BinaryEnd;
  /// the offload entry table
  sycl_offload_entry EntriesBegin;
  sycl_offload_entry EntriesEnd;
  // Array of preperty sets; e.g. specialization constants symbol-int ID map is
  // propagated to runtime with this mechanism.
  sycl_device_binary_property_set PropertySetsBegin;
  sycl_device_binary_property_set PropertySetsEnd;
  // TODO Other fields like entries, link options can be propagated using
  // the property set infrastructure. This will improve binary compatibility and
  // add flexibility.
};
using sycl_device_binary = sycl_device_binary_struct *;

// Offload binaries descriptor version supported by this library.
static const uint16_t SYCL_DEVICE_BINARIES_VERSION = 1;

/// This struct is a record of all the device code that may be offloaded.
/// It must match the __tgt_bin_desc structure generated by
/// the clang-offload-wrapper tool when their Version field match.
struct sycl_device_binaries_struct {
  /// version of this structure - for backward compatibility;
  /// all modifications which change order/type/offsets of existing fields
  /// should increment the version.
  uint16_t Version;
  /// Number of device binaries in this descriptor
  uint16_t NumDeviceBinaries;
  /// Device binaries data
  sycl_device_binary DeviceBinaries;
  /// the offload entry table (not used, for compatibility with OpenMP)
  sycl_offload_entry *HostEntriesBegin;
  sycl_offload_entry *HostEntriesEnd;
};
using sycl_device_binaries = sycl_device_binaries_struct *;
