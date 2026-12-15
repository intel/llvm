//==----- device_binary_image.hpp --- SYCL device binary image abstraction -==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#pragma once

#include "ur_utils.hpp"
#include <detail/compiler.hpp>
#include <sycl/backend_types.hpp>
#include <sycl/detail/common.hpp>
#include <sycl/detail/os_util.hpp>
#include <sycl/detail/ur.hpp>
#include <unified-runtime/ur_api.h>

#include <iostream>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sycl {
inline namespace _V1 {
namespace detail {

// A wrapper for passing around byte array properties
class ByteArray {
public:
  using ConstIterator = const std::uint8_t *;

  ByteArray(const std::uint8_t *Ptr, std::size_t Size) : Ptr{Ptr}, Size{Size} {}
  const std::uint8_t &operator[](std::size_t Idx) const { return Ptr[Idx]; }
  std::size_t size() const { return Size; }
  ConstIterator begin() const { return Ptr; }
  ConstIterator end() const { return Ptr + Size; }

  template <typename... Ts> auto consume() {
    if constexpr (sizeof...(Ts) == 1)
      return consumeOneElem<Ts...>();
    else
      return std::tuple{consumeOneElem<Ts>()...};
  }

  void dropBytes(std::size_t Bytes) {
    assert(Bytes <= Size && "Not enough bytes left!");
    Ptr += Bytes;
    Size -= Bytes;
  }

  template <typename T> void drop() { return dropBytes(sizeof(T)); }

  bool empty() const { return Size == 0; }

private:
  template <typename T> T consumeOneElem() {
    assert(sizeof(T) <= Size && "Out of bounds!");
    T Val;
    std::memcpy(&Val, Ptr, sizeof(T));
    drop<T>();
    return Val;
  }

  const std::uint8_t *Ptr;
  std::size_t Size;
};

// C++ wrapper over the _sycl_device_binary_property_struct structure.
class DeviceBinaryProperty {
public:
  DeviceBinaryProperty(const _sycl_device_binary_property_struct *Prop)
      : Prop(Prop) {}

  uint32_t asUint32() const;
  ByteArray asByteArray() const;
  const char *asCString() const;
  std::string_view asStringView() const;

protected:
  friend std::ostream &operator<<(std::ostream &Out,
                                  const DeviceBinaryProperty &P);
  const _sycl_device_binary_property_struct *Prop;
};

std::ostream &operator<<(std::ostream &Out, const DeviceBinaryProperty &P);

/// The two parts of the name of a property set that holds values for a single
/// IGCA target, see "Per-IGCA-target property sets" in PropertySets.md.
struct PerTargetSetName {
  /// IGCA target, for example "igca_10".
  std::string_view Target;
  /// Name of the corresponding flat set, for example
  /// "SYCL/device requirements".
  std::string BaseName;
};

/// Splits a per-target set name of the form "<namespace>/<target>/<rest>",
/// such as "SYCL/igca_10/device requirements". Returns std::nullopt for any
/// other set name. The returned Target points into \p SetName.
std::optional<PerTargetSetName> splitPerTargetSetName(std::string_view SetName);

// SYCL RT wrapper over UR binary image.
class RTDeviceBinaryImage {
public:
  // Represents a range of properties to enable iteration over them.
  // Implements the standard C++ STL input iterator interface.
  class PropertyRange {
  public:
    using ValTy = std::remove_pointer<sycl_device_binary_property>::type;

    class ConstIterator {
      sycl_device_binary_property Cur;

    public:
      using iterator_category = std::input_iterator_tag;
      using value_type = ValTy;
      using difference_type = ptrdiff_t;
      using pointer = const sycl_device_binary_property;
      using reference = sycl_device_binary_property;

      ConstIterator(sycl_device_binary_property Cur = nullptr) : Cur(Cur) {}
      ConstIterator &operator++() {
        Cur++;
        return *this;
      }
      ConstIterator operator++(int) {
        ConstIterator Ret = *this;
        ++(*this);
        return Ret;
      }
      bool operator==(ConstIterator Other) const { return Cur == Other.Cur; }
      bool operator!=(ConstIterator Other) const { return !(*this == Other); }
      reference operator*() const { return Cur; }
    };
    ConstIterator begin() const { return ConstIterator(Begin); }
    ConstIterator end() const { return ConstIterator(End); }
    size_t size() const { return std::distance(begin(), end()); }
    bool empty() const { return begin() == end(); }
    friend class RTDeviceBinaryImage;
    friend class DynRTDeviceBinaryImage;
    bool isAvailable() const { return !(Begin == nullptr); }

  private:
    PropertyRange() : Begin(nullptr), End(nullptr) {}
    // Searches for a property set with given name and constructs a
    // PropertyRange spanning all its elements. If property set is not found,
    // the range will span zero elements.
    PropertyRange(sycl_device_binary Bin, const char *PropSetName)
        : PropertyRange() {
      init(Bin, PropSetName);
    };
    void init(sycl_device_binary Bin, const char *PropSetName);
    void init(sycl_device_binary_property_set PS);
    sycl_device_binary_property Begin;
    sycl_device_binary_property End;
  };

public:
  RTDeviceBinaryImage() : Bin(nullptr) {}
  RTDeviceBinaryImage(sycl_device_binary Bin);
  // Explicitly delete copy constructor/operator= to avoid unintentional copies
  RTDeviceBinaryImage(const RTDeviceBinaryImage &) = delete;
  RTDeviceBinaryImage &operator=(const RTDeviceBinaryImage &) = delete;
  // Explicitly retain move constructors to facilitate potential moves across
  // collections
  RTDeviceBinaryImage(RTDeviceBinaryImage &&) = default;
  RTDeviceBinaryImage &operator=(RTDeviceBinaryImage &&) = default;

  virtual ~RTDeviceBinaryImage() {}

  /// Returns true if specialization constant values can be passed to the
  /// backend when a program is created from this image on \p Backend.
  ///
  /// That is the case for SPIR-V images. It is also the case for modules built
  /// in `--offload-arch` mode on Level Zero: their specialization constants
  /// are always native, even when the module holds AOT-compiled native code,
  /// because `zeModuleCreate` recompiles from the SPIR-V sub-module embedded
  /// next to it when non-default values are passed.
  bool supportsSpecConstants(backend Backend) const {
    return getFormat() == SYCL_DEVICE_BINARY_TYPE_SPIRV ||
           (!IgcaMetadata.empty() && Backend == backend::ext_oneapi_level_zero);
  }

  const sycl_device_binary_struct &getRawData() const { return *get(); }

  virtual void print() const;
  virtual void dump(std::ostream &Out) const;

  // getSize will be overridden in the case of compressed binary images.
  // In that case, we return the size of uncompressed data, instead of
  // BinaryEnd - BinaryStart.
  virtual size_t getSize() const {
    assert(Bin && "binary image data not set");
    return static_cast<size_t>(Bin->BinaryEnd - Bin->BinaryStart);
  }

  const char *getCompileOptions() const {
    assert(Bin && "binary image data not set");
    return Bin->CompileOptions;
  }

  const char *getLinkOptions() const {
    assert(Bin && "binary image data not set");
    return Bin->LinkOptions;
  }

  /// Returns the format of the binary image
  ur::DeviceBinaryType getFormat() const {
    assert(Bin && "binary image data not set");
    return Format;
  }

  /// Returns a single property from SYCL_MISC_PROP category.
  sycl_device_binary_property getProperty(const char *PropName) const;

  /// Gets the iterator range over specialization constants in this binary
  /// image. For each property pointed to by an iterator within the
  /// range, the name of the property is the specialization constant symbolic ID
  /// and the value is a list of 3-element tuples of 32-bit unsigned integers,
  /// describing the specialization constant.
  /// This is done in order to unify representation of both scalar and composite
  /// specialization constants: composite specialization constant is represented
  /// by its leaf elements, so for scalars the list contains only a single
  /// tuple, while for composite there might be more of them.
  /// Each tuple consists of ID of scalar specialization constant, its location
  /// within a composite (offset in bytes from the beginning or 0 if it is not
  /// an element of a composite specialization constant) and its size.
  /// For example, for the following structure:
  /// struct A { int a; float b; };
  /// struct POD { A a[2]; int b; };
  /// List of tuples will look like:
  /// { ID0, 0, 4 },  // .a[0].a
  /// { ID1, 4, 4 },  // .a[0].b
  /// { ID2, 8, 4 },  // .a[1].a
  /// { ID3, 12, 4 }, // .a[1].b
  /// { ID4, 16, 4 }, // .b
  /// And for an interger specialization constant, the list of tuples will look
  /// like:
  /// { ID5, 0, 4 }
  const PropertyRange &getSpecConstants() const { return SpecConstIDMap; }
  const PropertyRange &getSpecConstantsDefaultValues() const {
    return SpecConstDefaultValuesMap;
  }
  // Optional property set, only present in SYCLBIN produced by
  // ext_oneapi_get_content when a spec constant was user-set. Records the
  // runtime-effective blob of user-set spec constant values so the reader can
  // restore the per-descriptor IsSet state on reload. Absent for ordinary
  // (compiler-produced) images.
  const PropertyRange &getSpecConstantsSetValues() const {
    return SpecConstSetValuesMap;
  }
  const PropertyRange &getDeviceLibMetadata() const {
    return DeviceLibMetadata;
  }
  const PropertyRange &getKernelParamOptInfo() const {
    return KernelParamOptInfo;
  }
  const PropertyRange &getProgramMetadata() const { return ProgramMetadata; }
  const std::vector<ur_program_metadata_t> &getProgramMetadataUR() const {
    return ProgramMetadataUR;
  }
  const PropertyRange &getKernelNames() const { return KernelNames; }
  const PropertyRange &getExportedSymbols() const { return ExportedSymbols; }
  const PropertyRange &getImportedSymbols() const { return ImportedSymbols; }
  const PropertyRange &getDeviceGlobals() const { return DeviceGlobals; }
  const PropertyRange &getDeviceRequirements() const {
    return DeviceRequirements;
  }
  const PropertyRange &getVirtualFunctions() const { return VirtualFunctions; }
  const PropertyRange &getImplicitLocalArg() const { return ImplicitLocalArg; }
  const PropertyRange &getWorkGroupDynamicLocalMem() const {
    return WorkGroupDynamicLocalMem;
  }
  const PropertyRange &getRegisteredKernels() const {
    return RegisteredKernels;
  }
  const PropertyRange &getMiscProperties() const { return Misc; }
  const PropertyRange &getIgcaMetadata() const { return IgcaMetadata; }

  /// Returns true if the image was built in --offload-arch mode and contains
  /// one or more IGCA target sub-modules.
  bool isIgcaModule() const { return IgcaMetadata.isAvailable(); }

  /// Returns true for an image built with --offload-arch for an IGCA target.
  bool isIgcaImage() const { return !IgcaMetadata.empty(); }

  /// A property set that holds values for a single IGCA target.
  struct PerTargetPropertySet {
    PerTargetSetName Name;
    PropertyRange Props;
  };

  /// Returns all per-target property sets of the image, in image order. Empty
  /// unless isIgcaModule() is true.
  const std::vector<PerTargetPropertySet> &getPerTargetPropertySets() const {
    return PerTargetPropertySets;
  }

  /// Returns the variant of the flat set \p SetName for IGCA target \p Target,
  /// or an empty range if the image has none.
  PropertyRange getPerTargetPropertySet(std::string_view SetName,
                                        std::string_view Target) const;

  /// Looks up \p PropName in the content of set \p SetName that is effective
  /// for IGCA target \p Target: the per-target set if it has the property,
  /// otherwise the flat set. Returns nullptr if neither has it.
  sycl_device_binary_property getProperty(std::string_view SetName,
                                          std::string_view PropName,
                                          std::string_view Target) const;

  std::uintptr_t getImageID() const {
    assert(Bin && "Image ID is not available without a binary image.");
    return ImageId;
  }

  uint32_t getIdQueriesRangeProperties() const {
    std::call_once(*MIdQueriesRangeFlag, [this]() {
      if (auto Prop = this->getProperty("idQueriesRange")) {
        MIdQueriesRange = DeviceBinaryProperty(Prop).asUint32();
      } else {
        MIdQueriesRange = 0; // Default value is "int" range.
      }
    });
    return MIdQueriesRange;
  }

protected:
  sycl_device_binary get() const { return Bin; }

  sycl_device_binary Bin = nullptr;

  ur::DeviceBinaryType Format = SYCL_DEVICE_BINARY_TYPE_NONE;
  RTDeviceBinaryImage::PropertyRange SpecConstIDMap;
  RTDeviceBinaryImage::PropertyRange SpecConstDefaultValuesMap;
  RTDeviceBinaryImage::PropertyRange SpecConstSetValuesMap;
  RTDeviceBinaryImage::PropertyRange DeviceLibMetadata;
  RTDeviceBinaryImage::PropertyRange KernelParamOptInfo;
  RTDeviceBinaryImage::PropertyRange ProgramMetadata;
  RTDeviceBinaryImage::PropertyRange KernelNames;
  RTDeviceBinaryImage::PropertyRange ExportedSymbols;
  RTDeviceBinaryImage::PropertyRange ImportedSymbols;
  RTDeviceBinaryImage::PropertyRange DeviceGlobals;
  RTDeviceBinaryImage::PropertyRange DeviceRequirements;
  RTDeviceBinaryImage::PropertyRange VirtualFunctions;
  RTDeviceBinaryImage::PropertyRange ImplicitLocalArg;
  RTDeviceBinaryImage::PropertyRange WorkGroupDynamicLocalMem;
  RTDeviceBinaryImage::PropertyRange RegisteredKernels;
  RTDeviceBinaryImage::PropertyRange Misc;
  RTDeviceBinaryImage::PropertyRange IgcaMetadata;
  std::vector<PerTargetPropertySet> PerTargetPropertySets;

  std::vector<ur_program_metadata_t> ProgramMetadataUR;

private:
  static std::atomic<uintptr_t> ImageCounter;
  uintptr_t ImageId = 0;
  // Wrap MIdQueriesRangeFlag in a std::unique_ptr<std::once_flag>,
  // which is movable (unlike std::once_flag itself).
  // This allows the defaulted = operator to compile.
  mutable std::unique_ptr<std::once_flag> MIdQueriesRangeFlag =
      std::make_unique<std::once_flag>();
  mutable uint32_t MIdQueriesRange = 0;
};

// Dynamically allocated device binary image, which de-allocates its binary
// data and associated metadata in destructor.
class DynRTDeviceBinaryImage : public RTDeviceBinaryImage {
public:
  DynRTDeviceBinaryImage(
      std::unique_ptr<char[], std::function<void(void *)>> &&DataPtr,
      size_t DataSize);
  ~DynRTDeviceBinaryImage() override;

  // Merge ctor
  DynRTDeviceBinaryImage(const std::vector<const RTDeviceBinaryImage *> &Imgs);

  void print() const override {
    RTDeviceBinaryImage::print();
    std::cerr << "    DYNAMICALLY CREATED\n";
  }

  static DynRTDeviceBinaryImage
  merge(const std::vector<const RTDeviceBinaryImage *> &Imgs);

protected:
  DynRTDeviceBinaryImage();

  std::unique_ptr<char[], std::function<void(void *)>> Data;
};

#ifdef SYCL_RT_ZSTD_AVAILABLE
// Compressed device binary image. Decompression happens when the image is
// actually used to build a program.
// Also, frees the decompressed data in destructor.
class CompressedRTDeviceBinaryImage : public RTDeviceBinaryImage {
public:
  CompressedRTDeviceBinaryImage(sycl_device_binary Bin);
  ~CompressedRTDeviceBinaryImage() override;

  void Decompress();

  // We return the size of decompressed data, not the size of compressed data.
  size_t getSize() const override {
    assert(Bin && "binary image data not set");
    return m_ImageSize;
  }

  bool IsCompressed() const { return m_IsCompressed.load(); }

  void print() const override {
    RTDeviceBinaryImage::print();
    std::cerr << "    COMPRESSED\n";
  }

private:
  std::unique_ptr<char[]> m_DecompressedData;
  size_t m_ImageSize = 0;

  // Flag to ensure decompression happens only once.
  std::once_flag m_InitFlag;
  std::atomic<bool> m_IsCompressed{true};
};
#endif // SYCL_RT_ZSTD_AVAILABLE

} // namespace detail
} // namespace _V1
} // namespace sycl
