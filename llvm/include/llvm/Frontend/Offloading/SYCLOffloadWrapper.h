//===- SYCLOffloadWrapper.h --r----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_TOOLS_CLANG_LINKER_WRAPPER_SYCL_OFFLOAD_WRAPPER_H
#define LLVM_CLANG_TOOLS_CLANG_LINKER_WRAPPER_SYCL_OFFLOAD_WRAPPER_H

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/PropertySetIO.h"
#include "llvm/Support/StringSaver.h"

#include <string>
#include <utility>
#include <vector>

namespace llvm {
namespace object {
class ObjectFile;
class SymbolicFile;
} // namespace object
namespace offloading {

// SYCL binary image formats supported.
//
// BIF_Compressed marks a zstd-compressed payload. The runtime re-derives the
// real format (SPIR-V / LLVM bitcode / native) post-decompression by reading
// the magic-number, unless the pre-compression format is recorded in the
// OriginalFormatPropName property.
enum class SYCLBinaryImageFormat {
  BIF_None,      // Undetermined Image kind
  BIF_Native,    // Native Image kind
  BIF_SPIRV,     // SPIR-V
  BIF_LLVMBC,    // LLVM bitcode
  BIF_Compressed // zstd-compressed image; format-of-original unknown
};

/// Returns the ABI value of \p Format shared with the SYCL runtime.
int8_t binaryImageFormatToInt8(SYCLBinaryImageFormat Format);

/// Returns the SYCL image format for an ABI value, or an error if invalid.
Expected<SYCLBinaryImageFormat> int8ToBinaryImageFormat(int8_t Format);

/// Misc property with the pre-compression format; mirrored in SYCL RT.
constexpr char OriginalFormatPropName[] = "originalFormat";

struct SYCLImage {
  SYCLImage() = default;
  SYCLImage(const SYCLImage &) = delete;
  SYCLImage &operator=(const SYCLImage &) = delete;
  SYCLImage(SYCLImage &&) = default;
  SYCLImage &operator=(SYCLImage &&) = default;

  SYCLImage(std::unique_ptr<llvm::MemoryBuffer> Image,
            const llvm::util::PropertySetRegistry &Registry,
            llvm::StringRef Entries, llvm::StringRef Target = "",
            llvm::StringRef CompileOptions = "",
            llvm::StringRef LinkOptions = "")
      : Image(std::move(Image)), PropertyRegistry(std::move(Registry)),
        Entries(Entries.begin(), Entries.size()),
        Target(Target.begin(), Target.size()), CompileOptions(CompileOptions),
        LinkOptions(LinkOptions) {}

  std::unique_ptr<llvm::MemoryBuffer> Image;
  llvm::util::PropertySetRegistry PropertyRegistry;

  std::string Entries;

  // Offload target triple.
  std::string Target;

  // Format of the image data - SPIRV, LLVMIR bitcode, etc
  SYCLBinaryImageFormat Format = SYCLBinaryImageFormat::BIF_None;

  // Target/Compiler specific options that will be used to compile and
  // link program at runtime in JIT scenario.
  std::string CompileOptions;
  std::string LinkOptions;
};

struct SYCLWrappingOptions {
  bool EmitRegistrationFunctions = true;
};

/// Wraps the input bundled images and accompanied data into the module \p M
/// as global symbols and registers the images with the SYCL Runtime.
/// \param Options Settings that allows to turn on optional data and settings.
/// \returns Error if wrapping fails, success otherwise.
llvm::Error
wrapSYCLBinaries(llvm::Module &M, const llvm::SmallVector<SYCLImage> &Images,
                 SYCLWrappingOptions Options = SYCLWrappingOptions());

/// Records the fields of \p Image other than the image bytes in the string
/// table \p StringData of an offload binary entry, so that a fat binary can be
/// wrapped later by readSYCLImages() and wrapSYCLBinaries(). \p Saver owns the
/// serialized strings, which must outlive the offload binary serialization.
void addSYCLImageStrings(
    const SYCLImage &Image,
    llvm::MapVector<llvm::StringRef, llvm::StringRef> &StringData,
    llvm::StringSaver &Saver);

/// Reads SYCL images from the offload binary container in \p Buffer, whose
/// entries carry the strings recorded by addSYCLImageStrings(). The returned
/// images reference the data of \p Buffer, which must outlive them.
llvm::Expected<llvm::SmallVector<SYCLImage>>
readSYCLImages(llvm::MemoryBufferRef Buffer);

/// Prefix of the __sycl_registerlib_<unique_identifier> functions. SYCL host
/// objects reference them to force their device code to be linked in, and the
/// SYCL device link defines them.
constexpr char SYCLRegisterLibPrefix[] = "__sycl_registerlib_";

/// Defines the __sycl_registerlib_<unique_identifier> function \p Name in \p M,
/// unless it already exists. The definition only needs to exist and does
/// nothing. It is weak (in a COMDAT if supported) as it may be defined by
/// multiple wrapper objects. On COFF it is dllexport, so that a non-SYCL link
/// can resolve the references against a SYCL DLL, as with ELF shared objects.
void defineSYCLRegisterLibFunc(llvm::Module &M, llvm::StringRef Name);

/// Returns the undefined __sycl_registerlib_<unique_identifier> references in
/// \p Obj.
llvm::Expected<llvm::SmallVector<std::string>>
getSYCLRegisterLibRefs(const llvm::object::SymbolicFile &Obj);

/// Returns whether \p Obj has any undefined
/// __sycl_registerlib_<unique_identifier> references.
llvm::Expected<bool>
hasSYCLRegisterLibRefs(const llvm::object::SymbolicFile &Obj);

/// Returns the <triple>[-<arch>] targets of the SYCL device code bundled in
/// \p Obj by the old offloading model, from its __CLANG_OFFLOAD_BUNDLE__sycl-
/// sections.
llvm::Expected<llvm::SmallVector<std::string>>
getSYCLBundleTargets(const llvm::object::ObjectFile &Obj);

} // namespace offloading
} // namespace llvm

#endif
