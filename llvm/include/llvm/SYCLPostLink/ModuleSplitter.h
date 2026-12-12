//===--------- ModuleSplitter.h - split a module into callgraphs ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// Functionality to split a module into call graphs. A callgraph here is a set
// of entry points with all functions reachable from them via a call. The result
// of the split is new modules containing corresponding callgraph.
//===----------------------------------------------------------------------===//

#ifndef LLVM_SYCLLOWERIR_MODULE_SPLITTER_H
#define LLVM_SYCLLOWERIR_MODULE_SPLITTER_H

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/SYCLLowerIR/SYCLDeviceRequirements.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/PropertySetIO.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llvm {

class Function;

namespace cl {
class OptionCategory;
} // namespace cl

namespace module_split {

constexpr char SyclEsimdSplitMdName[] = "sycl-esimd-split-status";
constexpr std::array<const char *, 2> SYCLDeviceLibs = {
    "libsycl-fallback-bfloat16.bc", "libsycl-native-bfloat16.bc"};

enum IRSplitMode {
  SPLIT_PER_TU,     // one module per translation unit
  SPLIT_PER_KERNEL, // one module per kernel
  SPLIT_AUTO,       // automatically select split mode
  SPLIT_NONE        // no splitting
};

// \returns IRSplitMode value if \p S is recognized. Otherwise, std::nullopt is
// returned.
std::optional<IRSplitMode> convertStringToSplitMode(StringRef S);

StringRef convertSplitModeToString(IRSplitMode Mode);

// What to do with the functions and global variables which a device image uses
// but does not define.
enum class UndefinedSymbolPolicy { Ignore, Warn, Error };

std::optional<UndefinedSymbolPolicy>
convertStringToUndefinedSymbolPolicy(StringRef S);

StringRef convertUndefinedSymbolPolicyToString(UndefinedSymbolPolicy Policy);

// A vector that contains all entry point functions in a split module.
using EntryPointSet = SetVector<Function *>;

enum class SyclEsimdSplitStatus { SYCL_ONLY, ESIMD_ONLY, SYCL_AND_ESIMD };

// Describes scope covered by each entry in the module-entry points map
// populated by the groupEntryPointsByScope function.
enum EntryPointsGroupScope {
  Scope_PerKernel, // one entry per kernel
  Scope_PerModule, // one entry per module
  Scope_Global     // single entry in the map for all kernels
};

// Represents a named group of device code entry points - kernels and
// SYCL_EXTERNAL functions. There are special group names - "<SYCL>" and
// "<ESIMD>" - which have effect on group processing.
struct EntryPointGroup {
  // Properties an entry point (EP) group
  struct Properties {
    // Whether all EPs are ESIMD, SYCL or there are both kinds.
    SyclEsimdSplitStatus HasESIMD = SyclEsimdSplitStatus::SYCL_AND_ESIMD;
    // Scope represented by EPs in a group
    EntryPointsGroupScope Scope = Scope_Global;

    Properties merge(const Properties &Other) const {
      Properties Res;
      Res.HasESIMD = HasESIMD == Other.HasESIMD
                         ? HasESIMD
                         : SyclEsimdSplitStatus::SYCL_AND_ESIMD;
      // Scope remains global
      return Res;
    }

    // Indicates that this group holds definitions of virtual functions - they
    // are outlined into separate device images and should be removed from all
    // other modules. The flag is used in ModuleDesc::cleanup
    bool HasVirtualFunctionDefinitions = false;
  };

  std::string GroupId;
  EntryPointSet Functions;
  Properties Props;

  EntryPointGroup(StringRef GroupId = "") : GroupId(GroupId) {}
  EntryPointGroup(StringRef GroupId, EntryPointSet &&Functions)
      : GroupId(GroupId), Functions(std::move(Functions)) {}
  EntryPointGroup(StringRef GroupId, EntryPointSet &&Functions,
                  const Properties &Props)
      : GroupId(GroupId), Functions(std::move(Functions)), Props(Props) {}

  // Tells if this group has only ESIMD entry points.
  bool isEsimd() const {
    return Props.HasESIMD == SyclEsimdSplitStatus::ESIMD_ONLY;
  }
  // Tells if this group has only SYCL entry points.
  bool isSycl() const {
    return Props.HasESIMD == SyclEsimdSplitStatus::SYCL_ONLY;
  }

  void saveNames(std::vector<std::string> &Dest) const;
  void rebuildFromNames(const std::vector<std::string> &Names, const Module &M);
  void rebuild(const Module &M);
};

using EntryPointGroupVec = std::vector<EntryPointGroup>;

// Annotates an llvm::Module with information necessary to perform and track
// result of device code (llvm::Module instances) splitting:
// - entry points of the module determined e.g. by a module splitter, as well
//   as information about entry point origin (e.g. result of a scoped split)
// - its properties, such as whether it has specialization constants uses
// It also provides convenience functions for entry point set transformation
// between llvm::Function object and string representations.
class ModuleDesc {
  std::unique_ptr<Module> M;
  EntryPointGroup EntryPoints;
  bool IsTopLevel = false;
  bool IsSYCLDeviceLib = false;
  mutable std::optional<SYCLDeviceRequirements> Reqs;

public:
  struct Properties {
    bool IsSpecConstantDefault = false;
    bool SpecConstsMet = false;
  };
  std::string Name = "";
  Properties Props;

  ModuleDesc(std::unique_ptr<Module> M, StringRef Name = "TOP-LEVEL")
      : M(std::move(M)), IsTopLevel(true), Name(Name) {
    // DeviceLib module doesn't include any entry point,it can be constructed
    // using ctor without any entry point related parameter.
    for (const auto *Fn : SYCLDeviceLibs) {
      if (StringRef(Fn) == Name) {
        IsSYCLDeviceLib = true;
        break;
      }
    }
  }

  ModuleDesc(std::unique_ptr<Module> M, EntryPointGroup &&EntryPoints,
             const Properties &Props)
      : M(std::move(M)), EntryPoints(std::move(EntryPoints)), Props(Props) {
    Name = this->EntryPoints.GroupId;
  }

  ModuleDesc(std::unique_ptr<Module> M, const std::vector<std::string> &Names,
             StringRef Name = "NoName")
      : M(std::move(M)), Name(Name) {
    rebuildEntryPoints(Names);
  }

  // Filters out functions which are not part of this module's entry point set.
  bool isEntryPointCandidate(const Function &F) const {
    if (EntryPoints.Functions.size() > 0) {
      return EntryPoints.Functions.contains(const_cast<Function *>(&F));
    }
    return IsTopLevel; // Top level module does not limit entry points set.
  }

  void assignMergedProperties(const ModuleDesc &MD1, const ModuleDesc &MD2);

  bool isESIMD() const { return EntryPoints.isEsimd(); }
  bool isSYCL() const { return EntryPoints.isSycl(); }
  bool isSYCLDeviceLib() const { return IsSYCLDeviceLib; }

  const EntryPointSet &entries() const { return EntryPoints.Functions; }
  const EntryPointGroup &getEntryPointGroup() const { return EntryPoints; }
  EntryPointSet &entries() { return EntryPoints.Functions; }
  Module &getModule() { return *M; }
  const Module &getModule() const { return *M; }
  std::unique_ptr<Module> releaseModulePtr() { return std::move(M); }

  // Sometimes, during module transformations, some Function objects within the
  // module are replaced with different Function objects with the same name (for
  // example, GenXSPIRVWriterAdaptor). Entry points need to be updated to
  // include the replacement function. save/rebuild pair of functions is
  // provided to automate this process.
  // TODO: this scheme is unnecessarily complex. The simpler and easier
  // maintainable one would be using a special function attribute for the
  // duration of post-link transformations.
  void saveEntryPointNames(std::vector<std::string> &Dest) {
    EntryPoints.saveNames(Dest);
  }

  void rebuildEntryPoints(const std::vector<std::string> &Names) {
    EntryPoints.rebuildFromNames(Names, getModule());
  }

  void rebuildEntryPoints(const Module &M) { EntryPoints.rebuild(M); }

  void rebuildEntryPoints() { EntryPoints.rebuild(*M); }

  void renameDuplicatesOf(const Module &M, StringRef Suff);

  // Fixups an invoke_simd target linkage so that it is not dropped by global
  // DCE performed on an ESIMD module after it splits out. If SimdF can't be
  // deduced, then we have real function pointer, and user code is assumed to
  // define proper linkage for the potential target functions.
  // Also saves old linkage into a function attribute.
  void fixupLinkageOfDirectInvokeSimdTargets();

  // Restores original linkage of invoke_simd targets. This effectively
  // re-enables DCE on invoke_simd targets with linkonce linkage.
  void restoreLinkageOfDirectInvokeSimdTargets();

  // Cleans up module IR - removes dead globals, debug info etc.
  void cleanup(bool AllowDeviceImageDependencies);

  bool isSpecConstantDefault() const;
  void setSpecConstantDefault(bool Value);

  std::unique_ptr<ModuleDesc> clone() const;

  std::string makeSymbolTable() const;

  const SYCLDeviceRequirements &getOrComputeDeviceRequirements() const {
    if (!Reqs.has_value())
      Reqs = computeDeviceRequirements(getModule(), entries());
    return *Reqs;
  }

  void saveSplitInformationAsMetadata();

#ifndef NDEBUG
  void verifyESIMDProperty() const;
#endif // NDEBUG

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  LLVM_DUMP_METHOD void dump() const;
#endif
};

// Module split support interface.
// It gets a module (in a form of module descriptor, to get additional info) and
// a collection of entry points groups. Each group specifies subset entry points
// from input module that should be included in a split module.
class ModuleSplitterBase {
protected:
  std::unique_ptr<ModuleDesc> Input;
  EntryPointGroupVec Groups;
  bool AllowDeviceImageDependencies;

protected:
  EntryPointGroup nextGroup() {
    assert(hasMoreSplits() && "Reached end of entry point groups list.");
    EntryPointGroup Res = std::move(Groups.back());
    Groups.pop_back();
    return Res;
  }

  Module &getInputModule() { return Input->getModule(); }

  std::unique_ptr<Module> releaseInputModule() {
    return Input->releaseModulePtr();
  }

public:
  ModuleSplitterBase(std::unique_ptr<ModuleDesc> MD,
                     EntryPointGroupVec &&GroupVec,
                     bool AllowDeviceImageDependencies)
      : Input(std::move(MD)), Groups(std::move(GroupVec)),
        AllowDeviceImageDependencies(AllowDeviceImageDependencies) {
    assert(!Groups.empty() && "Entry points groups collection is empty!");
  }

  // For device global variables with the 'device_image_scope' property,
  // the function checks that there are no usages of a single device global
  // variable from kernels grouped to different modules. Otherwise, an error is
  // returned.
  Error verifyNoCrossModuleDeviceGlobalUsage();

  virtual ~ModuleSplitterBase() = default;

  // Gets next subsequence of entry points in an input module and provides split
  // submodule containing these entry points and their dependencies.
  virtual std::unique_ptr<ModuleDesc> nextSplit() = 0;

  // Returns a number of remaining modules, which can be split out using this
  // splitter. The value is reduced by 1 each time nextSplit is called.
  size_t remainingSplits() const { return Groups.size(); }

  // Check that there are still submodules to split.
  bool hasMoreSplits() const { return remainingSplits() > 0; }
};

SmallVector<std::unique_ptr<ModuleDesc>, 2>
splitByESIMD(std::unique_ptr<ModuleDesc> MD, bool EmitOnlyKernelsAsEntryPoints,
             bool AllowDeviceImageDependencies);

/// Maps entry points to the slices of the device code they belong to. Entry
/// points of different slices are never put into the same split module, in any
/// split mode.
using EntryPointSlices = StringMap<unsigned>;

/// Creates a splitter which splits \p MD according to \p Mode.
/// \p Slices, if given, is applied on top of the split mode \p Mode.
/// The splitter does not report undefined symbols: callers must run
/// diagnoseUndefinedSymbols() on every module returned by nextSplit().
/// TODO: run the check inside the splitter, see
/// https://github.com/intel/llvm/issues/24241.
std::unique_ptr<ModuleSplitterBase>
getDeviceCodeSplitter(std::unique_ptr<ModuleDesc> MD, IRSplitMode Mode,
                      bool IROutputOnly, bool EmitOnlyKernelsAsEntryPoints,
                      bool AllowDeviceImageDependencies,
                      const EntryPointSlices *Slices = nullptr);

/// Reads the slices of the entry points from \p File. Every line of the file
/// holds the name of an entry point and the index of its slice, separated by a
/// space.
Expected<EntryPointSlices> readEntryPointSlices(StringRef File);

/// Writes \p Slices to \p File in the format read by readEntryPointSlices.
Error writeEntryPointSlices(StringRef File, const EntryPointSlices &Slices);

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD void dumpEntryPoints(const EntryPointSet &C,
                                      const char *Msg = "", int Tab = 0);
LLVM_DUMP_METHOD void dumpEntryPoints(const Module &M,
                                      bool OnlyKernelsAreEntryPoints = false,
                                      const char *Msg = "", int Tab = 0);
#endif

struct SplitModule {
  std::string ModuleFilePath;
  util::PropertySetRegistry Properties;
  std::string Symbols;
  std::string CompileOptions;
  std::string LinkOptions;

  SplitModule() = default;
  SplitModule(const SplitModule &) = default;
  SplitModule &operator=(const SplitModule &) = default;
  SplitModule(SplitModule &&) = default;
  SplitModule &operator=(SplitModule &&) = default;

  SplitModule(std::string_view File, util::PropertySetRegistry Properties,
              std::string Symbols = "", std::string CompileOptions = "",
              std::string LinkOptions = "")
      : ModuleFilePath(File), Properties(std::move(Properties)),
        Symbols(std::move(Symbols)), CompileOptions(std::move(CompileOptions)),
        LinkOptions(std::move(LinkOptions)) {}
};

struct ModuleSplitterSettings {
  IRSplitMode Mode;
  bool AllowDeviceImageDependencies = false;
  UndefinedSymbolPolicy UndefinedSymbols = UndefinedSymbolPolicy::Warn;
  EntryPointSlices Slices;
};

/// PreSplitProcessingPipeline maintains correctness.
/// Note: After migration from sycl-post-link to NewOffload Model this
/// functionality should move to clang-sycl-linker or clang-linker-wrapper.
bool runPreSplitProcessingPipeline(Module &M);

/// Splits the given module \p M according to the given \p Settings.
/// Every output split part is passed into \p PostSplitCallback.
Error splitSYCLModule(
    std::unique_ptr<Module> M, ModuleSplitterSettings Settings,
    function_ref<Error(std::unique_ptr<ModuleDesc>)> PostSplitCallback);

/// Returns true if \p F is an entry point of the device code. Kernels are
/// always entry points. Unless \p EmitOnlyKernelsAsEntryPoints is set,
/// SYCL_EXTERNAL functions are entry points as well.
bool isEntryPoint(const Function &F, bool EmitOnlyKernelsAsEntryPoints);

bool isESIMDFunction(const Function &F);

/// Reports the functions and global variables which the device image \p MD
/// uses but does not define, together with the entry points which use them.
/// Symbols resolved by the device backend and virtual functions, which are
/// defined in other device images, are not reported. With
/// UndefinedSymbolPolicy::Warn, they are reported as warnings. With
/// UndefinedSymbolPolicy::Error, the returned error lists them. Nothing is
/// reported with UndefinedSymbolPolicy::Ignore or
/// \p AllowDeviceImageDependencies.
Error diagnoseUndefinedSymbols(const ModuleDesc &MD,
                               UndefinedSymbolPolicy Policy,
                               bool AllowDeviceImageDependencies);

bool canBeImportedFunction(const Function &F,
                           bool AllowDeviceImageDependencies);

} // namespace module_split

} // namespace llvm

#endif // LLVM_SYCLLOWERIR_MODULE_SPLITTER_H
