//===--- SYCL.h - SYCL ToolChain Implementations ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_SYCL_H
#define LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_SYCL_H

#include "clang/Driver/SyclInstallationDetector.h"
#include "clang/Driver/Tool.h"
#include "clang/Driver/ToolChain.h"
#include "llvm/ADT/StringSet.h"

namespace clang {
namespace driver {

// This is a mapping between the user provided --offload-arch value for Intel
// GPU targets and the spir64_gen device name accepted by OCLOC (the Intel GPU
// AOT compiler).
StringRef mapIntelGPUArchName(StringRef ArchName);

class Command;

namespace tools {
namespace SYCL {

void constructLLVMForeachCommand(Compilation &C, const JobAction &JA,
                                 std::unique_ptr<Command> InputCommand,
                                 const InputInfoList &InputFiles,
                                 const InputInfo &Output, const Tool *T,
                                 StringRef Increment, StringRef Ext = "out",
                                 StringRef ParallelJobs = "");

// Populates the SYCL device traits macros.
void populateSYCLDeviceTraitsMacrosArgs(
    Compilation &C, const llvm::opt::ArgList &Args,
    const SmallVectorImpl<std::pair<const ToolChain *, StringRef>> &Targets);

// Returns the -D__SYCL_TARGET_*__ macro (if any) for a SYCL device target
// triple, given the device name bound to it.
SmallString<64> getSYCLTargetMacro(const llvm::Triple &TT, StringRef Device);

bool shouldDoPerObjectFileLinking(const Compilation &C);

/// Returns true if \p Triple is the only triple that --offload-arch compiles an
/// IGCA target, e.g. igca_30r, or an Intel GPU, e.g. xe-pvc, for:
/// spir64-unknown-unknown.
bool isIGCATriple(const llvm::Triple &Triple);

// Returns the device sanitizer ("address", "memory" or "thread") enabled by
// -fsanitize= or forwarded with -Xsycl-target-frontend or -Xarch_device, or
// an empty string.
StringRef getDeviceSanitizerKind(const llvm::opt::ArgList &Args);
// Runs llvm-spirv to convert spirv to bc, llvm-link, which links multiple LLVM
// bitcode. Converts generated bc back to spirv using llvm-spirv, wraps with
// offloading information. Finally compiles to object using llc
class LLVM_LIBRARY_VISIBILITY Linker : public Tool {
public:
  Linker(const ToolChain &TC) : Tool("SYCL::Linker", "sycl-link", TC) {}

  bool hasIntegratedCPP() const override { return false; }

  void ConstructJob(Compilation &C, const JobAction &JA,
                    const InputInfo &Output, const InputInfoList &Inputs,
                    const llvm::opt::ArgList &TCArgs,
                    const char *LinkingOutput) const override;

private:
  /// \return llvm-link output file name.
  const char *constructLLVMLinkCommand(Compilation &C, const JobAction &JA,
                                       const InputInfo &Output,
                                       const llvm::opt::ArgList &Args,
                                       llvm::StringRef SubArchName,
                                       llvm::StringRef OutputFilePrefix,
                                       const InputInfoList &InputFiles) const;
};

namespace gen {

class LLVM_LIBRARY_VISIBILITY BackendCompiler : public Tool {
public:
  BackendCompiler(const ToolChain &TC)
      : Tool("gen::BackendCompiler", "gen compiler", TC) {}

  bool hasIntegratedCPP() const override { return false; }

  void ConstructJob(Compilation &C, const JobAction &JA,
                    const InputInfo &Output, const InputInfoList &Inputs,
                    const llvm::opt::ArgList &TCArgs,
                    const char *LinkingOutput) const override;
};

StringRef resolveGenDevice(StringRef DeviceName);
SmallString<64> getGenDeviceMacro(StringRef DeviceName);
StringRef getGenGRFFlag(StringRef GRFMode);

// Returns the rightmost "-device <arch>" value in Tokens, or empty if none.
StringRef getEmbeddedDeviceArch(ArrayRef<const char *> Tokens);

// Returns the full path of the ocloc tool to be used for AOT compilation and
// for emitting the ocloc help information.  A user provided --ocloc-path= is
// honored above all other lookup locations.  If not found, the tool (ocloc) is
// returned with no directory.
const char *getOclocPath(const Compilation &C, const ToolChain &TC,
                         const llvm::opt::ArgList &Args);

// Prefix for GPU specific targets used for -fsycl-targets
constexpr char IntelGPU[] = "intel_gpu_";
constexpr char NvidiaGPU[] = "nvidia_gpu_";
constexpr char AmdGPU[] = "amd_gpu_";

template <auto GPUArh> std::optional<StringRef> isGPUTarget(StringRef Target) {
  // Handle target specifications that resemble '(intel, nvidia, amd)_gpu_*'
  // here.
  if (Target.starts_with(GPUArh)) {
    return resolveGenDevice(Target);
  }
  return std::nullopt;
}

} // end namespace gen

namespace x86_64 {

class LLVM_LIBRARY_VISIBILITY BackendCompiler : public Tool {
public:
  BackendCompiler(const ToolChain &TC)
      : Tool("x86_64::BackendCompiler", "x86_64 compiler", TC) {}

  bool hasIntegratedCPP() const override { return false; }

  void ConstructJob(Compilation &C, const JobAction &JA,
                    const InputInfo &Output, const InputInfoList &Inputs,
                    const llvm::opt::ArgList &TCArgs,
                    const char *LinkingOutput) const override;
};

} // end namespace x86_64
} // end namespace SYCL
} // end namespace tools

namespace toolchains {

class LLVM_LIBRARY_VISIBILITY SYCLToolChain : public ToolChain {
public:
  SYCLToolChain(const Driver &D, const llvm::Triple &Triple,
                const ToolChain &HostTC, const llvm::opt::ArgList &Args);

  const llvm::Triple *getAuxTriple() const override {
    return &HostTC.getTriple();
  }

  llvm::opt::DerivedArgList *
  TranslateArgs(const llvm::opt::DerivedArgList &Args, BoundArch BA,
                Action::OffloadKind DeviceOffloadKind) const override;
  void
  addClangTargetOptions(const llvm::opt::ArgList &DriverArgs,
                        llvm::opt::ArgStringList &CC1Args, BoundArch BA,
                        Action::OffloadKind DeviceOffloadKind) const override;
  /// Interpret compiler-owned options using the full target context. These
  /// arguments are serialized with device images. They retain the existing
  /// backend protocol, including the JIT runtime's frontend-option spellings.
  /// \p AOTDevices are the Intel GPUs of an IGCA target. If not empty, the
  /// spir64_gen options are used.
  llvm::opt::ArgStringList getSPIRVCompilationOptions(
      const llvm::Triple &Triple, const llvm::opt::ArgList &Args,
      const JobAction &JA, const ToolChain &HostTC, StringRef Device = "",
      ArrayRef<StringRef> AOTDevices = {}) const;

  /// Interpret only linker options. Do not process compiler options or
  /// generate compiler defaults during link orchestration. If \p UseOcloc,
  /// return the spir64_gen options, which ocloc also takes for an IGCA target
  /// with Intel GPUs.
  llvm::opt::ArgStringList getSPIRVLinkOptions(const llvm::Triple &Triple,
                                               const llvm::opt::ArgList &Args,
                                               bool UseOcloc = false) const;

  /// Append compilation options and any applicable linker options for the old
  /// offload driver, which does not split their ownership. Used by AOT backend
  /// jobs and the offload wrapper's JIT image metadata. Linker options
  /// currently apply only to the GEN subarchitecture, so non-GEN JIT targets
  /// append only compilation options.
  void AddSPIRVImpliedTargetArgs(const llvm::Triple &Triple,
                                 const llvm::opt::ArgList &Args,
                                 llvm::opt::ArgStringList &CmdArgs,
                                 const JobAction &JA, const ToolChain &HostTC,
                                 StringRef Device = "") const;
  void TranslateBackendTargetArgs(const llvm::Triple &Triple,
                                  const llvm::opt::ArgList &Args,
                                  llvm::opt::ArgStringList &CmdArgs,
                                  StringRef Device = "") const;
  void TranslateLinkerTargetArgs(const llvm::Triple &Triple,
                                 const llvm::opt::ArgList &Args,
                                 llvm::opt::ArgStringList &CmdArgs,
                                 StringRef Device = "") const;
  void TranslateTargetOpt(const llvm::Triple &Triple,
                          const llvm::opt::ArgList &Args,
                          llvm::opt::ArgStringList &CmdArgs,
                          llvm::opt::OptSpecifier Opt,
                          llvm::opt::OptSpecifier Opt_EQ,
                          StringRef Device) const;
  // Provides a vector of device library names that are associated with the
  // given triple and AOT information.
  SmallVector<ToolChain::BitCodeLibraryInfo, 8>
  getDeviceLibNames(const Driver &D, const llvm::opt::ArgList &Args,
                    const llvm::Triple &TargetTriple) const;

  bool useIntegratedAs() const override { return true; }
  bool isPICDefault() const override {
    if (this->getTriple().isNativeCPU())
      return this->HostTC.isPICDefault();
    return false;
  }
  llvm::codegenoptions::DebugInfoFormat getDefaultDebugFormat() const override {
    if (this->getTriple().isNativeCPU() &&
        this->HostTC.getTriple().isWindowsMSVCEnvironment())
      return this->HostTC.getDefaultDebugFormat();
    return ToolChain::getDefaultDebugFormat();
  }
  bool isPIEDefault(const llvm::opt::ArgList &Args) const override {
    return false;
  }
  bool isPICDefaultForced() const override { return false; }

  void addClangWarningOptions(llvm::opt::ArgStringList &CC1Args) const override;
  CXXStdlibType GetCXXStdlibType(const llvm::opt::ArgList &Args) const override;
  void addSYCLIncludeArgs(const llvm::opt::ArgList &DriverArgs,
                          llvm::opt::ArgStringList &CC1Args) const override;
  void
  AddClangSystemIncludeArgs(const llvm::opt::ArgList &DriverArgs,
                            llvm::opt::ArgStringList &CC1Args) const override;
  void AddClangCXXStdlibIncludeArgs(
      const llvm::opt::ArgList &Args,
      llvm::opt::ArgStringList &CC1Args) const override;
  VersionTuple
  computeMSVCVersion(const Driver *D,
                     const llvm::opt::ArgList &Args) const override;

  // Provides a vector of device library names including the full path that are
  // associated with the offloading kind.
  llvm::SmallVector<BitCodeLibraryInfo, 12>
  getDeviceLibs(const llvm::opt::ArgList &Args, BoundArch BA,
                const Action::OffloadKind DeviceOffloadingKind) const override;

  SanitizerMask
  getSupportedSanitizers(BoundArch BA,
                         Action::OffloadKind DeviceOffloadKind) const override;

protected:
  Tool *buildBackendCompiler() const override;
  Tool *buildLinker() const override;

private:
  void TranslateGPUTargetOpt(const llvm::opt::ArgList &Args,
                             llvm::opt::ArgStringList &CmdArgs,
                             llvm::opt::OptSpecifier Opt_EQ) const;
  const ToolChain &HostTC;
  SYCLInstallationDetector SYCLInstallation;
  /// The sorted Intel GPU lists, e.g. "xe-mtl-h,xe-mtl-u", for which a -device
  /// from the user has been reported, so that the error is given once per Intel
  /// GPU list, not once per source file.
  mutable llvm::StringSet<> UserDeviceDiagnosed;
};

// TC is a SYCLToolChain only for SPIR/SPIR-V/NativeCPU triples (NVPTX/AMDGCN
// reuse CudaToolChain/AMDGPUToolChain). Returns TC cast when safe, else
// builds a scratch SYCLToolChain (owned by \p SYCLTC) from TC's triple.
const SYCLToolChain &getSYCLToolChain(const Driver &D, const ToolChain &TC,
                                      const ToolChain &HostTC,
                                      const llvm::opt::ArgList &Args,
                                      std::unique_ptr<SYCLToolChain> &SYCLTC);

} // end namespace toolchains
} // end namespace driver
} // end namespace clang

#endif // LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_SYCL_H
