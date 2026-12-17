//===-- clang-linker-wrapper/ClangLinkerWrapper.cpp -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This tool works as a wrapper over a linking job. This tool is used to create
// linked device images for offloading. It scans the linker's input for embedded
// device offloading data stored in sections `.llvm.offloading` and extracts it
// as a temporary file. The extracted device files will then be passed to a
// device linking job to create a final device image.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/Cuda.h"
#include "clang/Basic/LinkerFlavor.h"
#include "clang/Basic/TargetID.h"
#include "clang/Basic/Version.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/Frontend/Offloading/SYCLBackendOptions.h"
#include "llvm/Frontend/Offloading/SYCLOffloadWrapper.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/LTO/LTO.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/Archive.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/IRObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Object/SYCLBIN.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#include "llvm/SYCLLowerIR/SpecConstants.h"
#include "llvm/SYCLPostLink/ModuleSplitter.h"
#include "llvm/SYCLPostLink/PerTargetProperties.h"
#include "llvm/SYCLPostLink/SYCLPostLink.h"
#include "llvm/SYCLPostLink/SpecializationConstants.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileOutputBuffer.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/IntelGPUTargetParser.h"
#include <optional>

#define COMPILE_OPTS "compile-opts"
#define LINK_OPTS "link-opts"

using namespace llvm;
using namespace llvm::opt;
using namespace llvm::object;

/// Path of the current binary.
static const char *LinkerExecutable;

/// Save intermediary results.
static bool SaveTemps = false;

/// Print arguments without executing.
static bool DryRun = false;

/// Print verbose output.
static bool Verbose = false;

/// Filename of the executable being created.
static StringRef ExecutableName;

/// The number of IGCA targets whose device images are combined into
/// uber-modules, see createIGCAUberModules.
static size_t NumIGCATargets = 0;

/// Binary path for the CUDA installation.
static std::string CudaBinaryPath;

/// Mutex lock to protect writes to shared TempFiles in parallel.
static std::mutex TempFilesMutex;

/// Serializes warnings emitted by device links that run in parallel.
static std::mutex WarningMutex;

/// Temporary files created by the linker wrapper.
static std::list<SmallString<128>> TempFiles;

static std::optional<llvm::module_split::IRSplitMode> SYCLModuleSplitMode;

static bool UseSYCLPostLinkTool;

static bool OutputSYCLBIN = false;

static SYCLBIN::BundleState SYCLBINState = SYCLBIN::BundleState::Input;

/// Whether the device code being linked comes from SYCLBIN input files.
static bool LinkingSYCLBINFiles = false;

static SmallString<128> OffloadImageDumpDir;

/// The triple, arch and code of a device image, as in OffloadFile::TargetID.
using TripleAndArch = std::tuple<std::string, std::string, std::string>;
struct TripleAndArchInfo {
  static unsigned getHashValue(const TripleAndArch &K) {
    return hash_combine(std::get<0>(K), std::get<1>(K), std::get<2>(K));
  }
  static bool isEqual(const TripleAndArch &L, const TripleAndArch &R) {
    return L == R;
  }
};

using FuncNameSet = SmallSet<std::string, 4>;
static DenseMap<TripleAndArch, FuncNameSet, TripleAndArchInfo>
    SYCLRegisterLibFuncMap;

/// Whether or not to look through symlinks when resolving binaries.
static bool CanonicalPrefixes = true;

using OffloadingImage = OffloadBinary::OffloadingImage;

static bool usesLLVMOffloadWrapper(ArrayRef<OffloadingImage> Images) {
  return llvm::any_of(Images, [](const OffloadingImage &Image) {
    return Triple(Image.StringData.lookup("triple")).getEnvironment() ==
           Triple::LLVM;
  });
}

namespace llvm {
// Provide DenseMapInfo so that OffloadKind can be used in a DenseMap.
template <> struct DenseMapInfo<OffloadKind> {
  static unsigned getHashValue(const OffloadKind &Val) { return Val; }

  static bool isEqual(const OffloadKind &LHS, const OffloadKind &RHS) {
    return LHS == RHS;
  }
};
} // namespace llvm

namespace {
using std::error_code;

/// Must not overlap with llvm::opt::DriverFlag.
enum WrapperFlags {
  WrapperOnlyOption = (1 << 4), // Options only used by the linker wrapper.
  DeviceOnlyOption = (1 << 5),  // Options only used for device linking.
};

/// Option visibilities; see LinkerWrapperOpts.td. Must not overlap with
/// llvm::opt::DefaultVis.
enum WrapperVisibility {
  GNUFlavor = (1 << 1),
  MSVCFlavor = (1 << 2),
  LLVMOption = (1 << 3), // Options in -mllvm and --offload-opt= values.
};

enum ID {
  OPT_INVALID = 0, // This is not an option ID.
#define OPTION(...) LLVM_MAKE_OPT_ID(__VA_ARGS__),
#include "LinkerWrapperOpts.inc"
  LastOption
#undef OPTION
};

#define OPTTABLE_CODE
#include "LinkerWrapperOpts.inc"

class WrapperOptTable : public opt::OptTable {
public:
  WrapperOptTable() : opt::OptTable(optionTables()) {}
};

const OptTable &getOptTable() {
  static const WrapperOptTable Table;
  return Table;
}

void printCommands(ArrayRef<StringRef> CmdArgs) {
  if (CmdArgs.empty())
    return;

  llvm::errs() << " \"" << CmdArgs.front() << "\" ";
  for (auto IC = std::next(CmdArgs.begin()), IE = CmdArgs.end(); IC != IE; ++IC)
    llvm::errs() << *IC << (std::next(IC) != IE ? " " : "\n");
}

[[noreturn]] void reportError(Error E) {
  outs().flush();
  logAllUnhandledErrors(std::move(E),
                        WithColor::error(errs(), LinkerExecutable));
  exit(EXIT_FAILURE);
}

/// Create an extra user-specified \p OffloadFile and append it to \p Binaries.
/// TODO: We should find a way to wrap these as libraries instead.
Error addInputBitcodeLibrary(StringRef Input,
                             SmallVectorImpl<OffloadFile> &Binaries) {
  auto [Device, Path] = StringRef(Input).split('=');
  auto [String, Arch] = Device.rsplit('-');
  auto [Kind, Triple] = String.split('-');

  llvm::ErrorOr<std::unique_ptr<MemoryBuffer>> ImageOrError =
      llvm::MemoryBuffer::getFileOrSTDIN(Path);
  if (std::error_code EC = ImageOrError.getError())
    return createFileError(Path, EC);

  OffloadingImage Image{};
  Image.TheImageKind = IMG_Bitcode;
  Image.TheOffloadKind = getOffloadKind(Kind);
  Image.StringData["triple"] = Triple;
  Image.StringData["arch"] = Arch;
  // This helper is only used to wrap objects extracted via unbundling, i.e.
  // old-model device code. Tag it so later SPIR/SPIRV device-library
  // resolution knows it's needed here.
  Image.StringData["old-offload-model"] = "1";
  Image.Image = std::move(*ImageOrError);

  std::unique_ptr<MemoryBuffer> Binary = MemoryBuffer::getMemBufferCopy(
      OffloadBinary::write(Image), Image.Image->getBufferIdentifier());
  auto NewBinaryOrErr = OffloadBinary::create(*Binary);
  if (!NewBinaryOrErr)
    return NewBinaryOrErr.takeError();
  Binaries.emplace_back(std::move((*NewBinaryOrErr)[0]));
  return Error::success();
}

/// Return the option visibility for the last '--linker-flavor=' (default
/// 'gnu'), so that only options valid for that linker flavor are parsed. The
/// flavor must be known before parsing, so read it from the raw arguments.
static unsigned getFlavorVisibility(ArrayRef<const char *> ArgStrings) {
  StringRef Name = clang::getLinkerFlavorName(clang::LinkerFlavor::GNU);
  for (StringRef Arg : ArgStrings)
    if (Arg.consume_front("--linker-flavor="))
      Name = Arg;

  std::optional<clang::LinkerFlavor> Flavor =
      clang::getLinkerFlavorFromName(Name);
  if (!Flavor)
    reportError(createStringError(
        "invalid linker flavor '" + Name.str() + "'; expected '" +
        clang::getLinkerFlavorName(clang::LinkerFlavor::GNU) + "' or '" +
        clang::getLinkerFlavorName(clang::LinkerFlavor::MSVC) + "'"));

  switch (*Flavor) {
  case clang::LinkerFlavor::GNU:
    return GNUFlavor;
  case clang::LinkerFlavor::MSVC:
    return MSVCFlavor;
  }
  llvm_unreachable("unknown linker flavor");
}

/// Return the visibility mask to parse with: shared options plus the options
/// of the linker flavor.
Visibility getWrapperVisibility(ArrayRef<const char *> ArgStrings) {
  return Visibility(DefaultVis | getFlavorVisibility(ArgStrings));
}

/// Parse the wrapper's command line. Expanded response file strings are owned
/// by \p Saver, which must outlive the returned list. If \p VisibilityOut is
/// set, it receives the visibility mask used for parsing.
InputArgList parseWrapperArgs(int Argc, char **Argv, StringSaver &Saver,
                              Visibility *VisibilityOut = nullptr) {
  SmallVector<const char *, 0> ArgStrings;
  cl::expandResponseFiles(Argc, Argv, /*EnvVar=*/nullptr, Saver, ArgStrings);

  Visibility VisibilityMask = getWrapperVisibility(ArgStrings);
  if (VisibilityOut)
    *VisibilityOut = VisibilityMask;

  unsigned MissingArgIndex, MissingArgCount;
  InputArgList Args = getOptTable().ParseArgs(ArgStrings, MissingArgIndex,
                                              MissingArgCount, VisibilityMask);
  if (MissingArgCount)
    reportError(createStringError(Twine(Args.getArgString(MissingArgIndex)) +
                                  ": missing argument"));
  return Args;
}

std::string getExecutableDir(const char *Name) {
  if (!CanonicalPrefixes)
    return sys::path::parent_path(LinkerExecutable).str();
  void *Ptr = reinterpret_cast<void *>(&getExecutableDir);
  return sys::path::parent_path(sys::fs::getMainExecutable(Name, Ptr)).str();
}

/// Get a temporary filename suitable for output.
Expected<StringRef> createOutputFile(const Twine &Prefix, StringRef Extension) {
  std::scoped_lock<decltype(TempFilesMutex)> Lock(TempFilesMutex);
  SmallString<128> OutputFile;
  std::string PrefixStr = clang::sanitizeTargetIDInFileName(Prefix.str());

  if (SaveTemps) {
    (PrefixStr + "." + Extension).toNullTerminatedStringRef(OutputFile);
  } else {
    if (std::error_code EC = sys::fs::createTemporaryFile(
            sys::path::filename(PrefixStr), Extension, OutputFile))
      return createFileError(OutputFile, EC);
  }

  TempFiles.emplace_back(std::move(OutputFile));
  return TempFiles.back();
}

/// Execute the command \p ExecutablePath with the arguments \p Args.
/// If \p Proc is set, launch without waiting and store the process handle.
Error executeCommands(StringRef ExecutablePath, ArrayRef<StringRef> Args,
                      sys::ProcessInfo *Proc = nullptr) {
  if (Verbose || DryRun)
    printCommands(Args);

  if (DryRun)
    return Error::success();

  auto Launch = [&](ArrayRef<StringRef> ExecArgs) -> Error {
    if (Proc) {
      bool ExecutionFailed = false;
      *Proc = sys::ExecuteNoWait(ExecutablePath, ExecArgs, std::nullopt, {}, 0,
                                 nullptr, &ExecutionFailed);
      if (ExecutionFailed)
        return createStringError(
            "'%s' failed", sys::path::filename(ExecutablePath).str().c_str());
      return Error::success();
    }
    if (sys::ExecuteAndWait(ExecutablePath, ExecArgs))
      return createStringError(
          "'%s' failed", sys::path::filename(ExecutablePath).str().c_str());
    return Error::success();
  };

  // If the command line fits within system limits, execute directly.
  if (sys::commandLineFitsWithinSystemLimits(ExecutablePath, Args))
    return Launch(Args);

  // Write the arguments to a response file and pass that instead.
  auto TempFileOrErr = createOutputFile("response", "rsp");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallString<256> Contents;
  raw_svector_ostream OS(Contents);
  for (StringRef Arg : llvm::drop_begin(Args)) {
    sys::printArg(OS, Arg, /*Quote=*/true);
    OS << " ";
  }

  if (std::error_code EC = sys::writeFileWithEncoding(*TempFileOrErr, Contents))
    return createStringError("failed to write response file: %s",
                             EC.message().c_str());

  std::string ResponseFile = ("@" + *TempFileOrErr).str();
  SmallVector<StringRef, 2> NewArgs = {Args.front(), ResponseFile};
  return Launch(NewArgs);
}

Expected<std::string> findProgram(StringRef Name, ArrayRef<StringRef> Paths) {

  ErrorOr<std::string> Path = sys::findProgramByName(Name, Paths);
  if (!Path)
    Path = sys::findProgramByName(Name);
  if (!Path && DryRun)
    return Name.str();
  if (!Path)
    return createStringError(Path.getError(),
                             "unable to find '" + Name + "' in path");
  return *Path;
}

/// Locate the 'ocloc' tool used for Intel GPU AOT compilation.
Expected<std::string> findOcloc(const ArgList &Args) {
  if (Arg *A = Args.getLastArg(OPT_ocloc_path_EQ)) {
    StringRef Dir = A->getValue();
    if (Dir.empty())
      return createStringError("no directory given for '" + A->getSpelling() +
                               "'");
    if (DryRun) {
      SmallString<128> OclocPath(Dir);
      sys::path::append(OclocPath, "ocloc");
      return std::string(OclocPath);
    }
    // Only look in the given directory.  The tool name is resolved by
    // findProgramByName, which takes care of any platform specific executable
    // extension.
    if (ErrorOr<std::string> Path = sys::findProgramByName("ocloc", {Dir}))
      return *Path;
    return createStringError("unable to find 'ocloc' in '" + Dir + "'");
  }
  return findProgram("ocloc", {getExecutableDir("ocloc")});
}

bool linkerSupportsLTO(const ArgList &Args) {
  llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  return Triple.isNVPTX() || Triple.isAMDGPU() ||
         (!Triple.isGPU() &&
          Args.getLastArgValue(OPT_linker_path_EQ).ends_with("lld"));
}

/// Returns the hashed value for a constant string.
std::string getHash(StringRef Str) {
  llvm::MD5 Hasher;
  llvm::MD5::MD5Result Hash;
  Hasher.update(Str);
  Hasher.final(Hash);
  return llvm::utohexstr(Hash.low(), /*LowerCase=*/true);
}

/// Renames offloading entry sections in a relocatable link so they do not
/// conflict with a later link job.
Error relocateOffloadSection(const ArgList &Args, StringRef Output) {
  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  if (Triple.isOSWindows())
    return createStringError(
        "Relocatable linking is not supported on COFF targets");

  Expected<std::string> ObjcopyPath =
      findProgram("llvm-objcopy", {getExecutableDir("llvm-objcopy")});
  if (!ObjcopyPath)
    return ObjcopyPath.takeError();

  // Use the linker output file to get a unique hash. This creates a unique
  // identifier to rename the sections to that is deterministic to the contents.
  auto BufferOrErr = DryRun ? MemoryBuffer::getMemBuffer("")
                            : MemoryBuffer::getFileOrSTDIN(Output);
  if (!BufferOrErr)
    return createStringError("Failed to open %s", Output.str().c_str());
  std::string Suffix = "_" + getHash((*BufferOrErr)->getBuffer());

  SmallVector<StringRef> ObjcopyArgs = {
      *ObjcopyPath,
      Output,
  };

  // Remove the old .llvm.offloading section to prevent further linking.
  ObjcopyArgs.emplace_back("--remove-section");
  ObjcopyArgs.emplace_back(".llvm.offloading");
  StringRef Prefix = "llvm";
  auto Section = (Prefix + "_offload_entries").str();
  // Rename the offloading entries to make them private to this link unit.
  ObjcopyArgs.emplace_back("--rename-section");
  ObjcopyArgs.emplace_back(
      Args.MakeArgString(Section + "=" + Section + Suffix));

  // Rename the __start_ / __stop_ symbols appropriately to iterate over the
  // newly renamed section containing the offloading entries.
  ObjcopyArgs.emplace_back("--redefine-sym");
  ObjcopyArgs.emplace_back(Args.MakeArgString("__start_" + Section + "=" +
                                              "__start_" + Section + Suffix));
  ObjcopyArgs.emplace_back("--redefine-sym");
  ObjcopyArgs.emplace_back(Args.MakeArgString("__stop_" + Section + "=" +
                                              "__stop_" + Section + Suffix));

  if (Error Err = executeCommands(*ObjcopyPath, ObjcopyArgs))
    return Err;

  return Error::success();
}

/// Runs the wrapped linker job with the newly created input.
Error runLinker(ArrayRef<StringRef> Files, const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("Execute host linker");

  // Render the linker arguments and add the newly created image. We add it
  // after the output file to ensure it is linked with the correct libraries.
  StringRef LinkerPath = Args.getLastArgValue(OPT_linker_path_EQ);
  if (LinkerPath.empty())
    return createStringError("linker path missing, must pass 'linker-path'");
  ArgStringList NewLinkerArgs;
  for (const opt::Arg *Arg : Args) {
    // Do not forward arguments only intended for the linker wrapper.
    if (Arg->getOption().hasFlag(WrapperOnlyOption))
      continue;

    Arg->render(Args, NewLinkerArgs);
    if (Arg->getOption().matches(OPT_o) || Arg->getOption().matches(OPT_out))
      llvm::transform(Files, std::back_inserter(NewLinkerArgs),
                      [&](StringRef A) { return Args.MakeArgString(A); });
  }

  SmallVector<StringRef> LinkerArgs({LinkerPath});
  for (StringRef Arg : NewLinkerArgs)
    LinkerArgs.push_back(Arg);
  if (Error Err = executeCommands(LinkerPath, LinkerArgs))
    return Err;

  if (Args.hasArg(OPT_relocatable))
    return relocateOffloadSection(Args, ExecutableName);

  return Error::success();
}

void printVersion(raw_ostream &OS) {
  OS << clang::getClangToolFullVersion("clang-linker-wrapper") << '\n';
}

namespace nvptx {
Expected<StringRef>
fatbinary(ArrayRef<std::pair<StringRef, StringRef>> InputFiles,
          const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("NVPTX fatbinary");
  // NVPTX uses the fatbinary program to bundle the linked images.
  Expected<std::string> FatBinaryPath =
      findProgram("fatbinary", {CudaBinaryPath + "/bin"});
  if (!FatBinaryPath)
    return FatBinaryPath.takeError();

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  // Create a new file to write the linked device image to.
  auto TempFileOrErr = createOutputFile(ExecutableName, "fatbin");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 16> CmdArgs;
  CmdArgs.push_back(*FatBinaryPath);
  CmdArgs.push_back(Triple.isArch64Bit() ? "-64" : "-32");
  CmdArgs.push_back("--create");
  CmdArgs.push_back(*TempFileOrErr);
  for (const auto &[File, Arch] : InputFiles) {
    StringRef Kind = "elf";
    StringRef ArchId = Arch;
    if (Arch.starts_with("sm_")) {
      ArchId = Arch.drop_front(3);
    } else if (Arch.starts_with("compute_")) {
      Kind = "ptx";
      ArchId = Arch.drop_front(8);
    }

    CmdArgs.push_back(Args.MakeArgString("--image3=kind=" + Kind +
                                         ",sm=" + ArchId + ",file=" + File));
  }

  if (Error Err = executeCommands(*FatBinaryPath, CmdArgs))
    return std::move(Err);

  return *TempFileOrErr;
}

// ptxas binary
Expected<StringRef> ptxas(StringRef InputFile, const ArgList &Args,
                          StringRef Arch) {
  llvm::TimeTraceScope TimeScope("NVPTX ptxas");
  // NVPTX uses the ptxas program to process assembly files.
  Expected<std::string> PtxasPath =
      findProgram("ptxas", {CudaBinaryPath + "/bin"});
  if (!PtxasPath)
    return PtxasPath.takeError();

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  // Create a new file to write the output to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "cubin");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 16> CmdArgs;
  CmdArgs.push_back(*PtxasPath);
  CmdArgs.push_back(Triple.isArch64Bit() ? "-m64" : "-m32");
  // Pass -v to ptxas if it was passed to the driver.
  CmdArgs.push_back("--gpu-name");
  CmdArgs.push_back(Arch);
  CmdArgs.push_back("--output-file");
  CmdArgs.push_back(*TempFileOrErr);
  CmdArgs.push_back(InputFile);
  if (Error Err = executeCommands(*PtxasPath, CmdArgs))
    return std::move(Err);
  return *TempFileOrErr;
}
} // namespace nvptx

namespace amdgcn {

Expected<StringRef>
fatbinary(ArrayRef<std::tuple<StringRef, StringRef, StringRef>> InputFiles,
          const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("AMDGPU Fatbinary");

  // AMDGPU uses the clang-offload-bundler to bundle the linked images.
  Expected<std::string> OffloadBundlerPath = findProgram(
      "clang-offload-bundler", {getExecutableDir("clang-offload-bundler")});
  if (!OffloadBundlerPath)
    return OffloadBundlerPath.takeError();

  // Create a new file to write the linked device image to.
  auto TempFileOrErr = createOutputFile(ExecutableName, "hipfb");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  SmallVector<StringRef, 16> CmdArgs;
  CmdArgs.push_back(*OffloadBundlerPath);
  CmdArgs.push_back("-type=o");
  CmdArgs.push_back("-bundle-align=4096");

  if (Args.hasArg(OPT_compress))
    CmdArgs.push_back("-compress");
  if (auto *Arg = Args.getLastArg(OPT_compression_level_eq))
    CmdArgs.push_back(
        Args.MakeArgString(Twine("-compression-level=") + Arg->getValue()));

  llvm::Triple HostTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  SmallVector<StringRef> Targets = {
      Saver.save("-targets=host-" +
                 HostTriple.normalize(Triple::CanonicalForm::FOUR_IDENT))};
  for (const auto &[File, TripleRef, Arch] : InputFiles) {
    std::string NormalizedTriple =
        clang::normalizeForBundler(Triple(TripleRef), Arch);
    Targets.push_back(Saver.save("hip-" + NormalizedTriple + "-" + Arch));
  }
  CmdArgs.push_back(Saver.save(llvm::join(Targets, ",")));

#ifdef _WIN32
  CmdArgs.push_back("-input=NUL");
#else
  CmdArgs.push_back("-input=/dev/null");
#endif
  for (const auto &[File, Triple, Arch] : InputFiles)
    CmdArgs.push_back(Saver.save("-input=" + File));

  CmdArgs.push_back(Saver.save("-output=" + *TempFileOrErr));

  if (Error Err = executeCommands(*OffloadBundlerPath, CmdArgs))
    return std::move(Err);

  return *TempFileOrErr;
}
} // namespace amdgcn

namespace sycl {

/// Returns true if \p LinkerArgs is for an IGCA target, e.g. igca_30r.
static bool isIGCATarget(const ArgList &LinkerArgs) {
  return llvm::IntelGPU::parseIGCATarget(
             LinkerArgs.getLastArgValue(OPT_arch_EQ))
      .isValid();
}

/// Returns true if the specialization constants of the IGCA target described by
/// \p LinkerArgs are lowered after the post-link processing, with numeric IDs
/// which are the same for all IGCA targets, see lowerIGCASpecConstants.
static bool isIGCASpecConstLoweringDeferred(const ArgList &LinkerArgs) {
  return isIGCATarget(LinkerArgs) && !OutputSYCLBIN;
}

/// Returns true if \p LinkerArgs is for an IGCA target with Intel GPUs in
/// `--code`, which ocloc compiles ahead of time.
static bool isIGCATargetAOT(const ArgList &LinkerArgs) {
  return LinkerArgs.hasArg(OPT_code_EQ) && isIGCATarget(LinkerArgs);
}

/// Returns the target that the SYCL runtime matches a device image against:
/// the arch of \p Triple, except spir64 for spirv64 outside an IGCA target.
/// The SYCL runtime finds IGCA images by [SYCL/igca metadata], not by target.
static StringRef getSYCLRuntimeTarget(const ArgList &LinkerArgs,
                                      const llvm::Triple &Triple) {
  StringRef Arch = Triple.getArchName();
  return Arch == "spirv64" && !isIGCATarget(LinkerArgs) ? "spir64" : Arch;
}

/// Returns true if every Intel GPU in \p Devices converts bfloat16 natively.
/// Keep in sync with GPUArchsWithNBF16 in clang/lib/Driver/ToolChains/SYCL.cpp.
static bool haveNativeBF16(ArrayRef<std::string> Devices) {
  return llvm::all_of(Devices, [](StringRef Device) {
    switch (llvm::IntelGPU::parseArch(Device)) {
    case llvm::IntelGPU::GK_XE_PVC:
    case llvm::IntelGPU::GK_XE_ACM_G10:
    case llvm::IntelGPU::GK_XE_ACM_G11:
    case llvm::IntelGPU::GK_XE_ACM_G12:
    case llvm::IntelGPU::GK_XE_BMG_G21:
    case llvm::IntelGPU::GK_XE_LNL_M:
    case llvm::IntelGPU::GK_XE_PTL_H:
    case llvm::IntelGPU::GK_XE_PTL_U:
    case llvm::IntelGPU::GK_XE_WCL:
    case llvm::IntelGPU::GK_XE_CRI:
    case llvm::IntelGPU::GK_XE_NVL_S:
    case llvm::IntelGPU::GK_XE_NVL_U:
    case llvm::IntelGPU::GK_XE_NVL_P:
      return true;
    default:
      return false;
    }
  });
}

/// Returns true if the bfloat16 device library of the IGCA target described by
/// \p LinkerArgs, kept as SPIR-V, is linked into its device code instead of
/// being selected at runtime. That is the case if its device images are
/// concatenated with those of other IGCA targets, because Level Zero cannot
/// link an uber-module against the device library images. The library of an
/// IGCA target compiled ahead of time is always linked in, see linkDevice.
static bool isIGCABfloat16LibLinked(const ArgList &LinkerArgs) {
  return isIGCATarget(LinkerArgs) && !isIGCATargetAOT(LinkerArgs) &&
         NumIGCATargets > 1;
}

/// Returns true if the SYCL device image is compiled ahead of time for an Intel
/// CPU or GPU: for a SPIR AOT \p Triple, or for an IGCA target with Intel GPUs.
static bool isSPIRAOTImage(const ArgList &LinkerArgs,
                           const llvm::Triple &Triple) {
  return Triple.isSPIRAOT() || isIGCATargetAOT(LinkerArgs);
}

/// This routine is used to convert SPIR-V input files into LLVM IR files.
/// 'llvm-spirv -r' command is used for this purpose.
/// If input is not a SPIR-V file, then the original file is returned.
/// TODO: Add a check to identify SPIR-V files and exit early if the input is
/// not a SPIR-V file.
/// 'Filename' is the input file that could be a SPIR-V file.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// llvm-spirv tool.
static Expected<StringRef> convertSPIRVToIR(StringRef Filename,
                                            const ArgList &Args) {
  Expected<std::string> SPIRVToIRWrapperPath = findProgram(
      "spirv-to-ir-wrapper", {getExecutableDir("spirv-to-ir-wrapper")});
  if (!SPIRVToIRWrapperPath)
    return SPIRVToIRWrapperPath.takeError();

  // Create a new file to write the converted file to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "bc");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*SPIRVToIRWrapperPath);
  CmdArgs.push_back(Filename);
  CmdArgs.push_back("-o");
  CmdArgs.push_back(*TempFileOrErr);
  CmdArgs.push_back("--llvm-spirv-opts");
  CmdArgs.push_back("--spirv-preserve-auxdata --spirv-target-env=SPV-IR "
                    "--spirv-builtin-format=global");
  for (const Arg *A : Args.filtered(OPT_spirv_to_ir_wrapper_arg_EQ))
    CmdArgs.push_back(A->getValue());
  if (Error Err = executeCommands(*SPIRVToIRWrapperPath, CmdArgs))
    return std::move(Err);
  return *TempFileOrErr;
}

/// \brief Creates and configures PostLinkSettings for SYCL post-link
/// processing.
///
/// This function analyzes command line arguments and target triple
/// to determine the settings for the SYCL post-link phase.
///
/// \param Args The command line argument list containing SYCL-specific flags
///             and options that influence post-link behavior.
/// \param Triple The target triple specifying the target architecture
///               (e.g., NVPTX, AMDGCN, SPIR, native CPU).
///
/// \return A configured PostLinkSettings object with target-specific and
///         argument-driven settings applied.
static sycl_post_link::PostLinkSettings
getSYCLPostLinkSettings(const ArgList &Args, const llvm::Triple Triple) {
  sycl_post_link::PostLinkSettings Settings;
  // IGCA targets keep native specialization constants, also with Intel GPUs,
  // so check only the triple.
  bool SpecConstsSupported = (!Triple.isNVPTX() && !Triple.isAMDGCN() &&
                              !Triple.isSPIRAOT() && !Triple.isNativeCPU());
  if (isIGCASpecConstLoweringDeferred(Args))
    Settings.SpecConstMode = std::nullopt;
  else if (SpecConstsSupported)
    Settings.SpecConstMode = SpecConstantsPass::HandlingMode::native;
  else
    Settings.SpecConstMode = SpecConstantsPass::HandlingMode::emulation;

  // On Intel targets we don't need non-kernel functions as entry points,
  // because it only increases amount of code for device compiler to handle,
  // without any actual benefits.
  // TODO: Try to extend this feature for non-Intel GPUs.
  if (!Args.hasFlag(OPT_no_sycl_remove_unused_external_funcs,
                    OPT_sycl_remove_unused_external_funcs, false) &&
      !Args.hasArg(OPT_sycl_allow_device_image_dependencies) &&
      !Triple.isNVPTX() && !Triple.isAMDGPU())
    Settings.EmitOnlyKernelsAsEntryPoints = true;

  if (!Triple.isAMDGCN())
    Settings.EmitParamInfo = true;
  if (Triple.isNVPTX() || Triple.isAMDGCN() || Triple.isNativeCPU())
    Settings.EmitProgramMetadata = true;

  if (Args.hasArg(OPT_syclbin_EQ))
    Settings.EmitKernelNames = true;
  // Specialization constant info generation is mandatory -
  // add options unconditionally.
  Settings.EmitExportedSymbols = true;
  Settings.EmitImportedSymbols = true;

  bool SplitEsimdByDefault = Triple.isSPIROrSPIRV();
  if (Args.hasFlag(OPT_sycl_device_code_split_esimd,
                   OPT_no_sycl_device_code_split_esimd, SplitEsimdByDefault))
    Settings.ESIMDOptions.SplitESIMD = true;

  // If the code doesn't contain ESIMD intrinsics then lowering has no effect.
  // Otherwise, it is mandatory to lower ESIMD intrinsics.
  // Therefore, it is always set true.
  Settings.ESIMDOptions.LowerESIMD = true;

  bool IsAOT = Triple.isNVPTX() || Triple.isAMDGCN() || Triple.isSPIRAOT();
  if (Args.hasFlag(OPT_sycl_add_default_spec_consts_image,
                   OPT_no_sycl_add_default_spec_consts_image, false) &&
      IsAOT)
    Settings.GenerateModuleDescWithDefaultSpecConsts = true;

  Settings.SplitMode = Settings.ESIMDOptions.SplitMode = *SYCLModuleSplitMode;
  // TODO: fill AllowDeviceImageDependencies, ESIMDOptions.OptLevel and
  // ESIMDOptions.ForceDisableESIMDOpt

  Settings.SuppressUndefinedFuncWarnings =
      Settings.ESIMDOptions.SuppressUndefinedFuncWarnings =
          Args.hasArg(OPT_sycl_suppress_undefined_func_warnings);

  // With `--offload-arch` the device code is fully linked at this point, so
  // undefined symbols are errors.
  Settings.UndefinedSymbolsAreErrors =
      isIGCATarget(Args) &&
      !Args.hasArg(OPT_sycl_allow_device_image_dependencies);

  return Settings;
}

/// Add any sycl-post-link options that rely on a specific Triple in addition
/// to user supplied options.
/// NOTE: Any changes made here should be reflected in the similarly named
/// function in clang/lib/Driver/ToolChains/Clang.cpp.
static void
getTripleBasedSYCLPostLinkOpts(const ArgList &Args,
                               SmallVector<StringRef, 8> &PostLinkArgs,
                               const llvm::Triple Triple) {
  const llvm::Triple HostTriple(Args.getLastArgValue(OPT_host_triple_EQ));
  // IGCA targets keep native specialization constants, also with Intel GPUs,
  // so check only the triple.
  bool SpecConstsSupported = (!Triple.isNVPTX() && !Triple.isAMDGCN() &&
                              !Triple.isSPIRAOT() && !Triple.isNativeCPU());
  if (isIGCASpecConstLoweringDeferred(Args)) {
    // The specialization constants are lowered after the post-link
    // processing, see lowerIGCASpecConstants.
  } else if (SpecConstsSupported)
    PostLinkArgs.push_back("-spec-const=native");
  else
    PostLinkArgs.push_back("-spec-const=emulation");

  // TODO: If we ever pass -ir-output-only based on the triple,
  // make sure we don't pass -properties.
  PostLinkArgs.push_back("-properties");

  // On Intel targets we don't need non-kernel functions as entry points,
  // because it only increases amount of code for device compiler to handle,
  // without any actual benefits.
  // TODO: Try to extend this feature for non-Intel GPUs.
  if (!Args.hasFlag(OPT_no_sycl_remove_unused_external_funcs,
                    OPT_sycl_remove_unused_external_funcs, false) &&
      !Args.hasArg(OPT_sycl_allow_device_image_dependencies) &&
      !Triple.isNVPTX() && !Triple.isAMDGPU())
    PostLinkArgs.push_back("-emit-only-kernels-as-entry-points");

  if (!Triple.isAMDGCN())
    PostLinkArgs.push_back("-emit-param-info");
  // Enable program metadata
  if (Triple.isNVPTX() || Triple.isAMDGCN() || Triple.isNativeCPU())
    PostLinkArgs.push_back("-emit-program-metadata");

  bool SplitEsimdByDefault = Triple.isSPIROrSPIRV();
  bool SplitEsimd =
      Args.hasFlag(OPT_sycl_device_code_split_esimd,
                   OPT_no_sycl_device_code_split_esimd, SplitEsimdByDefault);
  if (!Args.hasArg(OPT_sycl_thin_lto))
    PostLinkArgs.push_back("-symbols");
  // Emit kernel names if we are producing SYCLBIN.
  if (Args.hasArg(OPT_syclbin_EQ))
    PostLinkArgs.push_back("-emit-kernel-names");
  // Specialization constant info generation is mandatory -
  // add options unconditionally
  PostLinkArgs.push_back("-emit-exported-symbols");
  PostLinkArgs.push_back("-emit-imported-symbols");
  if (SplitEsimd)
    PostLinkArgs.push_back("-split-esimd");
  PostLinkArgs.push_back("-lower-esimd");

  bool IsAOT = Triple.isNVPTX() || Triple.isAMDGCN() || Triple.isSPIRAOT();
  if (Args.hasFlag(OPT_sycl_add_default_spec_consts_image,
                   OPT_no_sycl_add_default_spec_consts_image, false) &&
      IsAOT)
    PostLinkArgs.push_back("-generate-device-image-default-spec-consts");

  // With `--offload-arch` the device code is fully linked at this point, so
  // undefined symbols are errors.
  if (isIGCATarget(Args) &&
      !Args.hasArg(OPT_sycl_allow_device_image_dependencies))
    PostLinkArgs.push_back("-undefined-symbols-are-errors");
}

/// Run sycl-post-link tool for SYCL offloading.
/// 'InputFiles' is the list of input LLVM IR files.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// sycl-post-link tool.
/// 'IsDevicePassedWithSyclTargetBackend' indicates whether the device
/// architecture is already specified through -Xsycl-target-backend=spir64_gen
/// "-device <arch>" format.
static Expected<std::vector<module_split::SplitModule>>
runSYCLPostLinkTool(ArrayRef<StringRef> InputFiles, const ArgList &Args,
                    bool IsDevicePassedWithSyclTargetBackend,
                    StringRef IGCASlicesFile) {
  Expected<std::string> SYCLPostLinkPath =
      findProgram("sycl-post-link", {getExecutableDir("sycl-post-link")});
  if (!SYCLPostLinkPath)
    return SYCLPostLinkPath.takeError();

  // Create a new file to write the output of sycl-post-link to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "table");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();
  std::string OutputPathWithArch = TempFileOrErr->str();

  // Enable the driver to invoke sycl-post-link with the device architecture
  // when Intel GPU targets are passed in -fsycl-targets.
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  StringRef Arch = Args.getLastArgValue(OPT_arch_EQ);

  if (Triple.getSubArch() == llvm::Triple::SPIRSubArch_gen && !Arch.empty() &&
      !IsDevicePassedWithSyclTargetBackend && Arch != "*")
    OutputPathWithArch = "intel_gpu_" + Arch.str() + "," + OutputPathWithArch;
  else if (Triple.getSubArch() == llvm::Triple::SPIRSubArch_x86_64)
    OutputPathWithArch = "spir64_x86_64," + OutputPathWithArch;

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*SYCLPostLinkPath);
  Arg *SYCLDeviceLibLoc = Args.getLastArg(OPT_sycl_device_library_location_EQ);
  if (SYCLDeviceLibLoc && !isSPIRAOTImage(Args, Triple) &&
      !isIGCABfloat16LibLinked(Args)) {
    std::string SYCLDeviceLibLocParam = SYCLDeviceLibLoc->getValue();
    std::string BF16DeviceLibLoc =
        SYCLDeviceLibLocParam + "/libsycl-native-bfloat16.bc";
    if (llvm::sys::fs::exists(BF16DeviceLibLoc)) {
      SYCLDeviceLibLocParam = "--device-lib-dir=" + SYCLDeviceLibLocParam;
      CmdArgs.push_back(Args.MakeArgString(StringRef(SYCLDeviceLibLocParam)));
    }
  }
  getTripleBasedSYCLPostLinkOpts(Args, CmdArgs, Triple);
  if (!IGCASlicesFile.empty())
    CmdArgs.push_back(Args.MakeArgString("-igca-slices=" + IGCASlicesFile));
  for (const Arg *A : Args.filtered(OPT_sycl_post_link_arg_EQ))
    CmdArgs.push_back(A->getValue());
  CmdArgs.push_back("-o");
  CmdArgs.push_back(Args.MakeArgString(OutputPathWithArch));
  for (auto &File : InputFiles)
    CmdArgs.push_back(File);
  if (Error Err = executeCommands(*SYCLPostLinkPath, CmdArgs))
    return std::move(Err);

  if (DryRun) {
    // In DryRun we need a dummy entry in order to continue the whole pipeline.
    auto ImageFileOrErr = createOutputFile(
        sys::path::filename(ExecutableName) + ".sycl.split.image", "bc");
    if (!ImageFileOrErr)
      return ImageFileOrErr.takeError();

    std::vector Modules = {module_split::SplitModule(
        *ImageFileOrErr, util::PropertySetRegistry())};
    return Modules;
  }

  return llvm::sycl_post_link::parseSplitModulesFromFile(*TempFileOrErr);
}

/// Invokes SYCLPostLink library for SYCL offloading. Specialization constant's
/// processing mode is determined depending on the Triple encoded in \p Args.
///
/// \param InputFiles the list of input LLVM IR files.
/// \param Args Encompasses all arguments for linking and wrapping device code.
///  It will be parsed to generate options required to be passed to SYCL split
///  library.
/// \param Mode The splitting mode.
/// \returns The vector of split modules.
static Expected<std::vector<module_split::SplitModule>>
runSYCLPostLinkLibrary(ArrayRef<StringRef> InputFiles, const ArgList &Args,
                       module_split::IRSplitMode SplitMode,
                       StringRef IGCASlicesFile) {
  std::vector<module_split::SplitModule> SplitModules;
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));

  sycl_post_link::PostLinkSettings Settings =
      getSYCLPostLinkSettings(Args, Triple);
  if (!IGCASlicesFile.empty()) {
    Expected<module_split::EntryPointSlices> SlicesOrErr =
        module_split::readEntryPointSlices(IGCASlicesFile);
    if (!SlicesOrErr)
      return SlicesOrErr.takeError();
    Settings.Slices = std::move(*SlicesOrErr);
  }

  if (DryRun) {
    auto OutputFileOrErr = createOutputFile(
        sys::path::filename(ExecutableName) + ".sycl.split.image", "bc");
    if (!OutputFileOrErr)
      return OutputFileOrErr.takeError();

    StringRef OutputFilePath = *OutputFileOrErr;
    auto InputFilesStr = llvm::join(InputFiles.begin(), InputFiles.end(), ",");
    errs() << formatv("sycl-post-link-library: input: {0}, output: {1}, {2}\n",
                      InputFilesStr, OutputFilePath,
                      sycl_post_link::convertSettingsToString(Settings));
    SplitModules.emplace_back(OutputFilePath, util::PropertySetRegistry());
    return SplitModules;
  }

  for (StringRef InputFile : InputFiles) {
    SMDiagnostic Err;
    LLVMContext C;
    std::unique_ptr<Module> M = parseIRFile(InputFile, Err, C);
    if (!M)
      return createStringError(inconvertibleErrorCode(), Err.getMessage());

    Expected<std::vector<module_split::SplitModule>> SplitModulesOrErr =
        sycl_post_link::performPostLinkProcessing(std::move(M), Settings);
    if (!SplitModulesOrErr)
      return SplitModulesOrErr.takeError();

    SplitModules.insert(SplitModules.end(), SplitModulesOrErr->begin(),
                        SplitModulesOrErr->end());
  }

  if (Verbose) {
    auto InputFilesStr = llvm::join(InputFiles.begin(), InputFiles.end(), ",");
    std::string OutputFilesStr;
    for (size_t I = 0, E = SplitModules.size(); I != E; ++I) {
      if (I > 0)
        OutputFilesStr += ',';

      OutputFilesStr += SplitModules[I].ModuleFilePath;
    }

    errs() << formatv(
        "sycl-post-link-library: input: {0}, output: {1}, settings: {2}\n",
        InputFilesStr, OutputFilesStr,
        sycl_post_link::convertSettingsToString(Settings));
  }

  return SplitModules;
}

/// \return the --spirv-ext option for the IGCA target \p Arch, e.g.
/// "igca_20ca": exactly the SPIR-V extensions that IGCASPIRVExtensions.def,
/// generated from igca.grammar.json, allows at that target and llvm-spirv
/// knows.
static Expected<StringRef> getIGCASPIRVExtArg(StringRef Arch) {
  // The support values of IGCASPIRVExtensions.def.
  enum Support { No, Yes, R, C, A };
  static constexpr unsigned Targets[] = {
#define IGCA_TARGET(NUMBER) NUMBER,
#include "IGCASPIRVExtensions.def"
  };
  struct Extension {
    const char *Name;
    Support Columns[std::size(Targets)];
  };
  // A row with too few values would silently fill the rest with No.
#define IGCA_SPIRV_EXT(NAME, ...)                                              \
  static_assert(std::initializer_list<Support>{__VA_ARGS__}.size() ==          \
                    std::size(Targets),                                        \
                "wrong number of IGCA targets for " #NAME);
#include "IGCASPIRVExtensions.def"
  static constexpr Extension Extensions[] = {
#define IGCA_SPIRV_EXT(NAME, ...) {#NAME, {__VA_ARGS__}},
#include "IGCASPIRVExtensions.def"
  };

  // The --spirv-ext option of every IGCA target name, built once on first use.
  // Function-local statics: initialized once, thread-safe, and outlive the
  // StringRefs stored in the translator arguments. Which names are valid is
  // decided by IntelGPU::IGCATarget, as for the driver's --offload-arch.
  static const StringMap<std::string> ExtArgs = [] {
    using IntelGPU::IGCAFeatureSet;
    // llvm-spirv rejects the extensions it does not know, so the extensions of
    // the IGCA grammar that it does not implement yet are left out.
    const StringSet<> KnownExtensions = {
#define EXT(X) #X,
#include "LLVMSPIRVExtensions.inc"
#undef EXT
    };
    StringMap<std::string> ExtArgs;
    for (size_t Column = 0; Column != std::size(Targets); ++Column) {
      for (IGCAFeatureSet FeatureSet :
           {IGCAFeatureSet::Core, IGCAFeatureSet::Compute,
            IGCAFeatureSet::ComputeExact, IGCAFeatureSet::Render,
            IGCAFeatureSet::RenderExact}) {
        const IntelGPU::IGCATarget Target(Targets[Column], FeatureSet);
        if (!Target)
          continue;
        auto IsAllowed = [&](Support S) {
          switch (S) {
          case No:
            return false;
          case Yes:
            return true;
          case R:
            return Target.isAnyRender();
          case C:
            return Target.isAnyCompute();
          case A:
            return Target.isExact();
          }
          llvm_unreachable("unknown IGCA support value");
        };
        std::string &ExtArg = ExtArgs[IntelGPU::getIGCATargetName(Target)];
        ExtArg = "-spirv-ext=-all";
        for (const Extension &Ext : Extensions)
          if (IsAllowed(Ext.Columns[Column]) &&
              KnownExtensions.contains(Ext.Name))
            (ExtArg += ",+") += Ext.Name;
      }
    }
    return ExtArgs;
  }();

  auto It = ExtArgs.find(Arch);
  if (It != ExtArgs.end())
    return StringRef(It->second);
  if (!IntelGPU::parseIGCATarget(Arch))
    return createStringError("unknown IGCA target '%s'", Arch.str().c_str());
  return createStringError("no SPIR-V extensions are known for IGCA target "
                           "'%s'",
                           Arch.str().c_str());
}

/// Add any llvm-spirv option that relies on a specific Triple in addition
/// to user supplied options.
/// NOTE: Any changes made here should be reflected in the similarly named
/// function in clang/lib/Driver/ToolChains/Clang.cpp.
static Error
getTripleBasedSPIRVTransOpts(SmallVector<StringRef, 8> &TranslatorArgs,
                             const llvm::Triple Triple, StringRef Arch) {
  bool IsCPU = Triple.isSPIR() &&
               Triple.getSubArch() == llvm::Triple::SPIRSubArch_x86_64;
  TranslatorArgs.push_back("-spirv-debug-info-version=nonsemantic-shader-200");
  // Use string literals rather than Args.MakeArgString so that this function
  // does not mutate Args and is safe to call from parallel compilation jobs.
  TranslatorArgs.push_back(
      IsCPU ? "-spirv-allow-unknown-intrinsics=llvm.genx.,llvm.fpbuiltin"
            : "-spirv-allow-unknown-intrinsics=llvm.genx.");

  // For an IGCA target, enable exactly the extensions that the IGCA
  // specification allows at that target, so that the module stays portable to
  // every device at the target. Compilations without an IGCA target, such as
  // the legacy -fsycl-targets mode, keep the default extensions below.
  if (Arch.starts_with("igca_")) {
    Expected<StringRef> ExtArg = getIGCASPIRVExtArg(Arch);
    if (!ExtArg)
      return ExtArg.takeError();
    TranslatorArgs.push_back(*ExtArg);
    return Error::success();
  }

  // Disable all the extensions by default
  static const std::string BaseExtArg =
      "-spirv-ext=-all"
      ",+SPV_EXT_shader_atomic_float_add,+SPV_EXT_shader_atomic_float_min_max"
      ",+SPV_KHR_no_integer_wrap_decoration,+SPV_KHR_float_controls"
      ",+SPV_KHR_expect_assume,+SPV_KHR_linkonce_odr"
      ",+SPV_INTEL_subgroups"
      ",+SPV_INTEL_unstructured_loop_controls"
      ",+SPV_INTEL_function_pointers,+SPV_INTEL_kernel_attributes"
      ",+SPV_INTEL_inline_assembly"
      ",+SPV_INTEL_arbitrary_precision_integers"
      ",+SPV_INTEL_float_controls2,+SPV_INTEL_vector_compute"
      ",+SPV_INTEL_variable_length_array,+SPV_INTEL_fp_fast_math_mode"
      ",+SPV_INTEL_long_composites"
      ",+SPV_INTEL_arithmetic_fence"
      ",+SPV_INTEL_global_variable_decorations"
      ",+SPV_INTEL_cache_controls"
      ",+SPV_KHR_shader_clock"
      ",+SPV_INTEL_bindless_images"
      ",+SPV_INTEL_split_barrier"
      ",+SPV_INTEL_2d_block_io"
      ",+SPV_INTEL_subgroup_matrix_multiply_accumulate"
      ",+SPV_INTEL_bfloat16_conversion"
      ",+SPV_INTEL_joint_matrix"
      ",+SPV_KHR_uniform_group_instructions"
      ",+SPV_INTEL_masked_gather_scatter"
      ",+SPV_INTEL_tensor_float32_conversion"
      ",+SPV_INTEL_optnone"
      ",+SPV_KHR_non_semantic_info"
      ",+SPV_KHR_cooperative_matrix"
      ",+SPV_EXT_shader_atomic_float16_add"
      ",+SPV_INTEL_fp_max_error"
      ",+SPV_INTEL_memory_access_aliasing"
      ",+SPV_INTEL_maximum_registers";

  // Function-local statics: initialized once, thread-safe, and outlive the
  // StringRefs stored in TranslatorArgs.
  static const std::string CRIExtArg =
      BaseExtArg + ",+SPV_KHR_bfloat16,+SPV_INTEL_16bit_atomics";
  TranslatorArgs.push_back(
      llvm::offloading::supportsBFloat16(Arch) ? CRIExtArg : BaseExtArg);
  return Error::success();
}

/// Run LLVM to SPIR-V translation.
/// Converts 'File' from LLVM bitcode to SPIR-V format using llvm-spirv tool.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// llvm-spirv tool.
static Expected<StringRef> runLLVMToSPIRVTranslation(StringRef File,
                                                     const ArgList &Args) {
  Expected<std::string> LLVMToSPIRVPath =
      findProgram("llvm-spirv", {getExecutableDir("llvm-spirv")});
  if (!LLVMToSPIRVPath)
    return LLVMToSPIRVPath.takeError();

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*LLVMToSPIRVPath);
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  StringRef Arch = Args.getLastArgValue(OPT_arch_EQ);
  if (Error Err = getTripleBasedSPIRVTransOpts(CmdArgs, Triple, Arch))
    return std::move(Err);
  // The driver resolves an Intel GPU --offload-arch to its IGCA target (e.g.
  // "igca_60r"). Pass it on so llvm-spirv can record the target architecture.
  // Keep in sync with SPIRVTranslator::ConstructJob in
  // clang/lib/Driver/ToolChains/Clang.cpp.
  constexpr StringLiteral SPIRVTranslatorIGCATargetOpt = "--spirv-igca-target=";
  constexpr StringLiteral IGCATargetPrefix = "igca_";
  std::string IGCATargetArg;
  if (Arch.starts_with(IGCATargetPrefix)) {
    IGCATargetArg = (SPIRVTranslatorIGCATargetOpt + Arch).str();
    CmdArgs.push_back(IGCATargetArg);
  }
  for (const Arg *A : Args.filtered(OPT_llvm_spirv_arg_EQ))
    CmdArgs.push_back(A->getValue());
  CmdArgs.push_back("-o");

  // Create a new file to write the translated file to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "spv");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  CmdArgs.push_back(*TempFileOrErr);
  CmdArgs.push_back(File);
  if (Error Err = executeCommands(*LLVMToSPIRVPath, CmdArgs))
    return std::move(Err);

  return *TempFileOrErr;
}

/// Adds ocloc options required for SYCL AOT compilation step to \p CmdArgs.
/// ocloc -options takes arguments in the form of '-options "-g
/// -cl-opt-disable"' where each argument is separated with spaces. split
/// function here returns a pair with everything before the separator
/// ("-options") in the first member of the pair, and everything after the
/// separator in the second part of the pair. The separator is not included in
/// any of them.
/// \p BackendOptions is a string containing backend compilation options
/// extracted from the device image (e.g. "-options -cl-opt-disable").
/// \p AOTDeviceArgs are mapped tool options supplied via --device-linker=;
/// each is an individual token appended to \p CmdArgs verbatim, preserving
/// embedded spaces.
// FIXME: This literal-substring split on "-options " is inherently fragile
// (e.g. link-opts appended after a compile-opts "-options ..." blob get
// silently absorbed into the -options value). The root issue is that
// -Xsycl-target-backend/-Xsycl-target-linker require the driver and this
// tool to parse and re-serialize ocloc's own option syntax. Consider
// deprecating and removing -Xsycl-target-backend/-Xsycl-target-linker (and
// the compile-opts=/link-opts= image encoding they feed) in favor of a
// mechanism that forwards backend/linker options as opaque tokens end to
// end, so neither the driver nor clang-linker-wrapper needs to understand
// ocloc's option grammar.
static void addOclocOptions(StringRef BackendOptions,
                            ArrayRef<std::string> AOTDeviceArgs,
                            SmallVector<StringRef, 8> &CmdArgs) {
  auto [BeforeOptions, AfterOptions] = BackendOptions.split("-options ");
  BeforeOptions.split(CmdArgs, " ", /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  // Only add if not empty, an empty arg can lead to ocloc errors.
  if (!AfterOptions.empty()) {
    CmdArgs.push_back("-options");
    CmdArgs.push_back(AfterOptions);
  }
  llvm::append_range(CmdArgs, AOTDeviceArgs);
}

/// Run AOT compilation for Intel CPU.
/// Calls opencl-aot tool to generate device code for Intel CPU backend.
/// \p InputFile is the input SPIR-V file.
/// \p Args encompasses all arguments required for linking and wrapping device
/// code.
/// \p BackendOptions is a string containing backend compilation options
/// extracted from the device image. For example, "-options -cl-opt-disable".
/// \p AOTDeviceArgs are additional individual option tokens supplied on the
/// clang-linker-wrapper command line, appended verbatim as separate argv
/// entries.
static Expected<StringRef>
runAOTCompileIntelCPU(StringRef InputFile, const ArgList &Args,
                      StringRef BackendOptions,
                      ArrayRef<std::string> AOTDeviceArgs) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  SmallVector<StringRef, 8> CmdArgs;
  Expected<std::string> OpenCLAOTPath =
      findProgram("opencl-aot", {getExecutableDir("opencl-aot")});
  if (!OpenCLAOTPath)
    return OpenCLAOTPath.takeError();

  CmdArgs.push_back(*OpenCLAOTPath);
  CmdArgs.push_back("--device=cpu");
  BackendOptions.split(CmdArgs, " ", /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  llvm::append_range(CmdArgs, AOTDeviceArgs);
  // Create a new file to write the translated file to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "out");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();
  CmdArgs.push_back("-o");
  CmdArgs.push_back(*TempFileOrErr);
  CmdArgs.push_back(InputFile);
  if (Error Err = executeCommands(*OpenCLAOTPath, CmdArgs))
    return std::move(Err);
  return *TempFileOrErr;
}

/// Define __sycl_registerlib_<unique_identifier> functions referenced by the
/// host compile to force all device code images to be linked in, which
/// may not happen for static archives with -fsycl-link.
/// \p M The module.
/// \p Targets The targets whose device images are wrapped in \p M.
static void defineRegisterLibFuncs(Module &M,
                                   ArrayRef<OffloadFile::TargetID> Targets) {
  // We need to keep track of the triple and arch because we may not use all
  // device images passed to the tool and we don't want to force unused objects
  // to be linked in. Define the symbols for every device image that can be
  // linked into one of the targets, using the same check as getDeviceInput.
  for (const auto &[Key, Names] : SYCLRegisterLibFuncMap) {
    const auto &[KeyTriple, KeyArch, KeyCode] = Key;
    if (llvm::none_of(Targets, [&](const OffloadFile::TargetID &Target) {
          return object::areTargetsCompatible({KeyTriple, KeyArch, KeyCode},
                                              Target);
        }))
      continue;
    for (const std::string &Name : Names) {
      if (M.getFunction(Name))
        continue;
      llvm::FunctionType *FTy = llvm::FunctionType::get(
          llvm::Type::getVoidTy(M.getContext()), /*isVarArg=*/false);
      auto *Fn = llvm::Function::Create(FTy, llvm::GlobalValue::WeakAnyLinkage,
                                        Name, &M);
      llvm::BasicBlock *Entry =
          llvm::BasicBlock::Create(M.getContext(), "entry", Fn);
      llvm::IRBuilder<> Builder(Entry);
      Builder.CreateRetVoid();
      if (M.getTargetTriple().supportsCOMDAT()) {
        llvm::Comdat *C = M.getOrInsertComdat(Name);
        C->setSelectionKind(llvm::Comdat::Any);
        Fn->setComdat(C);
      }
    }
  }
}

/// Run AOT compilation for Intel GPU
/// Calls ocloc tool to generate device code for Intel GPU backend.
/// \p InputFile is the input SPIR-V file.
/// \p Args encompasses all arguments required for linking and wrapping device
/// code.
/// \p BackendOptions is a string containing backend compilation options
/// extracted from the device image. For example, "-options -cl-opt-disable".
/// \p AOTDeviceArgs are additional individual option tokens supplied on the
/// clang-linker-wrapper command line, appended verbatim as separate argv
/// entries (see addOclocOptions).
static Expected<StringRef>
runAOTCompileIntelGPU(StringRef InputFile, const ArgList &Args,
                      StringRef BackendOptions,
                      ArrayRef<std::string> AOTDeviceArgs) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  StringRef Arch(Args.getLastArgValue(OPT_arch_EQ));
  SmallVector<StringRef, 8> CmdArgs;
  Expected<std::string> OclocPath = findOcloc(Args);
  if (!OclocPath)
    return OclocPath.takeError();

  CmdArgs.push_back(*OclocPath);
  // The next line prevents ocloc from modifying the image name
  CmdArgs.push_back("-output_no_suffix");
  CmdArgs.push_back("-spirv_input");
  // Compile for the Intel GPUs in --code if any, otherwise for --arch.
  // TODO: Pass the names as given once ocloc accepts "xe-" and "xe_". Until
  // then drop the prefix, e.g. "xe-mtl-u" -> "mtl-u", "xe_12.70.4" ->
  // "12.70.4".
  std::vector<std::string> CodeValues = Args.getAllArgValues(OPT_code_EQ);
  SmallVector<StringRef> Devices;
  for (StringRef Device : CodeValues) {
    if (!Device.consume_front("xe-"))
      Device.consume_front("xe_");
    Devices.push_back(Device);
  }
  std::string DeviceList =
      Devices.empty() ? Arch.str() : llvm::join(Devices, ",");
  if (!DeviceList.empty()) {
    CmdArgs.push_back("-device");
    CmdArgs.push_back(DeviceList);
  }
  // With --no-embed-virtual-arch, have ocloc drop the SPIR-V.
  if (Args.hasArg(OPT_no_embed_virtual_arch))
    CmdArgs.push_back("-exclude_ir");
  addOclocOptions(BackendOptions, AOTDeviceArgs, CmdArgs);
  // Create a new file to write the translated file to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "out");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();
  CmdArgs.push_back("-output");
  CmdArgs.push_back(*TempFileOrErr);
  CmdArgs.push_back("-file");
  CmdArgs.push_back(InputFile);
  if (Error Err = executeCommands(*OclocPath, CmdArgs))
    return std::move(Err);
  return *TempFileOrErr;
}

/// Run AOT compilation for Intel CPU/GPU.
/// \p InputFile is the input SPIR-V file.
/// \p Args encompasses all arguments required for linking and wrapping device
/// code.
/// \p BackendOptions is a string containing backend compilation options
/// extracted from the device image. For example, "-options -cl-opt-disable".
/// \p AOTDeviceArgs are mapped tool options supplied via --device-linker=.
static Expected<StringRef> runAOTCompile(StringRef InputFile,
                                         const ArgList &Args,
                                         StringRef BackendOptions,
                                         ArrayRef<std::string> AOTDeviceArgs) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  if (isIGCATargetAOT(Args))
    return runAOTCompileIntelGPU(InputFile, Args, BackendOptions,
                                 AOTDeviceArgs);
  if (Triple.isSPIRAOT()) {
    if (Triple.getSubArch() == llvm::Triple::SPIRSubArch_gen)
      return runAOTCompileIntelGPU(InputFile, Args, BackendOptions,
                                   AOTDeviceArgs);
    if (Triple.getSubArch() == llvm::Triple::SPIRSubArch_x86_64)
      return runAOTCompileIntelCPU(InputFile, Args, BackendOptions,
                                   AOTDeviceArgs);
  }
  return createStringError(inconvertibleErrorCode(),
                           "Unsupported SYCL Triple and Arch");
}

/// Compress each SYCL device image in-place when --compress is set,
/// tagging its Format as BIF_Compressed. --compress and --compression-level=
/// are the same flags HIP forwards to clang-offload-bundler;
static Error compressImages(SmallVectorImpl<offloading::SYCLImage> &Images,
                            const ArgList &Args) {
  if (!Args.hasArg(OPT_compress))
    return Error::success();

  int Level = llvm::offloading::sycl::DefaultCompressionLevel;
  if (auto *A = Args.getLastArg(OPT_compression_level_eq))
    if (StringRef(A->getValue()).getAsInteger(10, Level))
      return createStringError(
          "invalid value for --offload-compression-level=: '%s'",
          A->getValue());

  for (auto &Image : Images) {
    SmallVector<uint8_t, 0> CompressedBytes;
    Expected<bool> DidCompressOrErr = offloading::sycl::compressDeviceImage(
        ArrayRef<uint8_t>(
            reinterpret_cast<const uint8_t *>(Image.Image->getBufferStart()),
            Image.Image->getBufferSize()),
        CompressedBytes, Level, /*Threshold=*/512, Verbose);
    if (!DidCompressOrErr)
      return DidCompressOrErr.takeError();
    if (!*DidCompressOrErr)
      continue;
    Image.Image = MemoryBuffer::getMemBufferCopy(
        StringRef(reinterpret_cast<const char *>(CompressedBytes.data()),
                  CompressedBytes.size()),
        Image.Image->getBufferIdentifier());
    // Formats without magic bytes can't be detected after decompression.
    if (Image.Format != offloading::SYCLBinaryImageFormat::BIF_None)
      Image.PropertyRegistry.add(
          llvm::util::PropertySetRegistry::SYCL_MISC_PROP,
          offloading::OriginalFormatPropName,
          static_cast<uint32_t>(
              offloading::binaryImageFormatToInt8(Image.Format)));
    Image.Format = offloading::SYCLBinaryImageFormat::BIF_Compressed;
  }
  return Error::success();
}

/// Reads the post-link device images in \p SplitModules and prepares them for
/// SYCL runtime registration: dumps them if requested, assigns the runtime
/// target and compresses them if requested.
static Expected<SmallVector<offloading::SYCLImage>>
createSYCLImages(ArrayRef<module_split::SplitModule> SplitModules,
                 const ArgList &Args, bool IsEmbeddedIR,
                 const llvm::Triple &Target) {
  SmallVector<llvm::offloading::SYCLImage> Images;
  // SYCL runtime currently works for spir64 target triple and not for
  // spir64-unknown-unknown/spirv64-unknown-unknown/spirv64.
  // TODO: Fix SYCL runtime to accept other triples
  std::string EmbeddedIRTarget("llvm_");
  EmbeddedIRTarget.append(Target.getArchName());
  StringRef RegularTarget = getSYCLRuntimeTarget(Args, Target);

  for (const module_split::SplitModule &SI : SplitModules) {
    if (!OffloadImageDumpDir.empty() && !DryRun) {
      StringRef CopyFrom = SI.ModuleFilePath;
      SmallString<128> CopyTo = OffloadImageDumpDir;
      StringRef Filename = sys::path::filename(CopyFrom);
      CopyTo.append(Filename);
      std::error_code EC = sys::fs::copy_file(CopyFrom, CopyTo);
      if (EC)
        return createStringError(EC, formatv("failed to copy file. From: "
                                             "{0} to: {1}, error_code: {2}",
                                             CopyFrom, CopyTo, EC.value()));
    }

    auto MBOrDesc = MemoryBuffer::getFile(SI.ModuleFilePath);
    if (std::error_code EC = MBOrDesc.getError()) {
      if (!DryRun)
        return createFileError(SI.ModuleFilePath, EC);
      MBOrDesc = MemoryBuffer::getMemBuffer("", SI.ModuleFilePath);
    }

    StringRef ImageTarget =
        IsEmbeddedIR ? StringRef(EmbeddedIRTarget) : StringRef(RegularTarget);
    Images.emplace_back(std::move(*MBOrDesc), SI.Properties, SI.Symbols,
                        ImageTarget, SI.CompileOptions, SI.LinkOptions);
  }

  if (Error E = compressImages(Images, Args))
    return std::move(E);
  return std::move(Images);
}

/// Wraps the device images of \p SplitModules, built for the device target
/// triple \p Target, in one LLVM IR module as constant data. If
/// \p IsEmbeddedIR is true, the images are LLVM IR to be compiled at runtime.
/// \p Args provides the global options, such as image compression and the
/// host triple. \p RegisterLibTargets are the targets whose device images are
/// wrapped; if empty, the target is taken from \p Args.
///
/// \returns A path to the LLVM Module that contains wrapped images.
Expected<StringRef> wrapSYCLBinariesFromFile(
    ArrayRef<module_split::SplitModule> SplitModules, const ArgList &Args,
    bool IsEmbeddedIR, const llvm::Triple &Target,
    ArrayRef<OffloadFile::TargetID> RegisterLibTargets = {}) {
  auto OutputFileOrErr = createOutputFile(
      sys::path::filename(ExecutableName) + ".sycl.image.wrapper", "bc");
  if (!OutputFileOrErr)
    return OutputFileOrErr.takeError();

  StringRef OutputFilePath = *OutputFileOrErr;
  if (Verbose || DryRun) {
    std::string InputFiles;
    SmallString<0> Msg;
    for (size_t I = 0, E = SplitModules.size(); I != E; ++I) {
      const module_split::SplitModule &SM = SplitModules[I];
      Msg.append(formatv(" input: {0}, compile-opts: {1}, link-opts: {2}",
                         SM.ModuleFilePath, SM.CompileOptions, SM.LinkOptions)
                     .sstr<128>());
      if (I + 1 < E)
        Msg.append(",");
    }

    errs() << formatv(" offload-wrapper: output: {0}, {1}\n", OutputFilePath,
                      Msg);
    if (DryRun)
      return OutputFilePath;
  }

  Expected<SmallVector<offloading::SYCLImage>> ImagesOrErr =
      createSYCLImages(SplitModules, Args, IsEmbeddedIR, Target);
  if (!ImagesOrErr)
    return ImagesOrErr.takeError();
  SmallVector<offloading::SYCLImage> &Images = *ImagesOrErr;

  LLVMContext C;
  Module M("offload.wrapper.object", C);
  M.setTargetTriple(Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple())));

  if (RegisterLibTargets.empty()) {
    // getLinkerArgs passes an empty arch for device images with no arch
    // specified, but we need it to be "generic" for the areTargetsCompatible
    // call.
    StringRef Arch = Args.getLastArgValue(OPT_arch_EQ);
    std::string Code = llvm::join(Args.getAllArgValues(OPT_code_EQ), ",");
    defineRegisterLibFuncs(
        M, OffloadFile::TargetID(Args.getLastArgValue(OPT_triple_EQ),
                                 Arch.empty() ? "generic" : Arch, Code));
  } else {
    defineRegisterLibFuncs(M, RegisterLibTargets);
  }

  if (Error E = offloading::wrapSYCLBinaries(M, Images,
                                             offloading::SYCLWrappingOptions()))
    return E;

  if (Args.hasArg(OPT_print_wrapped_module))
    errs() << "Wrapped Module\n" << M;

  // TODO: Once "clang tool->runCompile" migration is finished we need to remove
  // this scope and use community flow.
  int FD = -1;
  if (std::error_code EC = sys::fs::openFileForWrite(OutputFilePath, FD))
    return errorCodeToError(EC);

  raw_fd_ostream OS(FD, true);
  WriteBitcodeToFile(M, OS);
  return OutputFilePath;
}

/// Run clang tool for SYCL offloading.
/// 'InputFile' is the wrapped input file.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// clang tool.
static Expected<StringRef> runCompile(StringRef &InputFile,
                                      const ArgList &Args) {
  // Create a new file to write the output of clang to.
  auto OutputFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "o");
  if (!OutputFileOrErr)
    return OutputFileOrErr.takeError();

  Expected<std::string> ClangPath =
      findProgram("clang", {getExecutableDir("clang")});
  if (!ClangPath)
    return ClangPath.takeError();

  const llvm::Triple HostTriple(Args.getLastArgValue(OPT_host_triple_EQ));

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*ClangPath);

  const std::string TargetStr = "--target=" + HostTriple.getTriple();
  CmdArgs.push_back(TargetStr);
  for (StringRef Arg : Args.getAllArgValues(OPT_sycl_host_compiler_arg_EQ))
    CmdArgs.push_back(Args.MakeArgString(Arg));

  // Checking for '-shared' linker option
  if (Args.hasArg(OPT_shared)) {
    if (!HostTriple.isOSWindows())
      CmdArgs.push_back("-fPIC");
  }
  CmdArgs.push_back("-c");
  CmdArgs.push_back("-o");
  CmdArgs.push_back(*OutputFileOrErr);
  CmdArgs.push_back(InputFile);
  if (Error Err = executeCommands(*ClangPath, CmdArgs))
    return std::move(Err);
  return *OutputFileOrErr;
}

/// Write an OffloadBinary containing the serialized SYCLBIN resulting from
/// \p ModuleDescs to the ExecutableName file with the .syclbin extension.
static Expected<StringRef>
packageSYCLBIN(SYCLBIN::BundleState State,
               const ArrayRef<SYCLBIN::SYCLBINModuleDesc> Modules) {
  SYCLBIN::SYCLBINDesc SYCLBIND{State, Modules};
  size_t SYCLBINByteSize = 0;
  if (Error E = SYCLBIND.getSYCLBINByteSize().moveInto(SYCLBINByteSize))
    return std::move(E);

  SmallString<0> SYCLBINImage;
  SYCLBINImage.reserve(SYCLBINByteSize);
  raw_svector_ostream SYCLBINImageOS{SYCLBINImage};
  if (Error E = SYCLBIN::write(SYCLBIND, SYCLBINImageOS))
    return std::move(E);

  OffloadingImage Image{};
  Image.TheImageKind = IMG_SYCLBIN;
  Image.TheOffloadKind = OFK_SYCL;
  Image.Image = MemoryBuffer::getMemBuffer(SYCLBINImage, /*BufferName=*/"",
                                           /*RequiresNullTerminator=*/false);

  std::unique_ptr<MemoryBuffer> Binary = MemoryBuffer::getMemBufferCopy(
      OffloadBinary::write(Image), Image.Image->getBufferIdentifier());

  auto OutFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "syclbin");
  if (!OutFileOrErr)
    return OutFileOrErr.takeError();

  Expected<std::unique_ptr<FileOutputBuffer>> OutputOrErr =
      FileOutputBuffer::create(*OutFileOrErr, Binary->getBufferSize());
  if (!OutputOrErr)
    return OutputOrErr.takeError();
  std::unique_ptr<FileOutputBuffer> Output = std::move(*OutputOrErr);
  llvm::copy(Binary->getBuffer(), Output->getBufferStart());
  if (Error E = Output->commit())
    return std::move(E);

  return *OutFileOrErr;
}

Error copyFileToFinalExecutable(StringRef File, const ArgList &Args) {
  if (Verbose || DryRun) {
    llvm::Triple Triple(Args.getLastArgValue(OPT_host_triple_EQ,
                                             sys::getDefaultTargetTriple()));
    StringRef CopyCommand = Triple.isOSWindows() ? "copy" : "cp";
    llvm::errs() << "\"" << CopyCommand << "\" " << File << " "
                 << ExecutableName << "\n";
  }
  // TODO: check if copy can be replaced by rename.
  if (std::error_code EC = sys::fs::copy_file(File, ExecutableName))
    return createFileError(ExecutableName, EC);
  return Error::success();
}

Error mergeSYCLBIN(ArrayRef<StringRef> Files, const ArgList &Args) {
  // Fast path for the general case where there's only one file. In this case we
  // do not need to parse it and can instead simply copy it.
  if (Files.size() == 1) {
    if (Error Err = copyFileToFinalExecutable(Files[0], Args))
      reportError(std::move(Err));
    return Error::success();
  }
  // TODO: Merge SYCLBIN files here and write to ExecutableName output.
  // Use the first file as the base and modify.
  assert(Files.size() == 1);
  return Error::success();
}

/// A target to link the device code from SYCLBIN input files for, as given by
/// --syclbin-link-target=<triple>[=<arch>].
struct SYCLBINLinkTarget {
  llvm::Triple TheTriple;
  StringRef Arch;
};

/// Parses the --syclbin-link-target=<triple>[=<arch>] options in \p Args. The
/// value is split at the first '=', since an architecture name cannot contain
/// one.
static Expected<SmallVector<SYCLBINLinkTarget>>
getSYCLBINLinkTargets(const ArgList &Args) {
  SmallVector<SYCLBINLinkTarget> Targets;
  for (const opt::Arg *A : Args.filtered(OPT_syclbin_link_target_EQ)) {
    auto [TripleStr, Arch] = StringRef(A->getValue()).split('=');
    if (TripleStr.empty())
      return createStringError("invalid SYCLBIN link target '%s', expected "
                               "'<triple>[=<arch>]'",
                               A->getValue());
    Targets.push_back({llvm::Triple(TripleStr), Arch});
  }
  return Targets;
}

/// Returns the property \p PropName of the property set \p SetName in
/// \p Registry, or nullptr if there is no such property.
static const llvm::util::PropertyValue *
getSYCLBINProperty(const llvm::util::PropertySetRegistry &Registry,
                   StringRef SetName, StringRef PropName) {
  auto SetIt = Registry.getPropSets().find(SetName);
  if (SetIt == Registry.end())
    return nullptr;
  auto PropIt = SetIt->second.find(PropName);
  if (PropIt == SetIt->second.end())
    return nullptr;
  return &PropIt->second;
}

/// The symbols that the SYCLBIN files being linked import from and export to
/// other device images, as recorded in the "SYCL/imported symbols" and
/// "SYCL/exported symbols" property sets of their abstract modules.
struct SYCLBINSymbols {
  StringSet<> Imported;
  StringSet<> Exported;
};

/// Adds the names of the properties in the property set \p SetName of
/// \p Registry to \p Names.
static void
addSYCLBINPropertyNames(const llvm::util::PropertySetRegistry &Registry,
                        StringRef SetName, StringSet<> &Names) {
  auto SetIt = Registry.getPropSets().find(SetName);
  if (SetIt == Registry.end())
    return;
  for (const auto &Prop : SetIt->second)
    Names.insert(Prop.first);
}

/// Replaces the SYCLBIN files in \p Binaries, extracted from the input file
/// \p FileName, with the IR modules they contain, so that they can be linked
/// like any other device input. Each IR module is linked for each of the
/// \p Targets with the same architecture as the target the IR module was
/// compiled for, and \p CoveredTargets records the targets that received
/// device code. If \p Targets is empty, the IR modules are linked for the
/// target they were compiled for. The symbols imported and exported by the
/// SYCLBIN files are added to \p Symbols.
static Error unpackSYCLBINFiles(StringRef FileName,
                                ArrayRef<SYCLBINLinkTarget> Targets,
                                BitVector &CoveredTargets,
                                SYCLBINSymbols &Symbols,
                                SmallVectorImpl<OffloadFile> &Binaries) {
  if (llvm::none_of(Binaries, [](const OffloadFile &Binary) {
        return Binary.getBinary()->getImageKind() == IMG_SYCLBIN;
      }))
    return Error::success();

  LinkingSYCLBINFiles = true;
  if (!OutputSYCLBIN || SYCLBINState != SYCLBIN::BundleState::Executable)
    return createStringError("SYCLBIN file '%s' can only be linked into a "
                             "SYCLBIN file in executable state",
                             FileName.str().c_str());

  auto AddDeviceInput = [&](const llvm::Triple &TheTriple, StringRef Arch,
                            ImageKind Kind, StringRef Image) -> Error {
    OffloadingImage TheImage{};
    TheImage.TheImageKind = Kind;
    TheImage.TheOffloadKind = OFK_SYCL;
    TheImage.StringData["triple"] = TheTriple.str();
    TheImage.StringData["arch"] = Arch;
    TheImage.Image =
        MemoryBuffer::getMemBuffer(Image, /*BufferName=*/"",
                                   /*RequiresNullTerminator=*/false);
    std::unique_ptr<MemoryBuffer> Buffer = MemoryBuffer::getMemBufferCopy(
        OffloadBinary::write(TheImage), FileName);
    auto BinariesOrErr = OffloadBinary::create(*Buffer);
    if (!BinariesOrErr)
      return BinariesOrErr.takeError();
    assert(BinariesOrErr->size() == 1 && "Expected a single offload binary");
    Binaries.emplace_back(std::move(BinariesOrErr->front()));
    return Error::success();
  };

  SmallVector<OffloadFile> SYCLBINFiles;
  for (OffloadFile &Binary : Binaries)
    if (Binary.getBinary()->getImageKind() == IMG_SYCLBIN)
      SYCLBINFiles.emplace_back(std::move(Binary));
  llvm::erase_if(Binaries,
                 [](const OffloadFile &Binary) { return !Binary.getBinary(); });

  for (const OffloadFile &File : SYCLBINFiles) {
    auto SYCLBINOrErr =
        SYCLBIN::read(MemoryBufferRef(File.getBinary()->getImage(), FileName));
    if (!SYCLBINOrErr)
      return createFileError(FileName, SYCLBINOrErr.takeError());
    const SYCLBIN &TheSYCLBIN = **SYCLBINOrErr;

    const llvm::util::PropertyValue *State = getSYCLBINProperty(
        *TheSYCLBIN.GlobalMetadata,
        llvm::util::PropertySetRegistry::SYCLBIN_GLOBAL_METADATA, "state");
    if (!State || State->getType() != llvm::util::PropertyValue::UINT32)
      return createStringError("SYCLBIN file '%s' does not specify its state",
                               FileName.str().c_str());
    if (State->asUint32() ==
        static_cast<uint32_t>(SYCLBIN::BundleState::Executable))
      return createStringError("SYCLBIN file '%s' is in executable state; "
                               "only SYCLBIN files in input or object state "
                               "can be linked",
                               FileName.str().c_str());

    for (const SYCLBIN::AbstractModule &AM : TheSYCLBIN.AbstractModules) {
      if (!AM.NativeDeviceCodeImages.empty())
        return createStringError(
            "SYCLBIN file '%s' contains native device code images, which "
            "cannot be linked",
            FileName.str().c_str());

      addSYCLBINPropertyNames(
          *AM.Metadata, llvm::util::PropertySetRegistry::SYCL_IMPORTED_SYMBOLS,
          Symbols.Imported);
      addSYCLBINPropertyNames(
          *AM.Metadata, llvm::util::PropertySetRegistry::SYCL_EXPORTED_SYMBOLS,
          Symbols.Exported);

      for (const SYCLBIN::IRModule &IRM : AM.IRModules) {
        const llvm::util::PropertyValue *TargetProp = getSYCLBINProperty(
            *IRM.Metadata,
            llvm::util::PropertySetRegistry::SYCLBIN_IR_MODULE_METADATA,
            "target");
        if (!TargetProp ||
            TargetProp->getType() != llvm::util::PropertyValue::BYTE_ARRAY)
          return createStringError(
              "SYCLBIN file '%s' contains an IR module without a target",
              FileName.str().c_str());
        llvm::Triple IRMTriple(
            StringRef(reinterpret_cast<const char *>(TargetProp->asByteArray()),
                      TargetProp->getByteArraySize()));

        ImageKind Kind;
        switch (identify_magic(IRM.RawIRBytes)) {
        case file_magic::spirv_object:
          Kind = IMG_SPIRV;
          break;
        case file_magic::bitcode:
          Kind = IMG_Bitcode;
          break;
        default:
          return createStringError(
              "SYCLBIN file '%s' contains an IR module of unknown type",
              FileName.str().c_str());
        }

        if (Targets.empty()) {
          if (Error Err =
                  AddDeviceInput(IRMTriple, /*Arch=*/"", Kind, IRM.RawIRBytes))
            return Err;
          continue;
        }
        for (const auto &[I, Target] : llvm::enumerate(Targets)) {
          if (Target.TheTriple.getArch() != IRMTriple.getArch())
            continue;
          if (Error Err = AddDeviceInput(Target.TheTriple, Target.Arch, Kind,
                                         IRM.RawIRBytes))
            return Err;
          CoveredTargets.set(I);
        }
      }
    }
  }
  return Error::success();
}

/// Linking SYCLBIN files results in a SYCLBIN file in executable state, which
/// cannot be linked with other device code at runtime. Diagnose any symbol,
/// such as a SYCL_EXTERNAL function, that is imported by one of the SYCLBIN
/// files being linked but exported by none of them. This mirrors how the SYCL
/// runtime resolves imports when linking SYCLBIN files with sycl::link.
static Error checkForUndefinedSYCLBINSymbols(const SYCLBINSymbols &Symbols) {
  SmallVector<StringRef> UndefinedSymbols;
  for (const auto &Imported : Symbols.Imported) {
    StringRef Name = Imported.getKey();
    if (!Symbols.Exported.contains(Name))
      UndefinedSymbols.push_back(Name);
  }
  if (UndefinedSymbols.empty())
    return Error::success();

  // StringSet iteration order is unspecified, so sort for stable output.
  llvm::sort(UndefinedSymbols);
  std::string Msg;
  raw_string_ostream OS(Msg);
  OS << "undefined SYCL_EXTERNAL function"
     << (UndefinedSymbols.size() > 1 ? "s " : " ");
  llvm::interleaveComma(UndefinedSymbols, OS, [&](StringRef Name) {
    OS << "'" << llvm::demangle(Name) << "'";
  });
  OS << " in the SYCLBIN files being linked";
  return createStringError(Msg);
}

// Run wrapping library and clang
static Expected<StringRef>
runWrapperAndCompile(ArrayRef<module_split::SplitModule> SplitModules,
                     const ArgList &Args, bool IsEmbeddedIR = false) {
  StringRef Target = Args.getLastArgValue(OPT_triple_EQ);
  if (Target.empty())
    return createStringError(
        inconvertibleErrorCode(),
        "can't wrap SYCL image. -triple argument is missing.");
  auto OutputFile = sycl::wrapSYCLBinariesFromFile(
      SplitModules, Args, IsEmbeddedIR, llvm::Triple(Target));
  if (!OutputFile)
    return OutputFile.takeError();
  // call to clang
  auto OutputFileOrErr = sycl::runCompile(*OutputFile, Args);
  if (!OutputFileOrErr)
    return OutputFileOrErr.takeError();
  return *OutputFileOrErr;
}

/// Link all SYCL device input files into one before adding device library
/// files. Device linking is performed using llvm-link tool.
/// 'InputFiles' is the list of all LLVM IR device input files.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// llvm-link tool.
static Expected<StringRef> linkDeviceInputFiles(ArrayRef<StringRef> InputFiles,
                                                const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("SYCL LinkDeviceInputFiles");

  const char *LinkerExecutable = "llvm-link";

  Expected<std::string> Linker =
      findProgram(LinkerExecutable, {getExecutableDir(LinkerExecutable)});
  if (!Linker)
    return Linker.takeError();

  // Create a new file to write the linked device file to.
  auto OutFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "bc");
  if (!OutFileOrErr)
    return OutFileOrErr.takeError();

  // Build the command line.
  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*Linker);
  // Fill linker command line arguments.
  CmdArgs.push_back("--suppress-warnings");
  // Add input files.
  for (auto &File : InputFiles) {
    auto IRFile = sycl::convertSPIRVToIR(File, Args);
    if (!IRFile)
      return IRFile.takeError();
    CmdArgs.push_back(*IRFile);
  }
  // Specify output file.
  CmdArgs.push_back("-o");
  CmdArgs.push_back(*OutFileOrErr);
  // Execute the linker command.
  if (Error Err = executeCommands(*Linker, CmdArgs))
    return std::move(Err);
  return *OutFileOrErr;
}

/// Link all device library files and input file into one LLVM IR file. This
/// linking is performed using llvm-link tool.
/// 'InputFiles' is the list of all LLVM IR device input files.
/// 'Args' encompasses all arguments required for linking and wrapping device
/// code and will be parsed to generate options required to be passed into the
/// llvm-link tool.
static Expected<StringRef>
linkDeviceLibFiles(SmallVectorImpl<StringRef> &InputFiles,
                   const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("LinkDeviceLibraryFiles");

  const char *LinkerExecutable = "llvm-link";

  Expected<std::string> Linker =
      findProgram(LinkerExecutable, {getExecutableDir(LinkerExecutable)});
  if (!Linker)
    return Linker.takeError();

  // Create a new file to write the linked device file to.
  auto OutFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "bc");
  if (!OutFileOrErr)
    return OutFileOrErr.takeError();

  // Build the command line.
  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*Linker);
  // Fill linker command line arguments.
  CmdArgs.push_back("--only-needed");
  CmdArgs.push_back("--suppress-warnings");
  // Add input files.
  for (auto &File : InputFiles)
    CmdArgs.push_back(File);
  // Specify output file.
  CmdArgs.push_back("-o");
  CmdArgs.push_back(*OutFileOrErr);
  // Execute the linker command.
  if (Error Err = executeCommands(*Linker, CmdArgs))
    return std::move(Err);
  return *OutFileOrErr;
}

/// Default SYCL device libraries of the SPIR/SPIR-V \p Triple device image.
/// \p OclocDevices is the value of an ocloc "-device" option given for it.
static SmallVector<StringRef, 16>
getDefaultSYCLDeviceLibNames(const llvm::Triple &Triple, const ArgList &Args,
                             StringRef OclocDevices) {
  using namespace llvm::offloading;
  assert(Triple.isSPIROrSPIRV() && "caller must only resolve default device "
                                   "libs for SPIR/SPIR-V targets");
  bool IsGen = Triple.getSubArch() == llvm::Triple::SPIRSubArch_gen;
  // Device named by -fsycl-targets=intel_gpu_<device>, if any. Old offloading
  // model bundle triples carry it as a 4th component, not as the arch.
  StringRef GenDevice = Args.getLastArgValue(OPT_arch_EQ);
  // TODO: Old-model objects for different devices (e.g. pvc and skl) share
  // one link group, so only the first object's device is seen here. Link one
  // image per device instead. See
  // https://github.com/intel/llvm/issues/24160.
  if (GenDevice.empty())
    GenDevice = Triple.getEnvironmentName();

  SYCLSPIRDeviceLibOptions LibOpts;
  LibOpts.OffloadLib = !Args.hasArg(OPT_sycl_no_offloadlib);
  LibOpts.InstrumentDeviceCode =
      !Args.hasArg(OPT_sycl_no_instrument_device_code);
  LibOpts.IsWindowsMSVC = Args.hasArg(OPT_sycl_is_windows_msvc_env);
  // Every device this image is compiled for must support bfloat16 natively.
  if (IsGen && !OclocDevices.empty()) {
    SmallVector<StringRef, 4> Devices;
    OclocDevices.split(Devices, ',');
    LibOpts.NativeBFloat16 =
        llvm::all_of(Devices, isSYCLOclocDeviceWithNativeBF16) &&
        (GenDevice.empty() || isSYCLGenDeviceWithNativeBF16(GenDevice));
  } else if (IsGen) {
    LibOpts.NativeBFloat16 = isSYCLGenDeviceWithNativeBF16(GenDevice);
  }
  SmallVector<StringRef, 16> Libs;
  llvm::append_range(Libs, getSYCLSPIRDeviceLibs(Triple, LibOpts));

  // Device sanitizer libraries are not provided on Windows.
  if (!LibOpts.IsWindowsMSVC) {
    SYCLSanitizerAOTFamily Family = SYCLSanitizerAOTFamily::JIT;
    if (Triple.getSubArch() == llvm::Triple::SPIRSubArch_x86_64)
      Family = SYCLSanitizerAOTFamily::AOT_CPU;
    else if (IsGen)
      Family = GenDevice.empty()
                   ? getSYCLSanitizerAOTFamilyForOclocDevices(OclocDevices)
                   : getSYCLSanitizerAOTFamilyForGenDevice(GenDevice);
    StringRef SanitizerLib = getSYCLDeviceSanitizerLib(
        Args.getLastArgValue(OPT_sycl_device_sanitizer_EQ), Family);
    if (!SanitizerLib.empty())
      Libs.push_back(SanitizerLib);
  }

  // As in the driver, the compiler-rt builtins are for spirv64 only.
  if (LibOpts.OffloadLib && Triple.isArch64Bit())
    Libs.push_back("libc.bc");
  if (LibOpts.OffloadLib && Triple.getArch() == llvm::Triple::spirv64)
    Libs.push_back("libclang_rt.builtins.bc");

  return Libs;
}

/// Locate the default SYCL device libraries of the SPIR/SPIR-V \p Triple
/// device image. They are linked at compile time with the new offloading
/// model, so the driver does not pass them via --bitcode-library=; device code
/// compiled with the old offloading model still needs them.
static SmallVector<std::string, 16>
findDefaultSYCLDeviceLibs(const llvm::Triple &Triple, const ArgList &Args,
                          StringRef OclocDevices) {
  StringRef Locations[] = {
      Args.getLastArgValue(OPT_sycl_device_library_location_EQ),
      Args.getLastArgValue(OPT_sycl_libc_dir_EQ),
      Args.getLastArgValue(OPT_sycl_compiler_rt_dir_EQ)};
  SmallVector<std::string, 16> Found;
  SmallVector<StringRef, 4> Missing;
  for (StringRef LibName :
       getDefaultSYCLDeviceLibNames(Triple, Args, OclocDevices)) {
    bool IsFound = false;
    for (StringRef Location : Locations) {
      if (Location.empty())
        continue;
      SmallString<128> LibPath(Location);
      llvm::sys::path::append(LibPath, LibName);
      if ((IsFound = llvm::sys::fs::exists(LibPath))) {
        Found.emplace_back(LibPath.str());
        break;
      }
    }
    // The builtins only exist if compiler-rt was built for spirv64.
    if (!IsFound && LibName != "libclang_rt.builtins.bc")
      Missing.push_back(LibName);
  }
  if (!Missing.empty())
    WithColor::warning(errs(), LinkerExecutable)
        << "SYCL device libraries not found for " << Triple.str() << ": "
        << llvm::join(Missing, ", ")
        << "; device code may have undefined functions\n";
  return Found;
}

/// Link all SYCL device input files into a single LLVM IR file, then link
/// with device library files specified via --bitcode-library option.
///
/// SPIR/SPIRV device libraries are linked at compile time using
/// -mlink-builtin-bitcode. This function now primarily handles device library
/// linking for non-SPIR targets (NVPTX, AMD) at link time, and the bfloat16
/// library for an IGCA target with Intel GPUs, whose GPUs are known only here.
///
/// The legacy -sycl-device-libraries option (fat objects) has been removed.
/// Use --bitcode-library=<triple>=<path> for device libraries instead.
///
/// \param InputFiles List of LLVM IR device input files to link
/// \param Args Command line arguments for linking and wrapping device code
/// \param DefaultDeviceLibs Default device libraries to link in addition
/// \return Path to the final linked device file
static Expected<StringRef> linkDevice(ArrayRef<StringRef> InputFiles,
                                      const ArgList &Args,
                                      ArrayRef<std::string> DefaultDeviceLibs) {
  // Non-RDC callers process one user module at a time. Only skip the user
  // module link; device-library resolution below is needed in both modes.
  assert((!Args.hasArg(OPT_no_sycl_rdc) || InputFiles.size() == 1) &&
         "no-RDC linkDevice expects a single user module");
  auto LinkedFile = Args.hasArg(OPT_no_sycl_rdc)
                        ? Expected<StringRef>(InputFiles.front())
                        : sycl::linkDeviceInputFiles(InputFiles, Args);
  if (!LinkedFile)
    return LinkedFile.takeError();

  // Gather device library files from --bitcode-library option.
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  SmallVector<std::string, 16> DeviceLibFiles;

  // Collect bitcode libraries from --bitcode-library option
  for (StringRef Library : Args.getAllArgValues(OPT_bitcode_library_EQ)) {
    auto [LibraryTriple, LibraryPath] = Library.split('=');
    // Match on arch/vendor/OS only: the device triple embedded in the
    // compiled offload image may carry AMDGPU subarch information (e.g.
    // amdgpu9.00-amd-amdhsa) that the driver-provided --bitcode-library
    // triple (e.g. amdgcn-amd-amdhsa) does not.
    llvm::Triple LibTriple(LibraryTriple);
    if (LibTriple.getArch() != Triple.getArch() ||
        LibTriple.getVendor() != Triple.getVendor() ||
        LibTriple.getOS() != Triple.getOS())
      continue;

    if (!llvm::sys::fs::exists(LibraryPath))
      return createStringError(inconvertibleErrorCode(),
                               "The specified device library " + LibraryPath +
                                   " does not exist.");

    DeviceLibFiles.emplace_back(LibraryPath.str());
  }

  llvm::append_range(DeviceLibFiles, DefaultDeviceLibs);

  // ocloc compiles an IGCA target with Intel GPUs, so link the bfloat16
  // library now, native only if every GPU supports it. For SPIR-V images the
  // SYCL runtime picks one instead.
  if (isIGCATargetAOT(Args)) {
    SmallString<128> BF16Lib(
        Args.getLastArgValue(OPT_sycl_device_library_location_EQ));
    sys::path::append(BF16Lib, haveNativeBF16(Args.getAllArgValues(OPT_code_EQ))
                                   ? "libsycl-native-bfloat16.bc"
                                   : "libsycl-fallback-bfloat16.bc");
    if (sys::fs::exists(BF16Lib))
      DeviceLibFiles.emplace_back(BF16Lib.str());
  }

  // The bfloat16 device library of some IGCA targets kept as SPIR-V is linked
  // in here too, see isIGCABfloat16LibLinked. The fallback library is used
  // because the Intel GPUs are not known.
  // TODO: Use the native library if all the Intel GPUs which support the IGCA
  // target support it.
  if (isIGCABfloat16LibLinked(Args)) {
    SmallString<128> BF16Lib(
        Args.getLastArgValue(OPT_sycl_device_library_location_EQ));
    sys::path::append(BF16Lib, "libsycl-fallback-bfloat16.bc");
    if (sys::fs::exists(BF16Lib))
      DeviceLibFiles.emplace_back(BF16Lib.str());
  }

  // No device library files provided, second device linking step not required.
  if (DeviceLibFiles.empty())
    return *LinkedFile;

  SmallVector<StringRef, 16> InputFilesVec;
  InputFilesVec.reserve(DeviceLibFiles.size() + 1 /*LinkedFile*/);
  InputFilesVec.emplace_back(*LinkedFile);
  for (auto &File : DeviceLibFiles)
    InputFilesVec.emplace_back(File);
  // Second llvm-link step to incorporate device libraries
  auto DeviceLinkedFile = sycl::linkDeviceLibFiles(InputFilesVec, Args);
  if (!DeviceLinkedFile)
    return DeviceLinkedFile.takeError();

  return *DeviceLinkedFile;
}

static bool isStaticArchiveFile(const StringRef Filename) {
  if (!llvm::sys::path::has_extension(Filename))
    // Any file with no extension should not be considered an Archive.
    return false;
  llvm::file_magic Magic;
  llvm::identify_magic(Filename, Magic);
  // Only archive files are to be considered.
  // TODO: .lib check to be added
  return (Magic == llvm::file_magic::archive);
}

static Expected<StringRef> listSection(StringRef Filename,
                                       const ArgList &Args) {
  Expected<std::string> OffloadBundlerPath = findProgram(
      "clang-offload-bundler", {getExecutableDir("clang-offload-bundler")});
  if (!OffloadBundlerPath)
    return OffloadBundlerPath.takeError();
  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*OffloadBundlerPath);
  bool IsArchive = isStaticArchiveFile(Filename);
  CmdArgs.push_back(IsArchive ? "-type=aoo" : "-type=o");
  CmdArgs.push_back(Saver.save("-input=" + Filename));
  CmdArgs.push_back("-list");
  auto Output = createOutputFile("bundled-targets", "list");
  if (!Output)
    return Output.takeError();
  SmallVector<std::optional<StringRef>> Redirects{std::nullopt, *Output,
                                                  std::nullopt};
  int ErrCode = llvm::sys::ExecuteAndWait(*OffloadBundlerPath, CmdArgs,
                                          std::nullopt, Redirects);
  if (ErrCode != 0)
    return createStringError(inconvertibleErrorCode(),
                             "Failed to list targets");
  return *Output;
}

// This routine is used to run the clang-offload-bundler tool and unbundle
// device inputs that have been created with an older compiler where the
// device object is bundled into a host object.
static Expected<StringRef> unbundle(StringRef Filename, const ArgList &Args,
                                    llvm::Triple Triple) {
  Expected<std::string> OffloadBundlerPath = findProgram(
      "clang-offload-bundler", {getExecutableDir("clang-offload-bundler")});
  if (!OffloadBundlerPath)
    return OffloadBundlerPath.takeError();

  // Create a new file to write the unbundled file to.
  auto TempFileOrErr =
      createOutputFile(sys::path::filename(ExecutableName), "ir");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  SmallVector<StringRef, 8> CmdArgs;
  CmdArgs.push_back(*OffloadBundlerPath);
  bool IsArchive = isStaticArchiveFile(Filename);
  CmdArgs.push_back(IsArchive ? "-type=aoo" : "-type=o");
  auto *Target = Args.MakeArgString(Twine("-targets=sycl-") + Triple.str());
  CmdArgs.push_back(Target);
  CmdArgs.push_back(Saver.save("-input=" + Filename));
  CmdArgs.push_back(Saver.save("-output=" + *TempFileOrErr));
  CmdArgs.push_back("-unbundle");
  CmdArgs.push_back("-allow-missing-bundles");
  if (Error Err = executeCommands(*OffloadBundlerPath, CmdArgs))
    return std::move(Err);
  return *TempFileOrErr;
}

Error extractBundledObjects(StringRef Filename, const ArgList &Args,
                            SmallVector<OffloadFile> &Binaries) {
  auto List = listSection(Filename, Args);
  if (!List)
    return List.takeError();
  SmallVector<StringRef> TriplesInFile;
  llvm::ErrorOr<std::unique_ptr<MemoryBuffer>> TripleList =
      llvm::MemoryBuffer::getFileOrSTDIN(*List, /*isText=*/true);
  if (std::error_code EC = TripleList.getError())
    return createFileError(*List, EC);
  (*TripleList)
      ->getBuffer()
      .split(TriplesInFile, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef TripleStr : TriplesInFile) {
    StringRef SYCLPrefix = "sycl-";
    if (!TripleStr.starts_with(SYCLPrefix))
      continue;
    llvm::Triple Triple(TripleStr.substr(SYCLPrefix.size()));
    auto UnbundledFile = unbundle(Filename, Args, Triple);
    if (!UnbundledFile)
      return UnbundledFile.takeError();
    if (*UnbundledFile == Filename)
      continue;

    SmallVector<StringRef> ObjectFilePaths;
    if (sycl::isStaticArchiveFile(Filename)) {
      llvm::ErrorOr<std::unique_ptr<MemoryBuffer>> ObjList =
          llvm::MemoryBuffer::getFileOrSTDIN(*UnbundledFile, /*isText=*/true);
      if (std::error_code EC = ObjList.getError())
        return createFileError(*UnbundledFile, EC);
      // Create a copy of the list we can reference even after we close
      // the file.
      StringRef UnbundledArchiveList =
          Args.MakeArgString((*ObjList)->getBuffer());
      UnbundledArchiveList.split(ObjectFilePaths, '\n', /*MaxSplit=*/-1,
                                 /*KeepEmpty=*/false);
    } else {
      ObjectFilePaths.push_back(*UnbundledFile);
    }
    for (StringRef ObjectFilePath : ObjectFilePaths) {
      llvm::file_magic Magic;
      llvm::identify_magic(ObjectFilePath, Magic);
      if (Magic == file_magic::spirv_object)
        return createStringError(
            "SPIR-V fat objects must be generated with --offload-new-driver");
      const auto *Arg = Args.MakeArgString(
          "sycl-" +
          (Triple.isSPIROrSPIRV() ? Triple.str() + "-" : Triple.str()) + "=" +
          ObjectFilePath);
      if (Error Err = addInputBitcodeLibrary(Arg, Binaries))
        return Err;
    }
  }
  return Error::success();
}

/// Bundles a compiled SYCL device module into a target-specific fat binary.
///
/// \param ClangOutput  Path to the compiled device object.
/// \param LinkerArgs   Linker arguments forwarded to the bundling tools.
/// \param Triple       Target triple used to select the bundling path.
/// \param Arch         Target architecture (e.g. \c sm_80, \c gfx906).
/// \returns Path to the produced fat binary, or an error.
Expected<StringRef> bundleDeviceModule(StringRef ClangOutput,
                                       const ArgList &LinkerArgs,
                                       const llvm::Triple &Triple,
                                       StringRef Arch) {
  if (Triple.isNVPTX()) {
    auto VirtualArch = StringRef(clang::OffloadArchToVirtualArchString(
        clang::StringToOffloadArch(Arch)));
    auto PtxasOutputOrErr = nvptx::ptxas(ClangOutput, LinkerArgs, Arch);
    if (!PtxasOutputOrErr)
      return PtxasOutputOrErr.takeError();
    SmallVector<std::pair<StringRef, StringRef>, 4> BundlerInputFiles;
    BundlerInputFiles.emplace_back(ClangOutput, VirtualArch);
    BundlerInputFiles.emplace_back(*PtxasOutputOrErr, Arch);
    return nvptx::fatbinary(BundlerInputFiles, LinkerArgs);
  }

  if (Triple.isAMDGCN()) {
    SmallVector<std::tuple<StringRef, StringRef, StringRef>, 4>
        BundlerInputFiles;
    BundlerInputFiles.emplace_back(ClangOutput, Triple.getTriple(), Arch);
    return amdgcn::fatbinary(BundlerInputFiles, LinkerArgs);
  }

  llvm_unreachable("bundleDeviceModule called for non-NVPTX/AMDGCN triple");
}

} // namespace sycl

namespace generic {
Expected<StringRef> clang(ArrayRef<StringRef> InputFiles, const ArgList &Args,
                          uint16_t ActiveOffloadKindMask) {
  llvm::TimeTraceScope TimeScope("Clang");
  // Use `clang` to invoke the appropriate device tools.
  Expected<std::string> ClangPath =
      findProgram("clang", {getExecutableDir("clang")});
  if (!ClangPath)
    return ClangPath.takeError();

  llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  llvm::Triple HostTriple(Args.getLastArgValue(OPT_host_triple_EQ));

  StringRef Arch = Args.getLastArgValue(OPT_arch_EQ);
  // Create a new file to write the linked device image to. Assume that the
  // input filename already has the device and architecture.
  std::string OutputFileBase =
      "." + Triple.getArchName().str() + "." + Arch.str();
  // Two device links can have the same architecture, e.g. igca_30r for
  // xe-mtl-u and for xe-mtl-h, so add the real devices to the output name.
  std::vector<std::string> Devices = Args.getAllArgValues(OPT_code_EQ);
  for (const std::string &Device : Devices)
    OutputFileBase += "." + Device;
  auto TempFileOrErr = createOutputFile(ExecutableName + OutputFileBase, "img");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 16> CmdArgs{
      *ClangPath,
      "--no-default-config",
      "-o",
      *TempFileOrErr,
      // Without -dumpdir, Clang will place auxiliary output files in the
      // temporary directory of TempFileOrErr, where they will not easily be
      // found by the user and might eventually be automatically removed.  Tell
      // Clang to instead place them alongside the final executable.
      "-dumpdir",
      Args.MakeArgString(ExecutableName + OutputFileBase + ".img."),
      Args.MakeArgString(
          "--target=" +
          (Triple.isNativeCPU() ? HostTriple : Triple).getTriple()),
  };

  if (!Arch.empty())
    Triple.isAMDGPU() ? CmdArgs.push_back(Args.MakeArgString("-mcpu=" + Arch))
                      : CmdArgs.push_back(Args.MakeArgString("-march=" + Arch));

  // Forward all of the `--offload-opt` and `-mllvm` options to the device.
  for (auto &Arg : Args.filtered(OPT_offload_opt_eq_minus, OPT_mllvm))
    CmdArgs.append(
        {"-Xlinker",
         Args.MakeArgString("--plugin-opt=" + StringRef(Arg->getValue()))});

  if (!Triple.isNVPTX() && !Triple.isSPIRV() && !Triple.isNativeCPU())
    CmdArgs.push_back("-Wl,--no-undefined");

  if ((ActiveOffloadKindMask & OFK_SYCL) && Triple.isNVPTX())
    CmdArgs.push_back("-S");

  if ((ActiveOffloadKindMask & OFK_SYCL) && Triple.isNativeCPU()) {
    CmdArgs.push_back("-Wno-override-module");
    CmdArgs.push_back("-mllvm");
    CmdArgs.push_back("-sycl-native-cpu-backend");
    CmdArgs.push_back("-c");
  }
  for (StringRef InputFile : InputFiles)
    CmdArgs.push_back(InputFile);

  // If this is CPU offloading we copy the input libraries.
  if (!Triple.isGPU() && !Triple.isNativeCPU()) {
    CmdArgs.push_back("-Wl,-Bsymbolic");
    CmdArgs.push_back("-shared");
    ArgStringList LinkerArgs;
    for (const opt::Arg *Arg :
         Args.filtered(OPT_INPUT, OPT_library, OPT_library_path, OPT_rpath,
                       OPT_whole_archive, OPT_no_whole_archive)) {
      // Sometimes needed libraries are passed by name, such as when using
      // sanitizers. We need to check the file magic for any libraries.
      if (Arg->getOption().matches(OPT_INPUT)) {
        if (!sys::fs::exists(Arg->getValue()) ||
            sys::fs::is_directory(Arg->getValue()))
          continue;

        file_magic Magic;
        if (auto EC = identify_magic(Arg->getValue(), Magic))
          return createStringError("Failed to open %s", Arg->getValue());
        if (Magic != file_magic::archive &&
            Magic != file_magic::elf_shared_object)
          continue;
      }
      if (Arg->getOption().matches(OPT_whole_archive))
        LinkerArgs.push_back(Args.MakeArgString("-Wl,--whole-archive"));
      else if (Arg->getOption().matches(OPT_no_whole_archive))
        LinkerArgs.push_back(Args.MakeArgString("-Wl,--no-whole-archive"));
      else
        Arg->render(Args, LinkerArgs);
    }
    llvm::append_range(CmdArgs, LinkerArgs);
  }

  // Pass on -mllvm options to the linker invocation.
  for (const opt::Arg *Arg : Args.filtered(OPT_mllvm))
    CmdArgs.append({"-Xlinker", Args.MakeArgString(
                                    "-mllvm=" + StringRef(Arg->getValue()))});

  if (SaveTemps && linkerSupportsLTO(Args))
    CmdArgs.push_back("-Wl,--save-temps");

  if (Args.hasArg(OPT_embed_bitcode)) {
    // SPIR-V does not use the LTO linker path, it links bitcode via llvm-link.
    if (Triple.isSPIRV())
      CmdArgs.push_back("-emit-llvm");
    else
      CmdArgs.push_back("-Wl,--lto-emit-llvm");
  }

  for (StringRef Arg : Args.getAllArgValues(OPT_linker_arg_EQ))
    CmdArgs.append({"-Xlinker", Args.MakeArgString(Arg)});
  for (StringRef Arg : Args.getAllArgValues(OPT_compiler_arg_EQ))
    CmdArgs.push_back(Args.MakeArgString(Arg));

  for (StringRef Arg : Args.getAllArgValues(OPT_builtin_bitcode_EQ)) {
    if (llvm::Triple(Arg.split('=').first) == Triple)
      CmdArgs.append({"-Xclang", "-mlink-builtin-bitcode", "-Xclang",
                      Args.MakeArgString(Arg.split('=').second)});
  }

  // link NativeCPU utils lib if needed
  if (Triple.isNativeCPU()) {
    if (auto *A = Args.getLastArg(OPT_sycl_device_library_location_EQ)) {
      std::string NativeCPUUtilsLib = "";

      SmallVector<std::string, 8> LibraryPaths;
      for (const auto &Path : A->getValues()) {
        SmallString<128> LPath(Path);
        if (llvm::sys::fs::exists(LPath)) {
          LibraryPaths.emplace_back(LPath);
        }
      }

      for (auto &LPath : LibraryPaths) {
        // Call llvm-link without --only-needed to link to the nativecpu_utils
        // lib
        const char LibNativeCPUUtilsName[] = "libsycl-nativecpu_utils.bc";
        SmallString<128> LibNativeCPUUtilsPath(LPath);
        llvm::sys::path::append(LibNativeCPUUtilsPath, LibNativeCPUUtilsName);
        if (llvm::sys::fs::exists(LibNativeCPUUtilsPath)) {
          NativeCPUUtilsLib = LibNativeCPUUtilsPath.str();
          break;
        }
      }

      if (NativeCPUUtilsLib != "") {
        CmdArgs.append({"-Xclang", "-mlink-bitcode-file", "-Xclang",
                        Args.MakeArgString(NativeCPUUtilsLib)});
      }
    }
  }

  // The OpenMPOpt pass can introduce new calls and is expensive, we do
  // not want this when running CodeGen through clang.
  if (Args.hasArg(OPT_clang_backend) || Args.hasArg(OPT_builtin_bitcode_EQ))
    CmdArgs.append({"-mllvm", "-openmp-opt-disable"});

  // We cannot generate temporary assembly files to satisfy `--save-temps`
  // through the LTO pipeline. Launch a separate clang job to emit the file.
  sys::ProcessInfo AsmProc;
  if (SaveTemps && Triple.isAMDGPU()) {
    SmallVector<StringRef, 16> AsmArgs(CmdArgs);
    llvm::erase(AsmArgs, "-Wl,--save-temps");
    AsmArgs.append({"-Xlinker", "--lto-emit-asm"});
    if (Error Err = executeCommands(*ClangPath, AsmArgs, &AsmProc))
      return std::move(Err);
  }

  Error Err = executeCommands(*ClangPath, CmdArgs);
  if (SaveTemps && Triple.isAMDGPU() && !DryRun) {
    if (sys::Wait(AsmProc, std::nullopt).ReturnCode && !Err)
      Err = createStringError("'%s' failed",
                              sys::path::filename(*ClangPath).str().c_str());
  }
  if (Err)
    return std::move(Err);

  return *TempFileOrErr;
}
} // namespace generic

// This part is located here because it uses a functionality from the
// generic::clang
namespace sycl {

/// For NVPTX, AMDGCN, NativeCPU invokes clang backend.
/// For spir[v]{32,64} performs SPIRV translation (JIT case) + possible AOT
/// compilation (Intel CPU/GPU).
Expected<StringRef>
invokeBackendForSYCLDevice(StringRef InputFile, const ArgList &Args,
                           StringRef SYCLBackendOptions,
                           ArrayRef<std::string> AOTDeviceArgs) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  switch (Triple.getArch()) {
  case Triple::nvptx:
  case Triple::nvptx64:
  case Triple::amdgpu:
  case Triple::native_cpu:
    return generic::clang({InputFile}, Args,
                          /*ActiveOffloadKindMask*/ OFK_SYCL);
  case Triple::spirv32:
  case Triple::spirv64:
  case Triple::spir:
  case Triple::spir64: {
    if (Triple.getSubArch() != llvm::Triple::NoSubArch &&
        Triple.getSubArch() != llvm::Triple::SPIRSubArch_gen &&
        Triple.getSubArch() != llvm::Triple::SPIRSubArch_x86_64)
      return createStringError(formatv(
          "SYCL device compilation is not supported for the target: {0}",
          Triple.str()));
    Expected<StringRef> SPVFile =
        sycl::runLLVMToSPIRVTranslation(InputFile, Args);
    if (!SPVFile)
      return SPVFile.takeError();
    // TODO(NOM6): Add AOT support for other targets
    bool NeedAOTCompile = sycl::isSPIRAOTImage(Args, Triple);
    Expected<StringRef> AOTFile =
        (NeedAOTCompile)
            ? sycl::runAOTCompile(*SPVFile, Args, SYCLBackendOptions,
                                  AOTDeviceArgs)
            : *SPVFile;
    if (!AOTFile)
      return AOTFile.takeError();
    return NeedAOTCompile ? *AOTFile : *SPVFile;
  }
  default:
    if (Triple.getArchName().empty())
      return createStringError(
          "can't compile a SYCL device code. target is unknown");

    return createStringError(formatv(
        "SYCL compilation for {0} is not supported", Triple.getArchName()));
  }
}

Expected<StringRef>
compileDeviceAndBundle(StringRef ModuleFilePath, const ArgList &LinkerArgs,
                       const llvm::Triple &Triple,
                       StringRef AdditionalCompileOptions,
                       ArrayRef<std::string> AOTDeviceArgs) {
  Expected<StringRef> OutputOrErr = invokeBackendForSYCLDevice(
      ModuleFilePath, LinkerArgs, AdditionalCompileOptions, AOTDeviceArgs);
  if (!OutputOrErr)
    return OutputOrErr.takeError();

  if (Triple.isNVPTX() || Triple.isAMDGCN()) {
    StringRef Arch = LinkerArgs.getLastArgValue(OPT_arch_EQ);
    if (Arch.empty())
      Arch = "native";

    return sycl::bundleDeviceModule(*OutputOrErr, LinkerArgs, Triple, Arch);
  }

  return OutputOrErr;
}

/// Lowers the specialization constants of the device image \p Image of an IGCA
/// target to native ones with the numeric IDs in \p SpecConstantIDs, and adds
/// their properties to the image. The IDs are the same for all IGCA targets,
/// so that the sub-modules of an uber-module agree on them.
static Error
lowerIGCASpecConstants(module_split::SplitModule &Image,
                       const SpecConstantIDRangeMapTy &SpecConstantIDs) {
  // The device images don't exist in a dry run.
  if (DryRun)
    return Error::success();

  LLVMContext Context;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = parseIRFile(Image.ModuleFilePath, Err, Context);
  if (!M)
    return createStringError("failed to load module '" + Image.ModuleFilePath +
                             "': " + Err.getMessage());
  if (!checkModuleContainsSpecConsts(*M))
    return Error::success();

  sycl_post_link::lowerNativeSpecConstantsWithIDs(*M, SpecConstantIDs,
                                                  Image.Properties);

  Expected<StringRef> OutputFileOrErr = createOutputFile(
      sys::path::stem(Image.ModuleFilePath) + ".specconst", "bc");
  if (!OutputFileOrErr)
    return OutputFileOrErr.takeError();
  std::error_code EC;
  raw_fd_ostream OS(*OutputFileOrErr, EC, sys::fs::OF_None);
  if (EC)
    return createFileError(*OutputFileOrErr, EC);
  WriteBitcodeToFile(*M, OS);
  Image.ModuleFilePath = *OutputFileOrErr;
  return Error::success();
}

/// Function runs SYCL offloading processing for the linked module.
/// Processing consists of steps:
/// * Invoke sycl-post-link (module split, spec-const lowering, esimd lowering).
/// * For an IGCA target, lower the specialization constants with the numeric
///   IDs in \p IGCASpecConstantIDs, see lowerIGCASpecConstants.
/// * Handle -fsycl-embed-ir case (early wrap + compile + transfer output to the
///   given \p WrappedOutputCallback).
/// * Handle NativeCPU case (early transfer output to
///   the given \p WrappedOutputCallback).
/// * Set Compile/Link options to the output Modules.
/// * Invokes device backend compilation + bundling.
///
/// \p Triple, \p BackendOptions and \p IsDevicePassedWithSyclTargetBackend
/// are derived from \p CompileLinkOptions/\p AOTDeviceArgs once per triple by
/// the caller (they are identical across every module for a given triple),
/// rather than being recomputed here on each call.
///
/// \p IGCASlicesFile, if not empty, holds the slices of the entry points of
/// IGCA targets, which sycl-post-link puts into different device images.
///
/// \returns The list of the processed Modules.
Expected<std::vector<module_split::SplitModule>> postLinkProcessModule(
    StringRef ModuleFilePath, const ArgList &LinkerArgs,
    const llvm::Triple &Triple,
    const std::pair<std::string, std::string> &CompileLinkOptions,
    ArrayRef<std::string> AOTDeviceArgs, StringRef BackendOptions,
    bool IsDevicePassedWithSyclTargetBackend,
    function_ref<void(StringRef)> WrappedOutputCallback,
    StringRef IGCASlicesFile,
    const SpecConstantIDRangeMapTy *IGCASpecConstantIDs) {
  SmallVector<StringRef> InputFilesSYCL = {ModuleFilePath};
  Expected<std::vector<module_split::SplitModule>> SplitModulesOrErr =
      UseSYCLPostLinkTool
          ? sycl::runSYCLPostLinkTool(InputFilesSYCL, LinkerArgs,
                                      IsDevicePassedWithSyclTargetBackend,
                                      IGCASlicesFile)
          : sycl::runSYCLPostLinkLibrary(InputFilesSYCL, LinkerArgs,
                                         *SYCLModuleSplitMode, IGCASlicesFile);
  if (!SplitModulesOrErr)
    return SplitModulesOrErr.takeError();

  std::vector<module_split::SplitModule> &SplitModules = *SplitModulesOrErr;
  // Mark the device images compiled for an IGCA target, so that the SYCL RT
  // can distinguish them from regular images. Doing it here covers every
  // consumer of the split modules: the wrapped images, --emit-fatbin-only and
  // --syclbin.
  if (clang::StringToOffloadArch(LinkerArgs.getLastArgValue(OPT_arch_EQ))
          .isIntelGPUVirtualArch())
    for (module_split::SplitModule &M : SplitModules)
      M.Properties.add(llvm::util::PropertySetRegistry::SYCL_IGCA_METADATA,
                       "isIgcaModule", static_cast<uint32_t>(1));
  if ((Triple.isNVPTX() || Triple.isAMDGCN()) &&
      LinkerArgs.hasArg(OPT_sycl_embed_ir)) {
    // When compiling for Nvidia/AMD devices and the user requested the
    // IR to be embedded in the application (via option), run the output
    // of sycl-post-link (filetable referencing LLVM Bitcode + symbols)
    // through the offload wrapper and link the resulting object to the
    // application.
    Expected<StringRef> OutputFile = sycl::runWrapperAndCompile(
        SplitModules, LinkerArgs, /* IsEmbeddedIR */ true);
    if (!OutputFile)
      return OutputFile.takeError();

    WrappedOutputCallback(*OutputFile);
  }

  // TODO: Take into account Arch values considered as JIT: "native",
  // "spir64", "spir", "spirv32" and "spirv64" for SPIR and SPIR-V targets.
  // For now we only consider NoSubArch target as JIT.
  // TODO: We allow non-SPIR targets through this path, this logic matches what
  // we do for the old offload model, it is somewhat strange but at least one
  // test relies on this behavior: kernel-bundle-merge-options.cpp on NVPTX.
  bool IsJIT = Triple.getSubArch() == llvm::Triple::NoSubArch &&
               !isIGCATargetAOT(LinkerArgs);
  if (IsJIT)
    std::for_each(SplitModules.begin(), SplitModules.end(),
                  [&CompileLinkOptions](module_split::SplitModule &M) {
                    M.CompileOptions = CompileLinkOptions.first;
                    M.LinkOptions = CompileLinkOptions.second;
                  });

  const bool LowerIGCASpecConsts = isIGCASpecConstLoweringDeferred(LinkerArgs);
  if (LowerIGCASpecConsts && !IGCASpecConstantIDs)
    return createStringError(
        "no numeric IDs are assigned to the specialization constants of the "
        "IGCA target '" +
        LinkerArgs.getLastArgValue(OPT_arch_EQ) + "'");

  SmallVector<StringRef> Outputs(SplitModules.size());
  auto CompileModule = [&](size_t I) -> Error {
    if (LowerIGCASpecConsts)
      if (Error Err =
              lowerIGCASpecConstants(SplitModules[I], *IGCASpecConstantIDs))
        return Err;

    Expected<StringRef> OutputOrErr =
        compileDeviceAndBundle(SplitModules[I].ModuleFilePath, LinkerArgs,
                               Triple, BackendOptions, AOTDeviceArgs);
    if (!OutputOrErr)
      return OutputOrErr.takeError();

    Outputs[I] = *OutputOrErr;
    SplitModules[I].ModuleFilePath = *OutputOrErr;
    return Error::success();
  };

  // Split modules are independent, so for SPIR/SPIR-V targets compile them in
  // parallel. The number of jobs is controlled by --wrapper-jobs. Other
  // targets go through generic::clang, which synthesizes strings in the
  // shared LinkerArgs via MakeArgString and is therefore not thread safe, so
  // they are compiled serially.
  if (Triple.isSPIROrSPIRV()) {
    if (Error Err = parallelForEachError(
            llvm::seq<size_t>(0, SplitModules.size()), CompileModule))
      return std::move(Err);
  } else {
    for (size_t I = 0, E = SplitModules.size(); I != E; ++I)
      if (Error Err = CompileModule(I))
        return std::move(Err);
  }

  if (Triple.isNativeCPU()) {
    // Add to WrappedOutput directly rather than combining this with
    // the usual pipeline because WrappedOutput holds references and
    // SplitModules[I].ModuleFilePath will go out of scope too soon.
    for (StringRef Output : Outputs)
      WrappedOutputCallback(Output);
  }

  return std::move(SplitModules);
}

/// The device code of one IGCA target.
struct IGCATarget {
  std::string Arch;
  /// The Intel GPUs to compile the target for ahead of time, joined with
  /// commas. It is empty if the target is kept as SPIR-V.
  std::string Code;
  llvm::Triple Triple;
  /// The device inputs of the target.
  ArrayRef<OffloadFile> Input;
  std::pair<std::string, std::string> CompileLinkOptions;
  std::vector<std::string> AOTDeviceArgs;
  bool EmitOnlyKernelsAsEntryPoints = false;
  /// The linked modules of the target and the entry points defined by each of
  /// them.
  std::vector<StringRef> LinkedModules;
  std::vector<std::vector<std::string>> EntryPoints;
  /// The specialization constants used in the linked modules, mapped to the
  /// number of numeric IDs they take.
  StringMap<unsigned> SpecConstantIDCounts;
};

/// A vertical slice of the device code: the entry points which are defined by
/// exactly the same IGCA targets.
struct IGCASlice {
  /// Indices of the IGCA targets defining the entry points, in increasing
  /// order.
  SmallVector<size_t> Targets;
  std::vector<StringRef> EntryPoints;
  /// For every IGCA target in Targets, the device images which define the
  /// entry points of the slice.
  std::vector<std::vector<module_split::SplitModule>> Images;
};

/// The vertical slices of the device code of all IGCA targets.
struct IGCASlices {
  std::vector<IGCASlice> Slices;
  /// Maps each entry point to the index of its slice.
  module_split::EntryPointSlices SliceOf;
  /// For every IGCA target, the device images which define no entry points,
  /// e.g. the fallback and native bfloat16 device libraries.
  std::vector<std::vector<module_split::SplitModule>> ImagesWithoutEntryPoints;
};

/// The entry points defined by a linked module of an IGCA target.
struct IGCAEntryPoints {
  std::vector<std::string> Names;
  /// The specialization constants used in the module, mapped to the number of
  /// numeric IDs they take, see
  /// SpecConstantsPass::collectNativeSpecConstantIDCounts.
  StringMap<unsigned> SpecConstantIDCounts;
};

/// Collects the entry points defined by the module in \p File and the
/// specialization constants it uses.
static Expected<IGCAEntryPoints>
collectEntryPoints(StringRef File, bool EmitOnlyKernelsAsEntryPoints) {
  // The linked modules don't exist in a dry run, so nothing is known about
  // their entry points.
  if (DryRun)
    return IGCAEntryPoints();

  // Only the function declarations are needed to find the entry points, so
  // the bodies are loaded only if needed.
  LLVMContext Context;
  SMDiagnostic Err;
  std::unique_ptr<Module> M = getLazyIRFileModule(File, Err, Context);
  if (!M)
    return createStringError("failed to load module '" + File +
                             "': " + Err.getMessage());

  // The uses of specialization constants are in the function bodies.
  if (checkModuleContainsSpecConsts(*M))
    if (Error Err = M->materializeAll())
      return std::move(Err);

  IGCAEntryPoints EntryPoints;
  for (const Function &F : *M)
    if (module_split::isEntryPoint(F, EmitOnlyKernelsAsEntryPoints))
      EntryPoints.Names.push_back(F.getName().str());
  SpecConstantsPass::collectNativeSpecConstantIDCounts(
      *M, EntryPoints.SpecConstantIDCounts);
  return EntryPoints;
}

/// Adds the specialization constants in \p From to \p Into, which map them to
/// the number of numeric IDs they take. A specialization constant must take
/// the same number of IDs everywhere.
static Error mergeSpecConstantIDCounts(StringMap<unsigned> &Into,
                                       const StringMap<unsigned> &From) {
  for (const auto &[SymID, Count] : From) {
    auto [It, Inserted] = Into.try_emplace(SymID, Count);
    if (!Inserted && It->second != Count)
      return createStringError("the specialization constant '" + SymID +
                               "' takes " + Twine(Count) + " and " +
                               Twine(It->second) +
                               " numeric IDs in different device images");
  }
  return Error::success();
}

/// Organizes the entry points of all IGCA targets in \p Targets into vertical
/// slices, such that every IGCA target of a slice defines all the entry points
/// of the slice. There is exactly one slice when all the IGCA targets define
/// the same entry points. The images of the slices are assigned by
/// assignIGCASliceImages.
static IGCASlices computeIGCASlices(ArrayRef<IGCATarget> Targets) {
  IGCASlices Result;
  Result.ImagesWithoutEntryPoints.resize(Targets.size());

  // The entry points are unknown in a dry run, so all the device code forms a
  // single slice.
  if (DryRun) {
    IGCASlice &Slice = Result.Slices.emplace_back();
    Slice.Targets = llvm::to_vector(llvm::seq<size_t>(0, Targets.size()));
    Slice.Images.resize(Targets.size());
    return Result;
  }

  // Find the IGCA targets which define each entry point. The targets are
  // visited in order, so the indices are sorted.
  StringMap<SmallVector<size_t>> DefiningTargets;
  for (auto [I, Target] : llvm::enumerate(Targets))
    for (const std::vector<std::string> &EntryPoints : Target.EntryPoints)
      for (const std::string &Name : EntryPoints) {
        SmallVector<size_t> &Indices = DefiningTargets[Name];
        if (Indices.empty() || Indices.back() != I)
          Indices.push_back(I);
      }

  // Sort the entry points by the IGCA targets which define them, then scan
  // them: a new slice begins whenever the targets change.
  SmallVector<std::pair<ArrayRef<size_t>, StringRef>> Entries;
  for (const auto &Entry : DefiningTargets)
    Entries.emplace_back(Entry.second, Entry.first());
  llvm::sort(Entries);

  for (auto [Indices, Name] : Entries) {
    if (Result.Slices.empty() ||
        ArrayRef(Result.Slices.back().Targets) != Indices)
      Result.Slices.push_back({SmallVector<size_t>(Indices), {}, {}});
    Result.Slices.back().EntryPoints.push_back(Name);
    Result.SliceOf[Name] = Result.Slices.size() - 1;
  }
  for (IGCASlice &Slice : Result.Slices)
    Slice.Images.resize(Slice.Targets.size());
  return Result;
}

/// Assigns the device images \p Images of the IGCA target \p TargetIndex to
/// the slices in \p Slices which their entry points belong to. sycl-post-link
/// puts the entry points of different slices into different images. The
/// images are visited in order, so the images of every slice are in the same
/// order for all of its IGCA targets.
static Error
assignIGCASliceImages(std::vector<module_split::SplitModule> Images,
                      size_t TargetIndex, IGCASlices &Slices) {
  for (module_split::SplitModule &Image : Images) {
    // The entry points are unknown in a dry run, so there is a single slice.
    size_t SliceIndex = 0;
    if (!DryRun) {
      // An image without entry points belongs to no slice, see
      // addIGCASliceOfImagesWithoutEntryPoints.
      if (Image.Symbols.empty()) {
        Slices.ImagesWithoutEntryPoints[TargetIndex].push_back(
            std::move(Image));
        continue;
      }
      StringRef Symbol = StringRef(Image.Symbols).split('\n').first;
      auto It = Slices.SliceOf.find(Symbol);
      if (It == Slices.SliceOf.end())
        return createStringError("entry point '" + Symbol +
                                 "' of an IGCA target belongs to no slice");
      SliceIndex = It->second;
    }

    IGCASlice &Slice = Slices.Slices[SliceIndex];
    auto Position = llvm::find(Slice.Targets, TargetIndex);
    assert(Position != Slice.Targets.end() &&
           "the IGCA target does not define the entry points of the slice");
    Slice.Images[Position - Slice.Targets.begin()].push_back(std::move(Image));
  }
  return Error::success();
}

/// Adds a slice to \p Slices for the device images which define no entry
/// points. The slice holds the IGCA targets with such images, and their images
/// at the same position are combined into an uber-module.
static void addIGCASliceOfImagesWithoutEntryPoints(IGCASlices &Slices) {
  IGCASlice Slice;
  for (auto [I, Images] : llvm::enumerate(Slices.ImagesWithoutEntryPoints)) {
    if (Images.empty())
      continue;
    Slice.Targets.push_back(I);
    Slice.Images.push_back(std::move(Images));
  }
  if (!Slice.Targets.empty())
    Slices.Slices.push_back(std::move(Slice));
}

/// Returns true if \p A and \p B hold the same property sets with the same
/// properties, regardless of their order.
static bool haveSameProperties(const util::PropertySetRegistry &A,
                               const util::PropertySetRegistry &B) {
  const util::PropertySetRegistry::MapTy &SetsA = A.getPropSets();
  const util::PropertySetRegistry::MapTy &SetsB = B.getPropSets();
  if (SetsA.size() != SetsB.size())
    return false;
  for (const auto &[SetName, SetA] : SetsA) {
    auto SetBIt = SetsB.find(SetName);
    if (SetBIt == SetsB.end() || SetA.size() != SetBIt->second.size())
      return false;
    for (const auto &[Key, Value] : SetA) {
      auto ValueBIt = SetBIt->second.find(Key);
      if (ValueBIt == SetBIt->second.end() || ValueBIt->second != Value)
        return false;
    }
  }
  return true;
}

/// Gives \p UberModule, which concatenates the device images at position \p I
/// of the IGCA targets of \p Slice, the properties of the images, folded with
/// sycl_post_link::foldPerTargetProperties: a property that every image has
/// with the same value keeps its set, because the runtime reads it from there,
/// and the other properties go into the property sets of the IGCA target of
/// their image. Level Zero selects the sub-module for the device, so the
/// uber-module has no compile or link options of its own. The image of the
/// first IGCA target is \p UberModule itself.
///
/// IGCA targets with the same arch but different Intel GPUs share the property
/// sets, so their images must have the same properties.
static Error setIGCAUberModuleMetadata(ArrayRef<IGCATarget> Targets,
                                       IGCASlice &Slice, size_t I,
                                       module_split::SplitModule &UberModule) {
  // The first image of every arch, with the properties of its IGCA target.
  SmallVector<sycl_post_link::PerTargetPropertySets> PropsPerTarget;
  for (auto [Position, TargetIndex] : llvm::enumerate(Slice.Targets)) {
    module_split::SplitModule &Image =
        Position == 0 ? UberModule : Slice.Images[Position][I];
    StringRef Arch = Targets[TargetIndex].Arch;
    auto *It = llvm::find_if(PropsPerTarget,
                             [&](const auto &P) { return P.Target == Arch; });
    if (It == PropsPerTarget.end())
      PropsPerTarget.push_back({Arch, &Image.Properties});
    else if (!haveSameProperties(*It->Props, Image.Properties))
      return createStringError("device images of IGCA target '" + Arch +
                               "' with different properties cannot be "
                               "combined into an uber-module");
  }

  UberModule.Properties =
      sycl_post_link::foldPerTargetProperties(PropsPerTarget);
  UberModule.CompileOptions.clear();
  UberModule.LinkOptions.clear();
  return Error::success();
}

/// Combines the device images of the slices in \p Slices into uber-modules.
/// The IGCA targets of a slice compile the same entry points, so their images
/// correspond one to one and the images at the same position are concatenated
/// via `ocloc concat`. The archs of the IGCA targets of every uber-module,
/// joined with commas in the order of \p Targets, are added to
/// \p UberModuleArchs.
///
/// \returns The list of uber-modules.
static Expected<std::vector<module_split::SplitModule>>
createIGCAUberModules(ArrayRef<IGCATarget> Targets,
                      MutableArrayRef<IGCASlice> Slices, const ArgList &Args,
                      std::vector<std::string> &UberModuleArchs) {
  std::vector<module_split::SplitModule> UberModules;
  for (IGCASlice &Slice : Slices) {
    // The post-link processing splits the modules of all IGCA targets of a
    // slice in the same way, unless they differ in more than their target.
    std::vector<module_split::SplitModule> &FirstImages = Slice.Images.front();
    for (ArrayRef<module_split::SplitModule> Images : drop_begin(Slice.Images))
      if (Images.size() != FirstImages.size() ||
          llvm::any_of(llvm::zip_equal(Images, FirstImages), [](auto Pair) {
            return std::get<0>(Pair).Symbols != std::get<1>(Pair).Symbols;
          }))
        return createStringError(
            "device images of IGCA targets do not define the same kernels");

    // IGCA targets with the same arch but different Intel GPUs give the arch
    // once.
    SmallVector<StringRef> Archs;
    for (size_t TargetIndex : Slice.Targets)
      if (Archs.empty() || Archs.back() != Targets[TargetIndex].Arch)
        Archs.push_back(Targets[TargetIndex].Arch);
    std::string SliceArchs = llvm::join(Archs, ",");

    for (size_t I = 0, E = FirstImages.size(); I != E; ++I) {
      module_split::SplitModule &UberModule =
          UberModules.emplace_back(std::move(FirstImages[I]));
      UberModuleArchs.push_back(SliceArchs);
      if (Slice.Images.size() == 1)
        continue;

      if (Error Err = setIGCAUberModuleMetadata(Targets, Slice, I, UberModule))
        return std::move(Err);

      Expected<std::string> OclocPath = findOcloc(Args);
      if (!OclocPath)
        return OclocPath.takeError();
      auto OutputFileOrErr = createOutputFile(
          sys::path::filename(ExecutableName) + ".sycl.uber", "bin");
      if (!OutputFileOrErr)
        return OutputFileOrErr.takeError();

      SmallVector<StringRef, 8> CmdArgs = {*OclocPath, "concat",
                                           UberModule.ModuleFilePath};
      for (ArrayRef<module_split::SplitModule> Images :
           drop_begin(Slice.Images))
        CmdArgs.push_back(Images[I].ModuleFilePath);
      CmdArgs.push_back("-out");
      CmdArgs.push_back(*OutputFileOrErr);
      if (Error Err = executeCommands(*OclocPath, CmdArgs))
        return std::move(Err);
      UberModule.ModuleFilePath = *OutputFileOrErr;
    }
  }
  return std::move(UberModules);
}

/// The backend options of the device code of a SYCL target.
struct SYCLBackendOptions {
  /// The options passed to the device backend compiler.
  std::string Options;
  /// Whether the user gave "-device <arch>" via -Xsycl-target-backend.
  bool IsDevicePassedWithSyclTargetBackend = false;
  /// The value of that "-device" option, if any.
  std::string OclocDevices;
};

/// Returns the backend options of the \p Triple device code, from the
/// image-embedded \p CompileLinkOptions and the CLI \p AOTDeviceArgs.
static SYCLBackendOptions getSYCLBackendOptions(
    const ArgList &LinkerArgs, const llvm::Triple &Triple,
    const std::pair<std::string, std::string> &CompileLinkOptions,
    ArrayRef<std::string> AOTDeviceArgs) {
  // AOT tools (ocloc/opencl-aot) don't distinguish compile vs. link options,
  // so combine both here for image-embedded options. CLI options for AOT
  // are accepted only with the matching tool-specific mapping prefix.
  // CompileLinkOptions holds image-embedded options as flat strings; mapped
  // CLI options live separately in AOTDeviceArgs and are appended without
  // re-splitting, preserving values with embedded spaces.
  // FIXME: Concatenating compile-opts and link-opts into one flat string
  // here means any "-options ..." wrapper already present in compile-opts
  // (see SYCLToolChain::getSPIRVCompilationOptions) will swallow the
  // appended link-opts into ocloc's -options value in addOclocOptions
  // below. This is a symptom of -Xsycl-target-backend/-Xsycl-target-linker
  // requiring us to parse and re-serialize ocloc's option syntax; consider
  // deprecating and removing those options so backend/linker options can be
  // forwarded as opaque tokens without this kind of string surgery.
  SYCLBackendOptions Result;
  // TODO: This isSPIRAOTImage() check must stay in sync with the equivalent
  // check in linkAndWrapDeviceFiles() above, which decides whether CLI-supplied
  // options for this triple go into AOTDeviceArgs (token vector) or get
  // folded into CompileLinkOptions (flat string). Nothing enforces
  // agreement between the two.
  if (isSPIRAOTImage(LinkerArgs, Triple)) {
    Result.Options = CompileLinkOptions.first;
    if (!CompileLinkOptions.second.empty()) {
      if (!Result.Options.empty())
        Result.Options += ' ';
      Result.Options += CompileLinkOptions.second;
    }
  } else {
    Result.Options = CompileLinkOptions.first;
  }

  // Detect whether the user already specified "-device <arch>" via
  // -Xsycl-target-backend, either embedded in the image string above or
  // supplied on the CLI (AOTDeviceArgs). Split every source on spaces for
  // this search (a single CLI token can still contain an embedded space,
  // e.g. when clang-linker-wrapper is invoked directly rather than through
  // the driver's tokenizing -Xsycl-target-backend handling); this does not
  // affect how AOTDeviceArgs are forwarded to the backend tool's argv below,
  // which keeps each token intact. StringRef::split() appends to its output
  // vector, so accumulate tokens from both sources before searching.
  //
  // NOTE: this mirrors a separate "-device" detector on the driver side
  // (Driver::getOffloadArchs in clang/lib/Driver/Driver.cpp, which scans the
  // tokenized -Xsycl-target-backend argv for spir64_gen to pick the Arch
  // forwarded to this tool). The two detectors operate on different data
  // shapes (pre- vs. post-serialization) and aren't required to literally
  // match today, but if -Xsycl-target-backend's "-device" syntax ever grows
  // (e.g. comma-separated multi-device lists, already anticipated in a
  // comment there) only one of the two may get updated, which can desync
  // the Arch this tool receives from whether it thinks "-device" was
  // explicit.
  SmallVector<StringRef, 16> CompileArgsSplit;
  StringRef(Result.Options).split(CompileArgsSplit, ' ');
  for (StringRef Arg : AOTDeviceArgs)
    Arg.split(CompileArgsSplit, ' ');
  auto DeviceTok =
      std::find(CompileArgsSplit.begin(), CompileArgsSplit.end(), "-device");
  Result.IsDevicePassedWithSyclTargetBackend =
      DeviceTok != CompileArgsSplit.end();
  if (Result.IsDevicePassedWithSyclTargetBackend &&
      std::next(DeviceTok) != CompileArgsSplit.end())
    Result.OclocDevices = std::next(DeviceTok)->str();
  return Result;
}

/// Returns the default device libraries to link into the device code of
/// \p LinkerArgs. Only device code compiled with the old offloading model
/// (\p NeedsDeviceLibResolution) still needs them.
static SmallVector<std::string, 16> getDefaultSYCLDeviceLibs(
    const ArgList &LinkerArgs,
    const std::pair<std::string, std::string> &CompileLinkOptions,
    ArrayRef<std::string> AOTDeviceArgs, bool NeedsDeviceLibResolution) {
  const llvm::Triple Triple(LinkerArgs.getLastArgValue(OPT_triple_EQ));
  if (!Triple.isSPIROrSPIRV() || !NeedsDeviceLibResolution)
    return {};
  return findDefaultSYCLDeviceLibs(Triple, LinkerArgs,
                                   getSYCLBackendOptions(LinkerArgs, Triple,
                                                         CompileLinkOptions,
                                                         AOTDeviceArgs)
                                       .OclocDevices);
}

/// Links the device code of \p InputModules together with the device
/// libraries, including \p DefaultDeviceLibs. In "no-rdc" mode the translation
/// units are kept separate, so one linked module is returned for every input
/// module.
///
/// \returns The list of linked modules.
Expected<std::vector<StringRef>>
linkSYCLDeviceModules(ArrayRef<StringRef> InputModules,
                      const ArgList &LinkerArgs,
                      ArrayRef<std::string> DefaultDeviceLibs) {
  std::vector<StringRef> Modules;
  if (LinkerArgs.hasArg(OPT_no_sycl_rdc)) {
    // Keep user translation units independent, but resolve device libraries
    // for each one just as in the RDC pipeline.
    Modules = std::vector<StringRef>(InputModules.begin(), InputModules.end());
    for (StringRef &Module : Modules) {
      auto LinkedFile =
          sycl::linkDevice({Module}, LinkerArgs, DefaultDeviceLibs);
      if (!LinkedFile)
        return LinkedFile.takeError();
      Module = *LinkedFile;
    }
  } else {
    Expected<StringRef> OutputOrErr =
        sycl::linkDevice(InputModules, LinkerArgs, DefaultDeviceLibs);
    if (!OutputOrErr)
      return OutputOrErr.takeError();

    Modules.push_back(*OutputOrErr);
  }

  return Modules;
}

/// Runs the post-link processing and the device backend compilation of the
/// linked \p Modules. The specialization constants of an IGCA target are
/// lowered with the numeric IDs in \p IGCASpecConstantIDs.
///
/// \p WrappedOutputCallback allows to save output modules early for
/// -fsycl-embed-ir case.
///
/// \p IGCASlicesFile, if not empty, holds the slices of the entry points of
/// IGCA targets, which sycl-post-link puts into different device images.
///
/// \returns A list of split modules.
Expected<std::vector<module_split::SplitModule>> postLinkSYCLDeviceModules(
    ArrayRef<StringRef> Modules, const ArgList &LinkerArgs,
    const std::pair<std::string, std::string> &CompileLinkOptions,
    ArrayRef<std::string> AOTDeviceArgs,
    function_ref<void(StringRef)> WrappedOutputCallback,
    StringRef IGCASlicesFile = "",
    const SpecConstantIDRangeMapTy *IGCASpecConstantIDs = nullptr) {
  const llvm::Triple Triple(LinkerArgs.getLastArgValue(OPT_triple_EQ));

  SYCLBackendOptions BackendOpts = getSYCLBackendOptions(
      LinkerArgs, Triple, CompileLinkOptions, AOTDeviceArgs);
  std::vector<module_split::SplitModule> OutputModules;
  // TODO: parallelization of the loop below would lead to big performance
  // improvement.
  for (StringRef Module : Modules) {
    // Note: sycl-post-link can produce more modules than incoming due to module
    // split.
    Expected<std::vector<module_split::SplitModule>> ModulesOrErr =
        postLinkProcessModule(Module, LinkerArgs, Triple, CompileLinkOptions,
                              AOTDeviceArgs, BackendOpts.Options,
                              BackendOpts.IsDevicePassedWithSyclTargetBackend,
                              WrappedOutputCallback, IGCASlicesFile,
                              IGCASpecConstantIDs);
    if (!ModulesOrErr)
      return ModulesOrErr.takeError();

    for (module_split::SplitModule &M : *ModulesOrErr)
      OutputModules.push_back(std::move(M));
  }

  return OutputModules;
}

/// Run SYCL offloading pipeline for the given \p InputModules.
/// Here steps consists of:
/// * Link all input Modules.
/// * PostLink process of the linked Module.
///
/// \p WrappedOutputCallback allows to save output modules early for
/// -fsycl-embed-ir case.
///
/// \p NeedsDeviceLibResolution is set for device code compiled with the old
/// offloading model, see getDefaultSYCLDeviceLibs.
///
/// \returns A list of split modules.
Expected<std::vector<module_split::SplitModule>> runSYCLOffloadingPipeline(
    ArrayRef<StringRef> InputModules, const ArgList &LinkerArgs,
    const std::pair<std::string, std::string> &CompileLinkOptions,
    ArrayRef<std::string> AOTDeviceArgs,
    function_ref<void(StringRef)> WrappedOutputCallback,
    bool NeedsDeviceLibResolution) {
  Expected<std::vector<StringRef>> ModulesOrErr = linkSYCLDeviceModules(
      InputModules, LinkerArgs,
      getDefaultSYCLDeviceLibs(LinkerArgs, CompileLinkOptions, AOTDeviceArgs,
                               NeedsDeviceLibResolution));
  if (!ModulesOrErr)
    return ModulesOrErr.takeError();
  return postLinkSYCLDeviceModules(*ModulesOrErr, LinkerArgs,
                                   CompileLinkOptions, AOTDeviceArgs,
                                   WrappedOutputCallback);
}

} // namespace sycl

Expected<StringRef> linkDevice(ArrayRef<StringRef> InputFiles,
                               const ArgList &Args,
                               uint16_t ActiveOffloadKindMask) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  switch (Triple.getArch()) {
  case Triple::nvptx:
  case Triple::nvptx64:
  case Triple::amdgpu:
  case Triple::x86:
  case Triple::x86_64:
  case Triple::aarch64:
  case Triple::aarch64_be:
  case Triple::ppc64:
  case Triple::ppc64le:
  case Triple::spirv64:
  case Triple::systemz:
  case Triple::loongarch64:
    return generic::clang(InputFiles, Args, ActiveOffloadKindMask);
  default:
    return createStringError(Triple.getArchName() +
                             " linking is not supported");
  }
}

Error containerizeRawImage(std::unique_ptr<MemoryBuffer> &Img, OffloadKind Kind,
                           const ArgList &Args, StringRef CompileOpts = "",
                           StringRef LinkOpts = "") {
  llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  if (Kind == OFK_OpenMP && Triple.isSPIRV() &&
      Triple.getVendor() == llvm::Triple::Intel &&
      !Args.hasArg(OPT_embed_bitcode))
    return offloading::intel::containerizeOpenMPSPIRVImage(
        Img, Triple, CompileOpts, LinkOpts);
  return Error::success();
}

/// \return the real devices that \p Binary lists in "code".
SmallVector<StringRef> getCodeDevices(const OffloadBinary &Binary) {
  SmallVector<StringRef> Devices;
  Binary.getString("code").split(Devices, ',', /*MaxSplit=*/-1,
                                 /*KeepEmpty=*/false);
  return Devices;
}

/// \return the name to extract \p Binary to.
std::string getExtractedFileName(const OffloadBinary &Binary) {
  std::string Name =
      (sys::path::stem(Binary.getMemoryBufferRef().getBufferIdentifier()) +
       "-" + Binary.getTriple() + "-" + Binary.getArch())
          .str();
  for (StringRef Device : getCodeDevices(Binary))
    Name += ("." + Device).str();
  return Name;
}

// TODO: Remove HasSYCLOffloadKind dependence when aligning with community code.
Expected<StringRef> writeOffloadFile(const OffloadFile &File,
                                     bool HasSYCLOffloadKind = false) {
  const OffloadBinary &Binary = *File.getBinary();

  StringRef Prefix =
      sys::path::stem(Binary.getMemoryBufferRef().getBufferIdentifier());

  StringRef BinArch = (Binary.getArch() == "*") ? "any" : Binary.getArch();
  std::string Name = (Prefix + "-" + Binary.getTriple() + "-" + BinArch).str();
  for (StringRef Device : getCodeDevices(Binary))
    Name += ("." + Device).str();
  auto TempFileOrErr = createOutputFile(
      Name, HasSYCLOffloadKind ? getImageKindName(Binary.getImageKind()) : "o");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  Expected<std::unique_ptr<FileOutputBuffer>> OutputOrErr =
      FileOutputBuffer::create(*TempFileOrErr, Binary.getImage().size());
  if (!OutputOrErr)
    return OutputOrErr.takeError();
  std::unique_ptr<FileOutputBuffer> Output = std::move(*OutputOrErr);
  llvm::copy(Binary.getImage(), Output->getBufferStart());
  if (Error E = Output->commit())
    return std::move(E);

  return *TempFileOrErr;
}

// Compile the module to an object file using the appropriate target machine for
// the host triple.
Expected<StringRef> compileModule(Module &M, OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Compile module");
  std::string Msg;
  const Target *T = TargetRegistry::lookupTarget(M.getTargetTriple(), Msg);
  if (!T)
    return createStringError(Msg);

  auto Options = codegen::getTargetOptions(M.getContext().getLibraryOptions(),
                                           M.getTargetTriple());
  StringRef CPU = "";
  StringRef Features = "";
  std::unique_ptr<TargetMachine> TM(
      T->createTargetMachine(M.getTargetTriple(), CPU, Features, Options,
                             Reloc::PIC_, M.getCodeModel()));

  int FD = -1;
  auto TempFileOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "o");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();
  if (std::error_code EC = sys::fs::openFileForWrite(*TempFileOrErr, FD))
    return errorCodeToError(EC);

  auto OS = std::make_unique<llvm::raw_fd_ostream>(FD, true);

  legacy::PassManager CodeGenPasses;
  TargetLibraryInfoImpl TLII(M.getTargetTriple());
  CodeGenPasses.add(new TargetLibraryInfoWrapperPass(TLII));
  if (TM->addPassesToEmitFile(CodeGenPasses, *OS, nullptr,
                              CodeGenFileType::ObjectFile))
    return createStringError("Failed to execute host backend");
  CodeGenPasses.run(M);

  return *TempFileOrErr;
}

static std::unique_ptr<Module> createHostWrapperModule(LLVMContext &C,
                                                       const ArgList &Args) {
  auto M = std::make_unique<Module>("offload.wrapper.module", C);
  Triple HostTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  M->setTargetTriple(HostTriple);
  M->setDataLayout(HostTriple.computeDataLayout());
  return M;
}

static Expected<StringRef> emitWrapperObject(Module &M, const ArgList &Args,
                                             OffloadKind Kind) {
  if (Args.hasArg(OPT_print_wrapped_module))
    errs() << M;
  if (Args.hasArg(OPT_save_temps)) {
    int FD = -1;
    auto TempFileOrErr = createOutputFile(
        ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper",
        "bc");
    if (!TempFileOrErr)
      return TempFileOrErr.takeError();
    if (std::error_code EC = sys::fs::openFileForWrite(*TempFileOrErr, FD))
      return errorCodeToError(EC);
    llvm::raw_fd_ostream OS(FD, true);
    WriteBitcodeToFile(M, OS);
  }
  if (DryRun)
    return createOutputFile(ExecutableName + "." + getOffloadKindName(Kind) +
                                ".image.wrapper",
                            "o");
  return compileModule(M, Kind);
}

/// Emit the host object required by device pre-linking when there are no device
/// inputs, without requiring a device triple or introducing runtime references.
static Expected<StringRef> emitEmptySYCLWrapperObject(const ArgList &Args) {
  LLVMContext C;
  auto M = createHostWrapperModule(C, Args);
  return emitWrapperObject(*M, Args, OFK_SYCL);
}

/// Performs the wrapping stage with individual tool invocations for verbose
/// printing.
Expected<StringRef>
wrapDeviceImagesVerbose(ArrayRef<std::unique_ptr<MemoryBuffer>> Buffers,
                        const ArgList &Args, OffloadKind Kind) {
  Expected<std::string> WrapperPath = findProgram(
      "llvm-offload-wrapper", {getExecutableDir("llvm-offload-wrapper")});
  if (!WrapperPath)
    return WrapperPath.takeError();

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  // Generate the runtime registration bitcode from the bundled images.
  auto BitcodeOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "bc");
  if (!BitcodeOrErr)
    return BitcodeOrErr.takeError();

  SmallVector<StringRef> WrapperArgs = {
      *WrapperPath,
      Args.MakeArgString("--kind=" + getOffloadKindName(Kind)),
      Args.MakeArgString("--triple=" + Triple.getTriple()),
      "-o",
      *BitcodeOrErr,
  };
  if ((Kind == OFK_OpenMP || Kind == OFK_OpenACC || Kind == OFK_SYCL) &&
      Args.hasArg(OPT_relocatable))
    WrapperArgs.push_back("--relocatable");
  for (const auto &Buffer : Buffers)
    WrapperArgs.push_back(Buffer->getBufferIdentifier());

  if (Error Err = executeCommands(*WrapperPath, WrapperArgs))
    return std::move(Err);

  // Compile the generated registration bitcode into a host object.
  Expected<std::string> ClangPath =
      findProgram("clang", {getExecutableDir("clang")});
  if (!ClangPath)
    return ClangPath.takeError();

  auto ObjectOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "o");
  if (!ObjectOrErr)
    return ObjectOrErr.takeError();

  const StringRef ClangArgs[] = {
      *ClangPath,
      "--no-default-config",
      Args.MakeArgString("--target=" + Triple.getTriple()),
      "-c",
      "-fPIC",
      "-o",
      *ObjectOrErr,
      *BitcodeOrErr,
  };
  if (Error Err = executeCommands(*ClangPath, ClangArgs))
    return std::move(Err);

  return *ObjectOrErr;
}

/// Creates the object file containing the device image and runtime
/// registration code from the device images stored in \p Images.
Expected<StringRef>
wrapDeviceImages(ArrayRef<std::unique_ptr<MemoryBuffer>> Buffers,
                 const ArgList &Args, OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Wrap bundled images");

  // We use the discrete tools if we are in verbose mode with '--save-temps'.
  if (Verbose && SaveTemps && !Args.hasArg(OPT_print_wrapped_module))
    return wrapDeviceImagesVerbose(Buffers, Args, Kind);

  SmallVector<ArrayRef<char>, 4> BuffersToWrap;
  for (const auto &Buffer : Buffers)
    BuffersToWrap.emplace_back(
        ArrayRef<char>(Buffer->getBufferStart(), Buffer->getBufferSize()));

  LLVMContext Context;
  auto WrapperModule = createHostWrapperModule(Context, Args);
  Module &M = *WrapperModule;

  switch (Kind) {
  case OFK_OpenMP:
    if (Error Err = offloading::wrapOpenMPBinaries(
            M, BuffersToWrap, offloading::getOffloadEntryArray(M),
            /*Suffix=*/"", /*Relocatable=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  case OFK_OpenACC:
    if (Error Err = offloading::wrapOpenACCBinaries(
            M, BuffersToWrap, offloading::getOffloadEntryArray(M),
            /*Relocatable=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  case OFK_Cuda:
    if (Error Err = offloading::wrapCudaBinary(
            M, BuffersToWrap.front(), offloading::getOffloadEntryArray(M),
            /*Suffix=*/"", /*EmitSurfacesAndTextures=*/false))
      return std::move(Err);
    break;
  case OFK_HIP:
    if (Error Err = offloading::wrapHIPBinary(
            M, BuffersToWrap.front(), offloading::getOffloadEntryArray(M)))
      return std::move(Err);
    break;
  case OFK_SYCL:
    if (Error Err = offloading::wrapSYCLBinaries(
            M, BuffersToWrap.front(),
            /*IsFinalizedImage=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  default:
    return createStringError(getOffloadKindName(Kind) +
                             " wrapping is not supported");
  }

  return emitWrapperObject(M, Args, Kind);
}

/// Perform the OpenMP and OpenACC bundling with 'llvm-offload-binary' in
/// verbose mode.
Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleOmpAccVerbose(ArrayRef<OffloadingImage> Images) {
  Expected<std::string> OffloadBinaryPath = findProgram(
      "llvm-offload-binary", {getExecutableDir("llvm-offload-binary")});
  if (!OffloadBinaryPath)
    return OffloadBinaryPath.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  for (const OffloadingImage &Image : Images) {
    StringRef ImageFile = Image.Image->getBufferIdentifier();
    auto BinaryOrErr =
        createOutputFile(sys::path::stem(ImageFile) + "." +
                             getOffloadKindName(Image.TheOffloadKind),
                         "offload");
    if (!BinaryOrErr)
      return BinaryOrErr.takeError();

    std::string ImageArg = ("--image=file=" + ImageFile +
                            ",kind=" + getOffloadKindName(Image.TheOffloadKind))
                               .str();
    for (const auto &[Key, Value] : Image.StringData)
      ImageArg += ("," + Key + "=" + Value).str();

    SmallVector<StringRef> CmdArgs = {*OffloadBinaryPath, "-o", *BinaryOrErr,
                                      Saver.save(ImageArg)};
    if (Error Err = executeCommands(*OffloadBinaryPath, CmdArgs))
      return std::move(Err);

    auto BufferOrErr = MemoryBuffer::getFileOrSTDIN(*BinaryOrErr);
    if (std::error_code EC = BufferOrErr.getError()) {
      if (DryRun)
        BufferOrErr = MemoryBuffer::getMemBuffer("", *BinaryOrErr);
      else
        return createFileError(*BinaryOrErr, EC);
    }
    Buffers.emplace_back(std::move(*BufferOrErr));
  }

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleOmpAcc(ArrayRef<OffloadingImage> Images) {
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  for (const OffloadingImage &Image : Images)
    Buffers.emplace_back(
        MemoryBuffer::getMemBufferCopy(OffloadBinary::write(Image)));

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleSYCL(ArrayRef<OffloadingImage> Images) {
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  assert(!Images.empty() && "expected at least one linked image");
  if (Images.size() == 1) {
    const MemoryBuffer &Image = *Images.front().Image;
    Buffers.emplace_back(MemoryBuffer::getMemBufferCopy(
        Image.getBuffer(), Image.getBufferIdentifier()));
    return std::move(Buffers);
  }

  // The SYCL runtime registers one offload binary per wrapper, so merge the
  // device images of all device links into one.
  SmallVector<std::unique_ptr<OffloadBinary>> Binaries;
  SmallVector<OffloadingImage> Merged;
  for (const OffloadingImage &Image : Images) {
    // A dry run has no linked output to read.
    if (Image.Image->getBufferSize() == 0)
      continue;

    auto BinariesOrErr = OffloadBinary::create(Image.Image->getMemBufferRef());
    if (!BinariesOrErr)
      return BinariesOrErr.takeError();
    for (std::unique_ptr<OffloadBinary> &Binary : *BinariesOrErr) {
      OffloadingImage Entry;
      Entry.TheImageKind = Binary->getImageKind();
      Entry.TheOffloadKind = Binary->getOffloadKind();
      Entry.Flags = Binary->getFlags();
      for (const auto &[Key, Value] : Binary->strings())
        Entry.StringData[Key] = Value;
      Entry.Image =
          MemoryBuffer::getMemBuffer(Binary->getImage(), "",
                                     /*RequiresNullTerminator=*/false);
      Merged.push_back(std::move(Entry));
      Binaries.push_back(std::move(Binary));
    }
  }

  SmallString<0> Data;
  if (!Merged.empty())
    Data = OffloadBinary::write(Merged);

  // With --save-temps, also write the merged offload binary to its own file,
  // which --wrapper-verbose passes to llvm-offload-wrapper.
  StringRef Identifier = Images.front().Image->getBufferIdentifier();
  if (SaveTemps) {
    auto FileOrErr = createOutputFile(ExecutableName + ".sycl.merged", "out");
    if (!FileOrErr)
      return FileOrErr.takeError();
    if (!DryRun) {
      int FD = -1;
      if (std::error_code EC = sys::fs::openFileForWrite(*FileOrErr, FD))
        return errorCodeToError(EC);
      llvm::raw_fd_ostream OS(FD, true);
      OS << Data;
    }
    Identifier = *FileOrErr;
  }
  Buffers.emplace_back(std::make_unique<SmallVectorMemoryBuffer>(
      std::move(Data), Identifier, /*RequiresNullTerminator=*/false));
  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleCuda(ArrayRef<OffloadingImage> Images, const ArgList &Args) {
  SmallVector<std::pair<StringRef, StringRef>, 4> InputFiles;
  for (const OffloadingImage &Image : Images)
    InputFiles.emplace_back(std::make_pair(Image.Image->getBufferIdentifier(),
                                           Image.StringData.lookup("arch")));

  auto FileOrErr = nvptx::fatbinary(InputFiles, Args);
  if (!FileOrErr)
    return FileOrErr.takeError();

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> ImageOrError =
      llvm::MemoryBuffer::getFileOrSTDIN(*FileOrErr);

  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  if (std::error_code EC = ImageOrError.getError()) {
    if (DryRun)
      ImageOrError = MemoryBuffer::getMemBuffer("", *FileOrErr);
    else
      return createFileError(*FileOrErr, EC);
  }
  Buffers.emplace_back(std::move(*ImageOrError));

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleHIP(ArrayRef<OffloadingImage> Images, const ArgList &Args) {
  SmallVector<std::tuple<StringRef, StringRef, StringRef>, 4> InputFiles;
  for (const OffloadingImage &Image : Images)
    InputFiles.emplace_back(std::make_tuple(Image.Image->getBufferIdentifier(),
                                            Image.StringData.lookup("triple"),
                                            Image.StringData.lookup("arch")));

  auto FileOrErr = amdgcn::fatbinary(InputFiles, Args);
  if (!FileOrErr)
    return FileOrErr.takeError();

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> ImageOrError =
      llvm::MemoryBuffer::getFileOrSTDIN(*FileOrErr);

  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  if (std::error_code EC = ImageOrError.getError()) {
    if (DryRun)
      ImageOrError = MemoryBuffer::getMemBuffer("", *FileOrErr);
    else
      return createFileError(*FileOrErr, EC);
  }
  Buffers.emplace_back(std::move(*ImageOrError));

  return std::move(Buffers);
}

/// Transforms the input \p Images into the binary format the runtime expects
/// for the given \p Kind.
Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleLinkedOutput(ArrayRef<OffloadingImage> Images, const ArgList &Args,
                   OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Bundle linked output");
  switch (Kind) {
  case OFK_OpenMP:
  case OFK_OpenACC:
    return (Verbose && SaveTemps) ? bundleOmpAccVerbose(Images)
                                  : bundleOmpAcc(Images);
  case OFK_SYCL:
    return bundleSYCL(Images);
  case OFK_Cuda:
    return bundleCuda(Images, Args);
  case OFK_HIP:
    return bundleHIP(Images, Args);
  default:
    return createStringError(getOffloadKindName(Kind) +
                             " bundling is not supported");
  }
}

/// Returns a new ArgList containing arguments used for the device linking
/// phase.
DerivedArgList getLinkerArgs(ArrayRef<OffloadFile> Input,
                             const InputArgList &Args, OffloadKind ImageKind) {
  DerivedArgList DAL(Args);
  for (Arg *A : Args)
    DAL.append(A);

  // Set the subarchitecture and target triple for this compilation.
  const OptTable &Tbl = getOptTable();
  const OffloadBinary &Binary = *Input.front().getBinary();
  StringRef Arch = Args.MakeArgString(Binary.getArch());
  DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_arch_EQ),
                   Arch == "generic" ? "" : Arch);
  DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_triple_EQ),
                   Args.MakeArgString(Binary.getTriple()));
  llvm::Triple T(Input.front().getBinary()->getTriple());

  for (StringRef Device : getCodeDevices(Binary))
    DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_code_EQ),
                     Args.MakeArgString(Device));

  // Pass --no-embed-virtual-arch only if there is at least one non-generic
  // image (generic ones, arch=generic, come from objects compiled without
  // --offload-arch), and all of them ask to drop the virtual architecture
  // code. A missing "embed-virtual-arch" entry means the default for the
  // image's offload kind.
  size_t NumNonGenericImages = 0;
  size_t NumNonGenericAskingToDrop = 0;
  for (const OffloadFile &File : Input) {
    const OffloadBinary &Image = *File.getBinary();
    if (Image.getArch() == "generic")
      continue;
    ++NumNonGenericImages;
    StringRef Embed = Image.getString("embed-virtual-arch");
    bool KeepsVirtualArch =
        Embed.empty() ? embedsVirtualArchByDefault(Image.getOffloadKind())
                      : Embed != "0";
    if (!KeepsVirtualArch)
      ++NumNonGenericAskingToDrop;
  }
  if (NumNonGenericImages > 0 &&
      NumNonGenericAskingToDrop == NumNonGenericImages) {
    DAL.AddFlagArg(nullptr, Tbl.getOption(OPT_no_embed_virtual_arch));
  } else if (NumNonGenericAskingToDrop > 0) {
    std::scoped_lock<std::mutex> Lock(WarningMutex);
    raw_ostream &Warning = WithColor::warning(errs(), LinkerExecutable);
    Warning << "not all device images for '" << Binary.getArch() << "'";
    if (StringRef Code = Binary.getString("code"); !Code.empty())
      Warning << " with code '" << Code << "'";
    Warning << " were compiled with --no-offload-embed-virtual-arch; keeping "
               "the virtual architecture code\n";
  }

  // If every input file is bitcode we have whole program visibility as we
  // do only support static linking with bitcode.
  auto ContainsBitcode = [](const OffloadFile &F) {
    return identify_magic(F.getBinary()->getImage()) == file_magic::bitcode;
  };
  if (llvm::all_of(Input, ContainsBitcode))
    DAL.AddFlagArg(nullptr, Tbl.getOption(OPT_whole_program));

  // Filter by kind, triple, and optional /<arch> qualifier on the key.
  // Format: [<kind>:][<triple>[/<arch>]=]<value>. Entries without /<arch>
  // apply to every arch of the matching triple.
  const StringRef TripleStr = DAL.getLastArgValue(OPT_triple_EQ);
  const StringRef ArchStr = DAL.getLastArgValue(OPT_arch_EQ);
  auto ProcessDeviceArgs = [&](llvm::opt::OptSpecifier DeviceArgsOptionID,
                               llvm::opt::OptSpecifier ForwardedOptionID) {
    for (StringRef DeviceArgValue : Args.getAllArgValues(DeviceArgsOptionID)) {
      size_t ColonPos = DeviceArgValue.find(':');
      if (ColonPos != StringRef::npos) {
        OffloadKind Kind = getOffloadKind(DeviceArgValue.take_front(ColonPos));
        // Only a recognized kind is a selector. Colons in option values
        // (including values after a target triple) are not selectors.
        if (Kind != OFK_None) {
          if (Kind != ImageKind)
            continue;
          DeviceArgValue = DeviceArgValue.drop_front(ColonPos + 1);
        }
      }
      size_t EqPos = DeviceArgValue.find('=');
      if (EqPos != StringRef::npos) {
        StringRef Key = DeviceArgValue.take_front(EqPos);
        auto [ArgTargetTripleStr, ArgArchStr] = Key.split('/');
        llvm::Triple ArgTargetTriple(ArgTargetTripleStr);
        // If this isn't a recognized triple then it's an `arg=value` option.
        // Short architecture selectors are supported for SYCL images only;
        // do not extend this driver-specific spelling to other offload kinds.
        if (ArgTargetTriple.getArch() != Triple::ArchType::UnknownArch) {
          if (llvm::Triple::normalize(ArgTargetTripleStr) !=
                  llvm::Triple::normalize(TripleStr) &&
              !(ImageKind == OFK_SYCL && ArgTargetTripleStr == T.getArchName()))
            continue;
          if (!ArgArchStr.empty() && ArgArchStr != ArchStr)
            continue;
          DeviceArgValue = DeviceArgValue.drop_front(EqPos + 1);
        }
      }
      if (DeviceArgValue.empty())
        continue;
      DAL.AddJoinedArg(nullptr, Tbl.getOption(ForwardedOptionID),
                       Args.MakeArgString(DeviceArgValue));
    }
  };

  ProcessDeviceArgs(OPT_device_linker_args_EQ, OPT_linker_arg_EQ);
  ProcessDeviceArgs(OPT_device_compiler_args_EQ, OPT_compiler_arg_EQ);
  ProcessDeviceArgs(OPT_sycl_post_link_options_EQ, OPT_sycl_post_link_arg_EQ);
  ProcessDeviceArgs(OPT_llvm_spirv_options_EQ, OPT_llvm_spirv_arg_EQ);
  ProcessDeviceArgs(OPT_spirv_to_ir_wrapper_options_EQ,
                    OPT_spirv_to_ir_wrapper_arg_EQ);
  return DAL;
}

Error handleOverrideImages(
    const InputArgList &Args,
    MapVector<OffloadKind, SmallVector<OffloadingImage, 0>> &Images) {
  for (StringRef Arg : Args.getAllArgValues(OPT_override_image)) {
    OffloadKind Kind = getOffloadKind(Arg.split("=").first);
    StringRef Filename = Arg.split("=").second;

    ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
        MemoryBuffer::getFileOrSTDIN(Filename);
    if (std::error_code EC = BufferOrErr.getError())
      return createFileError(Filename, EC);

    Expected<std::unique_ptr<ObjectFile>> ElfOrErr =
        ObjectFile::createELFObjectFile(**BufferOrErr,
                                        /*InitContent=*/false);
    if (!ElfOrErr)
      return ElfOrErr.takeError();
    ObjectFile &Elf = **ElfOrErr;

    OffloadingImage TheImage{};
    TheImage.TheImageKind = IMG_Object;
    TheImage.TheOffloadKind = Kind;
    TheImage.StringData["triple"] =
        Args.MakeArgString(Elf.makeTriple().getTriple());
    if (std::optional<StringRef> CPU = Elf.tryGetCPUName())
      TheImage.StringData["arch"] = Args.MakeArgString(*CPU);
    TheImage.Image = std::move(*BufferOrErr);

    Images[Kind].emplace_back(std::move(TheImage));
  }
  return Error::success();
}

/// Function looks for compile/link options encoded in offload images. If they
/// are found, then they are returned. If it is found that images have
/// different compile options or different link options, then an error is
/// returned.
Expected<std::pair<std::string, std::string>>
extractCompileLinkOptions(ArrayRef<OffloadFile> OffloadFiles) {
  if (OffloadFiles.size() == 0)
    return std::pair<std::string, std::string>{};

  // A "generic" image, e.g. from a static library, records JIT options. When
  // linked with images for a specific arch, use only the options of those.
  auto IsGeneric = [](const OffloadFile &F) {
    return F.getBinary()->getArch() == "generic";
  };
  auto *Ref = llvm::find_if_not(OffloadFiles, IsGeneric);
  bool SkipGeneric = Ref != OffloadFiles.end();
  size_t RefIdx = SkipGeneric ? Ref - OffloadFiles.begin() : 0;
  const OffloadBinary *OB = OffloadFiles[RefIdx].getBinary();
  StringRef RefCompileOpts = OB->getString("compile-opts");
  StringRef RefLinkOpts = OB->getString("link-opts");

  for (size_t I = RefIdx + 1, E = OffloadFiles.size(); I != E; ++I) {
    if (SkipGeneric && IsGeneric(OffloadFiles[I]))
      continue;
    OB = OffloadFiles[I].getBinary();
    StringRef CompileOptions = OB->getString("compile-opts");
    StringRef LinkOptions = OB->getString("link-opts");

    if (CompileOptions != RefCompileOpts || LinkOptions != RefLinkOpts)
      return createStringError(formatv(
          "compile and link options passed to the backend of the "
          "target device compiler must be identical for device images "
          "of the same target. Mismatched options:\n"
          "Input[{0}]: compile_options: {1}, link_options: {2}\n"
          "Input[{3}]: compile_options: {4}, link_options: {5}\n",
          RefIdx, RefCompileOpts, RefLinkOpts, I, CompileOptions, LinkOptions));
  }

  return std::make_pair(std::string(RefCompileOpts), std::string(RefLinkOpts));
}

/// Transforms all the extracted offloading input files into an image that can
/// be registered by the runtime. If EmitFatbinOnly is true, writes bundled
/// output directly without wrapping or host linking.
Expected<SmallVector<StringRef>>
linkAndWrapDeviceFiles(ArrayRef<SmallVector<OffloadFile>> LinkerInputFiles,
                       const InputArgList &Args, char **Argv, int Argc,
                       bool EmitFatbinOnly) {
  llvm::TimeTraceScope TimeScope("Handle all device input");

  std::mutex ImageMtx;
  MapVector<OffloadKind, SmallVector<OffloadingImage, 0>> Images;
  // Owns the strings of the SYCL image entries; guarded by ImageMtx.
  BumpPtrAllocator SYCLImageStringAlloc;
  StringSaver SYCLImageStringSaver(SYCLImageStringAlloc);
  // Create a binary image of each offloading image and embed it into a new
  // object file.
  SmallVector<StringRef> WrappedOutput;

  // When creating SYCLBIN files, we need to store the compiled modules for
  // combined packaging.
  std::mutex SYCLBINModulesMtx;
  SmallVector<SYCLBIN::SYCLBINModuleDesc> SYCLBINModules;

  // With `--offload-arch`, the device images of all IGCA targets are combined
  // into uber-modules once every target is processed.
  std::mutex IGCATargetsMtx;
  std::vector<sycl::IGCATarget> IGCATargets;

  // Initialize the images with any overriding inputs.
  if (Args.hasArg(OPT_override_image))
    if (Error Err = handleOverrideImages(Args, Images))
      return std::move(Err);

  // The way some IGCA targets are linked depends on whether their device
  // images are combined with those of other IGCA targets.
  NumIGCATargets = llvm::count_if(LinkerInputFiles, [](const auto &Input) {
    return llvm::any_of(Input, [](const OffloadFile &File) {
      return File.getBinary()->getOffloadKind() == OFK_SYCL &&
             File.getBinary()->getArch().starts_with("igca_");
    });
  });

  auto Err = parallelForEachError(LinkerInputFiles, [&](auto &Input) -> Error {
    llvm::TimeTraceScope TimeScope("Link device input");

    // Each thread needs its own copy of the base arguments to maintain
    // per-device argument storage of synthetic strings.
    BumpPtrAllocator Alloc;
    StringSaver Saver(Alloc);
    auto BaseArgs = parseWrapperArgs(Argc, Argv, Saver);
    bool HasSYCLOffloadKind = false;
    OffloadKind FirstNonSYCLKind = OFK_None;
    uint16_t ActiveOffloadKindMask = 0u;
    for (const auto &File : Input) {
      OffloadKind Kind = File.getBinary()->getOffloadKind();
      ActiveOffloadKindMask |= Kind;
      if (Kind == OFK_SYCL)
        HasSYCLOffloadKind = true;
      else if (FirstNonSYCLKind == OFK_None)
        FirstNonSYCLKind = Kind;
    }

    auto AppendImageToWrapperOutput = [&WrappedOutput,
                                       &ImageMtx](StringRef ImagePath) {
      std::scoped_lock<decltype(ImageMtx)> Guard(ImageMtx);
      WrappedOutput.push_back(ImagePath);
    };

    // A target group may contain several offload kinds, so kind-scoped
    // options are selected separately for the SYCL and non-SYCL links.
    if (HasSYCLOffloadKind) {
      auto LinkerArgs = getLinkerArgs(Input, BaseArgs, OFK_SYCL);
      Expected<std::pair<std::string, std::string>> CompileLinkOptionsOrErr =
          extractCompileLinkOptions(Input);
      if (!CompileLinkOptionsOrErr)
        return CompileLinkOptionsOrErr.takeError();

      std::pair<std::string, std::string> &CompileLinkOptions =
          *CompileLinkOptionsOrErr;

      // AOT and SPIR JIT tools do not accept clang compiler/linker flags, so
      // forward only options carrying the tool-specific prefix and discard
      // the rest (e.g. -flto). Other targets use clang as the device backend
      // and take all options. AOT options are kept as individual argv tokens;
      // the others are joined into the compile/link option strings.
      // TODO: The isSPIRAOTImage() check must stay in sync with the equivalent
      // check in runSYCLOffloadingPipeline().
      const llvm::Triple TargetTriple(
          LinkerArgs.getLastArgValue(OPT_triple_EQ));
      if (EmitFatbinOnly && !OutputSYCLBIN) {
        // These modes add host objects through the pipeline callback, which
        // cannot be represented in the device-image container.
        if (TargetTriple.isNativeCPU())
          return createStringError(
              "--emit-fatbin-only is not supported for NativeCPU");
        if ((TargetTriple.isNVPTX() || TargetTriple.isAMDGCN()) &&
            LinkerArgs.hasArg(OPT_sycl_embed_ir))
          return createStringError("--emit-fatbin-only is not supported with "
                                   "--sycl-embed-ir for NVPTX or AMDGCN");
      }
      const bool IsAOT = sycl::isSPIRAOTImage(LinkerArgs, TargetTriple);
      std::vector<std::string> AOTDeviceArgs;
      // An IGCA target with Intel GPUs takes --ocloc-options= and also the JIT
      // spelling, which the driver uses for options of the whole triple.
      const bool IsIGCAAOT = sycl::isIGCATargetAOT(LinkerArgs);
      auto AddDeviceOptions = [&](opt::OptSpecifier OptID, bool IsLink,
                                  std::string &Joined) {
        StringRef Prefix = llvm::offloading::getSYCLBackendOptionPrefix(
            TargetTriple, IsLink, IsIGCAAOT);
        StringRef JITPrefix =
            llvm::offloading::getSYCLBackendOptionPrefix(TargetTriple, IsLink);
        for (StringRef Value : LinkerArgs.getAllArgValues(OptID)) {
          if (!Value.consume_front(Prefix) &&
              !(IsIGCAAOT && Value.consume_front(JITPrefix)))
            continue;
          if (Value.empty())
            continue;
          if (IsAOT) {
            AOTDeviceArgs.push_back(Value.str());
            continue;
          }
          if (!Joined.empty())
            Joined += " ";
          Joined += Value;
        }
      };
      AddDeviceOptions(OPT_compiler_arg_EQ, /*IsLink=*/false,
                       CompileLinkOptions.first);
      AddDeviceOptions(OPT_linker_arg_EQ, /*IsLink=*/true,
                       CompileLinkOptions.second);

      SmallVector<StringRef> InputFiles;
      // Write device inputs to an output file for the linker.
      for (const OffloadFile &File : Input) {
        auto FileNameOrErr = writeOffloadFile(File, HasSYCLOffloadKind);
        if (!FileNameOrErr)
          return FileNameOrErr.takeError();
        InputFiles.emplace_back(*FileNameOrErr);
      }

      // Old-model objects are detected by having been unbundled rather than
      // extracted from an embedded OffloadBinary (see addInputBitcodeLibrary).
      // Only those need SPIR/SPIRV device libraries resolved here.
      bool NeedsDeviceLibResolution = llvm::any_of(Input, [](const auto &File) {
        return !File.getBinary()->getString("old-offload-model").empty();
      });

      // The device images of all IGCA targets are organized into vertical
      // slices once every target is linked, so only the linking is done here.
      if (!OutputSYCLBIN && sycl::isIGCATarget(LinkerArgs)) {
        Expected<std::vector<StringRef>> LinkedModulesOrErr =
            sycl::linkSYCLDeviceModules(
                InputFiles, LinkerArgs,
                sycl::getDefaultSYCLDeviceLibs(LinkerArgs, CompileLinkOptions,
                                               AOTDeviceArgs,
                                               NeedsDeviceLibResolution));
        if (!LinkedModulesOrErr)
          return LinkedModulesOrErr.takeError();

        sycl::IGCATarget Target;
        Target.Arch = LinkerArgs.getLastArgValue(OPT_arch_EQ).str();
        Target.Code = llvm::join(LinkerArgs.getAllArgValues(OPT_code_EQ), ",");
        Target.Triple = TargetTriple;
        Target.Input = Input;
        Target.CompileLinkOptions = std::move(CompileLinkOptions);
        Target.AOTDeviceArgs = std::move(AOTDeviceArgs);
        // The SYCLPostLink library considers SYCL_EXTERNAL functions as entry
        // points as well, see splitSYCLModule.
        Target.EmitOnlyKernelsAsEntryPoints =
            UseSYCLPostLinkTool &&
            sycl::getSYCLPostLinkSettings(LinkerArgs, TargetTriple)
                .EmitOnlyKernelsAsEntryPoints;
        Target.LinkedModules = std::move(*LinkedModulesOrErr);
        for (StringRef File : Target.LinkedModules) {
          Expected<sycl::IGCAEntryPoints> EntryPointsOrErr =
              sycl::collectEntryPoints(File,
                                       Target.EmitOnlyKernelsAsEntryPoints);
          if (!EntryPointsOrErr)
            return EntryPointsOrErr.takeError();
          Target.EntryPoints.push_back(std::move(EntryPointsOrErr->Names));
          if (Error Err = sycl::mergeSpecConstantIDCounts(
                  Target.SpecConstantIDCounts,
                  EntryPointsOrErr->SpecConstantIDCounts))
            return Err;
        }

        std::scoped_lock<std::mutex> Guard(IGCATargetsMtx);
        IGCATargets.push_back(std::move(Target));
      } else {
        Expected<std::vector<module_split::SplitModule>> ModulesOrErr =
            sycl::runSYCLOffloadingPipeline(
                InputFiles, LinkerArgs, CompileLinkOptions, AOTDeviceArgs,
                AppendImageToWrapperOutput, NeedsDeviceLibResolution);
        if (!ModulesOrErr)
          return ModulesOrErr.takeError();

        std::vector<module_split::SplitModule> &Modules = *ModulesOrErr;
        if (OutputSYCLBIN) {
          SYCLBIN::SYCLBINModuleDesc MD;
          MD.ArchString = LinkerArgs.getLastArgValue(OPT_arch_EQ);
          MD.TargetTriple =
              llvm::Triple{LinkerArgs.getLastArgValue(OPT_triple_EQ)};
          MD.SplitModules = std::move(Modules);
          std::scoped_lock<std::mutex> Guard(SYCLBINModulesMtx);
          SYCLBINModules.emplace_back(std::move(MD));
        } else if (EmitFatbinOnly) {
          // Package the finalized images with their runtime metadata; the host
          // compilation wraps them for registration with the SYCL runtime.
          Expected<SmallVector<offloading::SYCLImage>> SYCLImagesOrErr =
              sycl::createSYCLImages(Modules, LinkerArgs,
                                     /*IsEmbeddedIR=*/false, TargetTriple);
          if (!SYCLImagesOrErr)
            return SYCLImagesOrErr.takeError();

          std::scoped_lock<decltype(ImageMtx)> Guard(ImageMtx);
          // Keep the SYCL group even if post-link removed every image so the
          // fatbin-only path below can emit the container needed by the host.
          auto &SYCLImages = Images[OFK_SYCL];
          for (offloading::SYCLImage &SYCLImage : *SYCLImagesOrErr) {
            OffloadingImage TheImage{};
            TheImage.TheImageKind =
                Args.hasArg(OPT_embed_bitcode) ? IMG_Bitcode : IMG_Object;
            TheImage.TheOffloadKind = OFK_SYCL;
            TheImage.StringData["triple"] =
                Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_triple_EQ));
            TheImage.StringData["arch"] =
                Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_arch_EQ));
            offloading::addSYCLImageStrings(SYCLImage, TheImage.StringData,
                                            SYCLImageStringSaver);
            TheImage.Image = std::move(SYCLImage.Image);

            SYCLImages.emplace_back(std::move(TheImage));
          }
        } else {
          // TODO(NOM7): Remove this call and use community flow for bundle/wrap
          Expected<StringRef> OutputFile =
              sycl::runWrapperAndCompile(Modules, LinkerArgs);
          if (!OutputFile)
            return OutputFile.takeError();

          // SYCL offload kind images are all ready to be sent to host linker.
          // TODO: Currently, device code wrapping for SYCL offload happens in a
          // separate path inside 'linkDevice' call seen above.
          // This will eventually be refactored to use the 'common' wrapping
          // logic that is used for other offload kinds.
          AppendImageToWrapperOutput(*OutputFile);
        }
      }
    }
    if (FirstNonSYCLKind != OFK_None) {
      // Non-SYCL kinds sharing a triple/arch are linked by one Clang
      // invocation, so only the first kind's scoped options are selected.
      // TODO: link and wrap each kind separately.
      auto LinkerArgs = getLinkerArgs(Input, BaseArgs, FirstNonSYCLKind);
      // Write any remaining device inputs to an output file.
      SmallVector<StringRef> InputFiles;
      for (const OffloadFile &File : Input) {
        auto FileNameOrErr = writeOffloadFile(File);
        if (!FileNameOrErr)
          return FileNameOrErr.takeError();
        InputFiles.emplace_back(*FileNameOrErr);
      }

      // Recover the compile/link options the driver recorded in each input's
      // offload metadata; the device linker invocation below does not
      // preserve them in its output, so they must be forwarded explicitly
      // when containerizing below.
      Expected<std::pair<std::string, std::string>> CompileLinkOptionsOrErr =
          extractCompileLinkOptions(Input);
      if (!CompileLinkOptionsOrErr)
        return CompileLinkOptionsOrErr.takeError();
      std::pair<std::string, std::string> &CompileLinkOptions =
          *CompileLinkOptionsOrErr;

      // Link the remaining device files using the device linker.
      auto OutputOrErr =
          linkDevice(InputFiles, LinkerArgs, ActiveOffloadKindMask);
      if (!OutputOrErr)
        return OutputOrErr.takeError();

      // Store the offloading image for each linked output file.
      for (OffloadKind Kind = OFK_FIRST; Kind != OFK_LAST;
           Kind = static_cast<OffloadKind>((uint16_t)(Kind) << 1)) {
        if ((ActiveOffloadKindMask & Kind) == 0)
          continue;
        llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> FileOrErr =
            llvm::MemoryBuffer::getFileOrSTDIN(*OutputOrErr);
        if (std::error_code EC = FileOrErr.getError()) {
          if (DryRun)
            FileOrErr = MemoryBuffer::getMemBuffer("", *OutputOrErr);
          else
            return createFileError(*OutputOrErr, EC);
        }

        // Manually containerize offloading images not in ELF format.
        if (Error E = containerizeRawImage(*FileOrErr, Kind, LinkerArgs,
                                           CompileLinkOptions.first,
                                           CompileLinkOptions.second))
          return E;

        std::scoped_lock<decltype(ImageMtx)> Guard(ImageMtx);
        OffloadingImage TheImage{};
        TheImage.TheImageKind =
            Args.hasArg(OPT_embed_bitcode) ? IMG_Bitcode : IMG_Object;
        TheImage.TheOffloadKind = Kind;
        TheImage.StringData["triple"] =
            Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_triple_EQ));
        TheImage.StringData["arch"] =
            Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_arch_EQ));
        if (LinkerArgs.hasArg(OPT_code_EQ))
          TheImage.StringData["code"] = Args.MakeArgString(
              llvm::join(LinkerArgs.getAllArgValues(OPT_code_EQ), ","));
        TheImage.Image = std::move(*FileOrErr);

        Images[Kind].emplace_back(std::move(TheImage));
      }
    }
    return Error::success();
  });
  if (Err)
    return std::move(Err);

  if (OutputSYCLBIN) {
    auto OutputOrErr = sycl::packageSYCLBIN(SYCLBINState, SYCLBINModules);
    if (!OutputOrErr)
      return OutputOrErr.takeError();
    WrappedOutput.push_back(*OutputOrErr);
  }

  if (!IGCATargets.empty()) {
    // Targets are collected in parallel, sort them for a deterministic output.
    llvm::sort(IGCATargets,
               [](const sycl::IGCATarget &A, const sycl::IGCATarget &B) {
                 return std::make_tuple(StringRef(A.Arch), StringRef(A.Code),
                                        A.Triple.str()) <
                        std::make_tuple(StringRef(B.Arch), StringRef(B.Code),
                                        B.Triple.str());
               });
    sycl::IGCASlices Slices = sycl::computeIGCASlices(IGCATargets);

    // A specialization constant gets the same numeric IDs in the device images
    // of all IGCA targets, whichever kernels use it, so that the sub-modules of
    // every uber-module agree on them. The IDs are only read from here on.
    StringMap<unsigned> SpecConstantIDCounts;
    for (const sycl::IGCATarget &Target : IGCATargets)
      if (Error Err = sycl::mergeSpecConstantIDCounts(
              SpecConstantIDCounts, Target.SpecConstantIDCounts))
        return std::move(Err);
    const SpecConstantIDRangeMapTy SpecConstantIDs =
        SpecConstantsPass::assignNativeSpecConstantIDs(SpecConstantIDCounts);

    // sycl-post-link puts the entry points of different slices into different
    // device images.
    StringRef SlicesFile;
    if (Slices.Slices.size() > 1) {
      Expected<StringRef> SlicesFileOrErr = createOutputFile(
          sys::path::filename(ExecutableName) + ".igca.slices", "txt");
      if (!SlicesFileOrErr)
        return SlicesFileOrErr.takeError();
      SlicesFile = *SlicesFileOrErr;
      if (Error Err =
              module_split::writeEntryPointSlices(SlicesFile, Slices.SliceOf))
        return std::move(Err);
    }

    // Finalize the device code of every target and assign its images to the
    // slices.
    Err = parallelForEachError(
        llvm::seq<size_t>(0, IGCATargets.size()), [&](size_t I) -> Error {
          const sycl::IGCATarget &Target = IGCATargets[I];
          const OptTable &Tbl = getOptTable();
          BumpPtrAllocator Alloc;
          StringSaver Saver(Alloc);
          auto BaseArgs =
              Tbl.parseArgs(Argc, Argv, OPT_INVALID, Saver, [](StringRef Err) {
                reportError(createStringError(Err));
              });
          auto LinkerArgs = getLinkerArgs(Target.Input, BaseArgs, OFK_SYCL);

          Expected<std::vector<module_split::SplitModule>> ImagesOrErr =
              sycl::postLinkSYCLDeviceModules(
                  Target.LinkedModules, LinkerArgs, Target.CompileLinkOptions,
                  Target.AOTDeviceArgs,
                  [&](StringRef ImagePath) {
                    std::scoped_lock<decltype(ImageMtx)> Guard(ImageMtx);
                    WrappedOutput.push_back(ImagePath);
                  },
                  SlicesFile, &SpecConstantIDs);
          if (!ImagesOrErr)
            return ImagesOrErr.takeError();
          return sycl::assignIGCASliceImages(std::move(*ImagesOrErr), I,
                                             Slices);
        });
    if (Err)
      return std::move(Err);

    sycl::addIGCASliceOfImagesWithoutEntryPoints(Slices);
    std::vector<std::string> UberModuleArchs;
    Expected<std::vector<module_split::SplitModule>> UberModulesOrErr =
        sycl::createIGCAUberModules(IGCATargets, Slices.Slices, Args,
                                    UberModuleArchs);
    if (!UberModulesOrErr)
      return UberModulesOrErr.takeError();

    // The uber-modules keep the triple and the runtime target of the IGCA
    // targets: the SYCL runtime finds them by [SYCL/igca metadata], and Level
    // Zero selects their sub-module for the device. The runtime target is
    // taken from the linker arguments of an IGCA target.
    const llvm::Triple &Triple = IGCATargets.front().Triple;
    BumpPtrAllocator Alloc;
    StringSaver Saver(Alloc);
    auto BaseArgs = getOptTable().parseArgs(
        Argc, Argv, OPT_INVALID, Saver,
        [](StringRef Err) { reportError(createStringError(Err)); });
    auto LinkerArgs =
        getLinkerArgs(IGCATargets.front().Input, BaseArgs, OFK_SYCL);
    if (EmitFatbinOnly) {
      Expected<SmallVector<offloading::SYCLImage>> SYCLImagesOrErr =
          sycl::createSYCLImages(*UberModulesOrErr, LinkerArgs,
                                 /*IsEmbeddedIR=*/false, Triple);
      if (!SYCLImagesOrErr)
        return SYCLImagesOrErr.takeError();

      // Every uber-module records the IGCA targets whose device images it
      // holds.
      auto &SYCLImages = Images[OFK_SYCL];
      for (auto [SYCLImage, Archs] :
           llvm::zip_equal(*SYCLImagesOrErr, UberModuleArchs)) {
        OffloadingImage TheImage{};
        TheImage.TheImageKind =
            Args.hasArg(OPT_embed_bitcode) ? IMG_Bitcode : IMG_Object;
        TheImage.TheOffloadKind = OFK_SYCL;
        TheImage.StringData["triple"] = Args.MakeArgString(Triple.str());
        TheImage.StringData["arch"] = Args.MakeArgString(Archs);
        offloading::addSYCLImageStrings(SYCLImage, TheImage.StringData,
                                        SYCLImageStringSaver);
        TheImage.Image = std::move(SYCLImage.Image);
        SYCLImages.emplace_back(std::move(TheImage));
      }
    } else {
      // The uber-modules hold the device images of every IGCA target, so the
      // register functions of all of them must be defined.
      SmallVector<OffloadFile::TargetID> RegisterLibTargets;
      for (const sycl::IGCATarget &Target : IGCATargets)
        for (const OffloadFile &File : Target.Input)
          RegisterLibTargets.emplace_back(File);
      Expected<StringRef> WrapperFileOrErr = sycl::wrapSYCLBinariesFromFile(
          *UberModulesOrErr, LinkerArgs, /*IsEmbeddedIR=*/false, Triple,
          RegisterLibTargets);
      if (!WrapperFileOrErr)
        return WrapperFileOrErr.takeError();
      Expected<StringRef> OutputFileOrErr =
          sycl::runCompile(*WrapperFileOrErr, Args);
      if (!OutputFileOrErr)
        return OutputFileOrErr.takeError();
      WrappedOutput.push_back(*OutputFileOrErr);
    }
  }

  for (auto &[Kind, Input] : Images) {
    if (Kind == OFK_SYCL && !EmitFatbinOnly)
      continue;
    OffloadKind WrapperKind = usesLLVMOffloadWrapper(Input) ? OFK_OpenMP : Kind;
    // We sort the entries before bundling so they appear in a deterministic
    // order in the final binary.
    llvm::sort(Input, [](OffloadingImage &A, OffloadingImage &B) {
      StringRef TripleA = A.StringData.lookup("triple");
      StringRef TripleB = B.StringData.lookup("triple");
      StringRef ArchA = A.StringData.lookup("arch");
      StringRef ArchB = B.StringData.lookup("arch");
      if (TripleA != TripleB)
        return TripleA > TripleB;
      if (ArchA != ArchB)
        return ArchA > ArchB;
      StringRef CodeA = A.StringData.lookup("code");
      StringRef CodeB = B.StringData.lookup("code");
      if (CodeA != CodeB)
        return CodeA > CodeB;
      return A.TheOffloadKind < B.TheOffloadKind;
    });
    if (Kind == OFK_SYCL) {
      // Keep a valid container when post-link removes all device images.
      if (Input.empty()) {
        offloading::SYCLImage EmptyImage(MemoryBuffer::getMemBuffer(""),
                                         util::PropertySetRegistry(), "");
        OffloadingImage &TheImage = Input.emplace_back();
        TheImage.TheImageKind = IMG_Object;
        TheImage.TheOffloadKind = OFK_SYCL;
        offloading::addSYCLImageStrings(EmptyImage, TheImage.StringData,
                                        SYCLImageStringSaver);
        TheImage.Image = std::move(EmptyImage.Image);
      }
      // Package all post-link images into a single offload container.
      SmallString<0> Buffer = OffloadBinary::write(Input);
      auto FOBOrErr = FileOutputBuffer::create(ExecutableName, Buffer.size());
      if (!FOBOrErr)
        return FOBOrErr.takeError();
      llvm::copy(Buffer, (*FOBOrErr)->getBufferStart());
      if (Error E = (*FOBOrErr)->commit())
        return std::move(E);
      continue;
    }

    auto BundledImagesOrErr = bundleLinkedOutput(Input, Args, WrapperKind);
    if (!BundledImagesOrErr)
      return BundledImagesOrErr.takeError();

    if (EmitFatbinOnly) {
      if (BundledImagesOrErr->size() != 1)
        return createStringError(
            "Expected a single bundled image for direct fat binary output");

      Expected<std::unique_ptr<FileOutputBuffer>> FOBOrErr =
          FileOutputBuffer::create(
              ExecutableName, BundledImagesOrErr->front()->getBufferSize());
      if (!FOBOrErr)
        return FOBOrErr.takeError();
      std::unique_ptr<FileOutputBuffer> FOB = std::move(*FOBOrErr);
      llvm::copy(BundledImagesOrErr->front()->getBuffer(),
                 FOB->getBufferStart());
      if (Error E = FOB->commit())
        return std::move(E);

      continue;
    }

    auto OutputOrErr = wrapDeviceImages(*BundledImagesOrErr, Args, WrapperKind);
    if (!OutputOrErr)
      return OutputOrErr.takeError();
    WrappedOutput.push_back(*OutputOrErr);
  }
  return WrappedOutput;
}

std::optional<std::string> findFile(StringRef Dir, StringRef Root,
                                    const Twine &Name) {
  SmallString<128> Path;
  if (Dir.starts_with("="))
    sys::path::append(Path, Root, Dir.substr(1), Name);
  else
    sys::path::append(Path, Dir, Name);

  if (sys::fs::exists(Path))
    return static_cast<std::string>(Path);
  return std::nullopt;
}

std::optional<std::string>
findFromSearchPaths(StringRef Name, StringRef Root,
                    ArrayRef<StringRef> SearchPaths) {
  for (StringRef Dir : SearchPaths)
    if (std::optional<std::string> File = findFile(Dir, Root, Name))
      return File;
  return std::nullopt;
}

std::optional<std::string>
searchLibraryBaseName(StringRef Name, StringRef Root,
                      ArrayRef<StringRef> SearchPaths,
                      const llvm::Triple &HostTriple) {
  SmallVector<std::string> Candidates;
  if (HostTriple.isOSWindows())
    Candidates = {"lib" + Name.str() + ".dll.a", Name.str() + ".dll.a",
                  "lib" + Name.str() + ".a", Name.str() + ".lib"};
  else if (HostTriple.isOSBinFormatMachO())
    Candidates = {"lib" + Name.str() + ".tbd", "lib" + Name.str() + ".dylib",
                  "lib" + Name.str() + ".so", "lib" + Name.str() + ".a"};
  else
    Candidates = {"lib" + Name.str() + ".so", "lib" + Name.str() + ".a"};

  for (StringRef Dir : SearchPaths)
    for (StringRef Candidate : Candidates)
      if (std::optional<std::string> File = findFile(Dir, Root, Candidate))
        return File;
  return std::nullopt;
}

/// Search for static libraries in the linker's library path given input like
/// `-lfoo` or `-l:libfoo.a`.
std::optional<std::string> searchLibrary(StringRef Input, StringRef Root,
                                         ArrayRef<StringRef> SearchPaths,
                                         const llvm::Triple &HostTriple) {
  if (Input.starts_with(":"))
    return findFromSearchPaths(Input.drop_front(), Root, SearchPaths);
  if (Input.ends_with(".lib"))
    return findFromSearchPaths(Input, Root, SearchPaths);
  return searchLibraryBaseName(Input, Root, SearchPaths, HostTriple);
}

/// Search for an input file given by name, e.g. `foo.lib`. COFF linkers use
/// this in place of `-lfoo` and look it up in \p SearchPaths.
std::optional<std::string> searchInput(StringRef Input, StringRef Root,
                                       ArrayRef<StringRef> SearchPaths) {
  if (sys::fs::exists(Input))
    return std::string(Input);
  return findFromSearchPaths(Input, Root, SearchPaths);
}

/// In verbose mode we need to replay the extracted files so the user can
/// reproduce the generated. This only prints the steps that would result in the
/// same output files given the input.
Error emitExtractCommands(
    ArrayRef<SmallVector<OffloadFile>> InputsForTarget,
    const DenseMap<StringRef, StringRef> &SourceForImage) {
  Expected<std::string> OffloadBinaryPath = findProgram(
      "llvm-offload-binary", {getExecutableDir("llvm-offload-binary")});
  if (!OffloadBinaryPath)
    return OffloadBinaryPath.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  MapVector<StringRef, SmallVector<StringRef>> Commands;
  DenseSet<StringRef> Seen;
  // Filter on an empty "code" only if some image has one, so that an image
  // without "code" does not also match one with it for the same architecture.
  bool AnyCode = llvm::any_of(InputsForTarget, [](const auto &Input) {
    return llvm::any_of(Input, [](const OffloadFile &File) {
      return !File.getBinary()->getString("code").empty();
    });
  });
  for (const auto &Input : InputsForTarget) {
    for (const OffloadFile &File : Input) {
      const OffloadBinary &Binary = *File.getBinary();
      StringRef Identifier = Binary.getMemoryBufferRef().getBufferIdentifier();
      StringRef Source = SourceForImage.lookup(Identifier);
      if (Source.empty())
        Source = Identifier;

      auto OutputOrErr = createOutputFile(getExtractedFileName(Binary), "o");
      if (!OutputOrErr)
        return OutputOrErr.takeError();

      std::string ImageArg =
          ("--image=kind=" + getOffloadKindName(Binary.getOffloadKind()) +
           ",triple=" + Binary.getTriple())
              .str();
      if (!Binary.getArch().empty())
        ImageArg += (",arch=" + Binary.getArch()).str();
      SmallVector<StringRef> Devices = getCodeDevices(Binary);
      if (Devices.empty() && AnyCode)
        ImageArg += ",code=";
      for (StringRef Device : Devices)
        ImageArg += (",code=" + Device).str();
      file_magic Magic;
      if (!identify_magic(Source, Magic) && Magic == file_magic::archive)
        ImageArg += (",member=" + sys::path::filename(Identifier)).str();
      ImageArg += (",file=" + *OutputOrErr).str();

      // Shared images only need to be extracted once per source.
      StringRef SavedImage = Saver.save(ImageArg);
      if (!Seen.insert(Saver.save(Source + "\x01" + SavedImage)).second)
        continue;
      Commands[Source].push_back(SavedImage);
    }
  }

  for (const auto &[Source, Images] : Commands) {
    SmallVector<StringRef> CmdArgs = {*OffloadBinaryPath, Source};
    llvm::append_range(CmdArgs, Images);
    printCommands(CmdArgs);
  }
  return Error::success();
}

/// Extract the offload binaries embedded in the single host object \p Buffer
/// into \p Binaries. If any were found, also record the object's undefined
/// __sycl_registerlib_<unique_identifier> references in SYCLRegisterLibFuncMap
/// for the triple, arch and code of each of those binaries.
static Error extractOffloadBinariesAndRegisterLibSymbolsFromObject(
    MemoryBufferRef Buffer, llvm::SmallVectorImpl<OffloadFile> &Binaries) {
  size_t OldNumBinaries = Binaries.size();
  if (Error Err = extractOffloadBinaries(Buffer, Binaries)) {
    // The SYCL pipeline embeds raw bitcode in .llvm.offloading sections
    // which is not in OffloadBinary format. Consume the parse error and
    // fall through to the SYCL bundled objects extraction path.
    consumeError(std::move(Err));
  }
  // No need to process the symbols if the object contains no device code.
  if (OldNumBinaries == Binaries.size())
    return Error::success();
  LLVMContext Context;
  static constexpr StringRef SYCLRegisterLibPrefix = "__sycl_registerlib_";
  Expected<std::unique_ptr<SymbolicFile>> ObjOrErr =
      SymbolicFile::createSymbolicFile(Buffer, file_magic::unknown, &Context);
  if (!ObjOrErr) {
    // Not something we can read symbols from; ignore it.
    consumeError(ObjOrErr.takeError());
    return Error::success();
  }
  SmallSet<std::string, 4> FuncNames;
  for (const BasicSymbolRef &Sym : (*ObjOrErr)->symbols()) {
    Expected<uint32_t> FlagsOrErr = Sym.getFlags();
    if (!FlagsOrErr)
      return FlagsOrErr.takeError();
    std::string Name;
    llvm::raw_string_ostream OS(Name);
    if (Error Err = Sym.printName(OS))
      return Err;
    if (!StringRef(Name).starts_with(SYCLRegisterLibPrefix))
      continue;
    if (*FlagsOrErr & SymbolRef::SF_Undefined)
      FuncNames.insert(Name);
  }
  if (FuncNames.empty())
    return Error::success();
  for (size_t Idx = OldNumBinaries; Idx < Binaries.size(); Idx++) {
    const OffloadFile &Binary = Binaries[Idx];
    std::string Triple = Binary.getBinary()->getTriple().str();
    std::string Arch = Binary.getBinary()->getArch().str();
    std::string Code = Binary.getBinary()->getString("code").str();
    SYCLRegisterLibFuncMap[{Triple, Arch, Code}].insert(FuncNames.begin(),
                                                        FuncNames.end());
  }
  return Error::success();
}

/// Extract the offload binaries embedded in the host input \p Buffer into
/// \p Binaries. For each host object, or each
/// member of a static archive, that contains device code, also record its
/// undefined __sycl_registerlib_<unique_identifier> references in the global
/// SYCLRegisterLibFuncMap.
static Error extractOffloadBinariesAndRegisterLibSymbols(
    MemoryBufferRef Buffer, llvm::SmallVectorImpl<OffloadFile> &Binaries) {
  switch (identify_magic(Buffer.getBuffer())) {
  case file_magic::elf_relocatable:
  case file_magic::coff_object:
  case file_magic::bitcode:
    if (Error Err = extractOffloadBinariesAndRegisterLibSymbolsFromObject(
            Buffer, Binaries))
      return Err;
    break;
  case file_magic::archive: {
    Expected<std::unique_ptr<object::Archive>> ArOrErr =
        object::Archive::create(Buffer);
    if (!ArOrErr)
      return ArOrErr.takeError();
    Error Err = Error::success();
    for (const object::Archive::Child &Child : (*ArOrErr)->children(Err)) {
      Expected<MemoryBufferRef> ChildBufOrErr = Child.getMemoryBufferRef();
      if (!ChildBufOrErr)
        return ChildBufOrErr.takeError();
      if (Error E = extractOffloadBinariesAndRegisterLibSymbolsFromObject(
              *ChildBufOrErr, Binaries))
        return E;
    }
    if (Err)
      return Err;
    break;
  }
  default:
    if (Error Err = extractOffloadBinaries(Buffer, Binaries)) {
      // The SYCL pipeline embeds raw bitcode in .llvm.offloading sections
      // which is not in OffloadBinary format. Consume the parse error and
      // fall through to the SYCL bundled objects extraction path.
      consumeError(std::move(Err));
    }
    break;
  }
  return Error::success();
}

/// Search the input files and libraries for embedded device offloading code
/// and add it to the list of files to be linked. Files coming from static
/// libraries are only added to the input if they are used by an existing
/// input file. Returns a list of input files intended for a single linking job.
Expected<SmallVector<SmallVector<OffloadFile>>>
getDeviceInput(const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("ExtractDeviceCode");

  // Skip all the input if the user is overriding the output.
  if (Args.hasArg(OPT_override_image))
    return SmallVector<SmallVector<OffloadFile>>();

  const llvm::Triple HostTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  StringRef Root = Args.getLastArgValue(OPT_sysroot_EQ);
  SmallVector<StringRef> LibraryPaths;
  for (const opt::Arg *Arg : Args.filtered(OPT_library_path, OPT_libpath))
    LibraryPaths.push_back(Arg->getValue());

  // Only `link.exe` style linkers search for their input files.
  SmallVector<StringRef> InputPaths;
  for (const opt::Arg *Arg : Args.filtered(OPT_libpath))
    InputPaths.push_back(Arg->getValue());

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  // ld64 also searches its default library paths under each -syslibroot.
  for (StringRef Dir : {"/usr/lib", "/usr/local/lib"})
    for (const opt::Arg *Arg : Args.filtered(OPT_syslibroot))
      LibraryPaths.push_back(Saver.save(Twine(Arg->getValue()) + Dir));

  // The targets to link the device code from SYCLBIN input files for.
  auto SYCLBINLinkTargetsOrErr = sycl::getSYCLBINLinkTargets(Args);
  if (!SYCLBINLinkTargetsOrErr)
    return SYCLBINLinkTargetsOrErr.takeError();
  SmallVector<sycl::SYCLBINLinkTarget> &SYCLBINLinkTargets =
      *SYCLBINLinkTargetsOrErr;
  BitVector CoveredSYCLBINLinkTargets(SYCLBINLinkTargets.size());
  sycl::SYCLBINSymbols Symbols;

  // Try to extract device code from the linker input files.
  bool WholeArchive = Args.hasArg(OPT_wholearchive_flag);
  SmallVector<OffloadFile> ObjectFilesToExtract;
  SmallVector<OffloadFile> ArchiveFilesToExtract;
  DenseMap<StringRef, StringRef> SourceForImage;
  for (const opt::Arg *Arg :
       Args.filtered(OPT_INPUT, OPT_library, OPT_wholearchive_file,
                     OPT_whole_archive, OPT_no_whole_archive)) {
    if (Arg->getOption().matches(OPT_whole_archive) ||
        Arg->getOption().matches(OPT_no_whole_archive)) {
      WholeArchive = Arg->getOption().matches(OPT_whole_archive);
      continue;
    }

    std::optional<std::string> Filename =
        Arg->getOption().matches(OPT_library)
            ? searchLibrary(Arg->getValue(), Root, LibraryPaths, HostTriple)
            : searchInput(Arg->getValue(), Root, InputPaths);

    if (!Filename && Arg->getOption().matches(OPT_library))
      return createStringError("unable to find library -l%s", Arg->getValue());

    if (!Filename || !sys::fs::exists(*Filename) ||
        sys::fs::is_directory(*Filename))
      continue;

    // Unlike `--whole-archive`, `/wholearchive:` applies to a single library.
    bool ExtractWholeArchive =
        WholeArchive || Arg->getOption().matches(OPT_wholearchive_file);

    ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
        MemoryBuffer::getFile(*Filename);
    if (std::error_code EC = BufferOrErr.getError())
      return createFileError(*Filename, EC);

    MemoryBufferRef Buffer = **BufferOrErr;
    if (identify_magic(Buffer.getBuffer()) == file_magic::elf_shared_object)
      continue;
    SmallVector<OffloadFile> Binaries;
    size_t OldSize = Binaries.size();
    if (Error Err =
            extractOffloadBinariesAndRegisterLibSymbols(Buffer, Binaries))
      return std::move(Err);
    if (Binaries.size() == OldSize) {
      if (Error Err = sycl::extractBundledObjects(*Filename, Args, Binaries))
        return std::move(Err);
    }
    if (Error Err = sycl::unpackSYCLBINFiles(*Filename, SYCLBINLinkTargets,
                                             CoveredSYCLBINLinkTargets, Symbols,
                                             Binaries))
      return std::move(Err);

    for (auto &Binary : Binaries) {
      if (Verbose && SaveTemps)
        SourceForImage.try_emplace(
            Binary.getBinary()->getMemoryBufferRef().getBufferIdentifier(),
            Saver.save(StringRef(*Filename)));
      if (identify_magic(Buffer.getBuffer()) == file_magic::archive &&
          !ExtractWholeArchive)
        ArchiveFilesToExtract.emplace_back(std::move(Binary));
      else
        ObjectFilesToExtract.emplace_back(std::move(Binary));
    }
  }

  if (LinkingSYCLBINFiles) {
    for (const auto &[I, Target] : llvm::enumerate(SYCLBINLinkTargets))
      if (!CoveredSYCLBINLinkTargets.test(I))
        return createStringError(
            "none of the SYCLBIN files being linked contain device code "
            "that can be linked for target '%s'",
            Target.TheTriple.str().c_str());
    if (Error Err = sycl::checkForUndefinedSYCLBINSymbols(Symbols))
      return std::move(Err);
  }

  // Handle the most specific target-ids first so a generic input merges last.
  llvm::stable_sort(ObjectFilesToExtract,
                    [](const OffloadFile &A, const OffloadFile &B) {
                      return A.getBinary()->getArch().count(':') >
                             B.getBinary()->getArch().count(':');
                    });

  // Link all standard input files and update the list of symbols.
  MapVector<OffloadFile::TargetID, SmallVector<OffloadFile, 0>> InputFiles;
  for (OffloadFile &Binary : ObjectFilesToExtract) {
    if (!Binary.getBinary())
      continue;

    OffloadFile::TargetID Target = Binary;
    SmallVector<OffloadFile::TargetID> CompatibleTargets;
    for (const auto &[ID, Input] : InputFiles)
      if (object::areTargetsEquivalent(Target, ID))
        CompatibleTargets.emplace_back(ID);

    // Seed a new image when no existing target can provide for this input.
    if (CompatibleTargets.empty())
      CompatibleTargets.emplace_back(Target);

    for (const auto &[Index, ID] : llvm::enumerate(CompatibleTargets)) {
      // If another target needs this binary it must be copied instead.
      if (Index == CompatibleTargets.size() - 1)
        InputFiles[ID].emplace_back(std::move(Binary));
      else
        InputFiles[ID].emplace_back(Binary.copy());
    }
  }

  llvm::DenseSet<StringRef> ShouldExtract;
  for (StringRef Arg : Args.getAllArgValues(OPT_should_extract))
    ShouldExtract.insert(Saver.save(Arg));

  // When no other input provides SYCL device code, such as when SYCL sources
  // are compiled with -fsycl-host-only, SYCL device code from archives is
  // extracted. Device code of other offload kinds does not affect this.
  bool ExtractSYCLFromArchives =
      llvm::none_of(InputFiles, [](const auto &Entry) {
        return llvm::any_of(Entry.second, [](const OffloadFile &File) {
          return File.getBinary()->getOffloadKind() == OFK_SYCL;
        });
      });

  // We only extract archive members from the fat binary if we find a used or
  // requested target. Unlike normal static archive handling, we just extract
  // every object file contained in the archive.
  for (OffloadFile &Binary : ArchiveFilesToExtract) {
    if (!Binary.getBinary())
      continue;

    SmallVector<OffloadFile::TargetID> CompatibleTargets = {Binary};
    for (const auto &[ID, Input] : InputFiles)
      if (OffloadFile::TargetID(Binary) != ID &&
          object::areTargetsCompatible(Binary, ID))
        CompatibleTargets.emplace_back(ID);

    for (const auto &[Index, ID] : llvm::enumerate(CompatibleTargets)) {
      // Only extract if we have an object matching this target or it
      // was specifically requested.
      if (!InputFiles.count(ID) && !ShouldExtract.contains(ID.Arch) &&
          !(ExtractSYCLFromArchives &&
            Binary.getBinary()->getOffloadKind() == OFK_SYCL))
        continue;

      // If another target needs this binary it must be copied instead.
      if (Index == CompatibleTargets.size() - 1)
        InputFiles[ID].emplace_back(std::move(Binary));
      else
        InputFiles[ID].emplace_back(Binary.copy());
    }
  }

  SmallVector<SmallVector<OffloadFile>> InputsForTarget;
  for (auto &[ID, Input] : InputFiles)
    InputsForTarget.emplace_back(std::move(Input));

  if (Verbose && SaveTemps)
    if (Error Err = emitExtractCommands(InputsForTarget, SourceForImage))
      return std::move(Err);

  return std::move(InputsForTarget);
}

} // namespace

int main(int Argc, char **Argv) {
  InitLLVM X(Argc, Argv);
  InitializeAllTargetInfos();
  InitializeAllTargets();
  InitializeAllTargetMCs();
  InitializeAllAsmParsers();
  InitializeAllAsmPrinters();

  LinkerExecutable = Argv[0];
  sys::PrintStackTraceOnErrorSignal(Argv[0]);

  const OptTable &Tbl = getOptTable();
  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  Visibility VisibilityMask;
  auto Args = parseWrapperArgs(Argc, Argv, Saver, &VisibilityMask);

  if (Args.hasArg(OPT_help) || Args.hasArg(OPT_help_hidden)) {
    Tbl.printHelp(
        outs(),
        "clang-linker-wrapper [options] -- <options to pass to the linker>",
        "\nA wrapper utility over the host linker. It scans the input files\n"
        "for sections that require additional processing prior to linking.\n"
        "It will then transparently pass all arguments and input to the\n"
        "specified host linker to create the final binary.\n",
        Args.hasArg(OPT_help_hidden), Args.hasArg(OPT_help_hidden),
        Visibility(VisibilityMask | LLVMOption));
    return EXIT_SUCCESS;
  }
  if (Args.hasArg(OPT_version)) {
    printVersion(outs());
    return EXIT_SUCCESS;
  }

  // This forwards '-mllvm' arguments to LLVM if present.
  SmallVector<const char *> LLVMArgv;
  for (const opt::Arg *Arg : Args.filtered(OPT_mllvm))
    LLVMArgv.push_back(Arg->getValue());
  for (const opt::Arg *Arg : Args.filtered(OPT_offload_opt_eq_minus))
    LLVMArgv.push_back(Arg->getValue());
  unsigned MissingIndex, MissingCount;
  InputArgList LLVMArgs = Tbl.ParseArgs(LLVMArgv, MissingIndex, MissingCount,
                                        Visibility(LLVMOption));
  if (MissingCount)
    reportError(createStringError(LLVMArgs.getArgString(MissingIndex) +
                                  Twine(": missing argument")));
  SmallVector<const char *> NewArgv = {Argv[0]};
  for (const opt::Arg *Arg : LLVMArgs.filtered(OPT_UNKNOWN, OPT_INPUT))
    NewArgv.push_back(Arg->getValue());
  cl::LibraryOptionsContext LibraryOptions;
  cl::parseCommandLineOptions(LibraryOptions, NewArgv);

  Verbose = Args.hasArg(OPT_verbose);
  DryRun = Args.hasArg(OPT_dry_run);
  SaveTemps = Args.hasArg(OPT_save_temps);
  CudaBinaryPath = Args.getLastArgValue(OPT_cuda_path_EQ).str();
  CanonicalPrefixes = !Args.hasArg(OPT_no_canonical_prefixes);

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  if (Args.hasArg(OPT_o))
    ExecutableName = Args.getLastArgValue(OPT_o, "a.out");
  else if (Args.hasArg(OPT_out))
    ExecutableName = Args.getLastArgValue(OPT_out, "a.exe");
  else
    ExecutableName = Triple.isOSWindows() ? "a.exe" : "a.out";

  parallel::strategy = hardware_concurrency(1);
  if (auto *Arg = Args.getLastArg(OPT_wrapper_jobs)) {
    StringRef Val = Arg->getValue();
    if (Val.equals_insensitive("jobserver"))
      parallel::strategy = jobserver_concurrency();
    else {
      unsigned Threads = 0;
      if (!llvm::to_integer(Val, Threads) || Threads == 0)
        reportError(createStringError(
            "%s: expected a positive integer or 'jobserver', got '%s'",
            Arg->getSpelling().data(), Val.data()));
      else
        parallel::strategy = hardware_concurrency(Threads);
    }
  }

  if (Args.hasArg(OPT_wrapper_time_trace_eq)) {
    unsigned Granularity;
    if (Args.getLastArgValue(OPT_wrapper_time_trace_granularity, "500")
            .getAsInteger(10, Granularity))
      reportError(
          createStringError("invalid value for time trace granularity"));
    timeTraceProfilerInitialize(Granularity, Argv[0]);
  }

  UseSYCLPostLinkTool = Args.hasFlag(OPT_use_sycl_post_link_tool,
                                     OPT_no_use_sycl_post_link_tool, true);
  if (!UseSYCLPostLinkTool && Args.hasArg(OPT_use_sycl_post_link_tool))
    reportError(createStringError("-use-sycl-post-link-tool and "
                                  "-no-use-sycl-post-link-tool options can't "
                                  "be used together."));

  if (Arg *SYCLBINArg = Args.getLastArg(OPT_syclbin_EQ)) {
    OutputSYCLBIN = true;
    auto MaybeSYCLBINState =
        llvm::StringSwitch<std::optional<SYCLBIN::BundleState>>(
            SYCLBINArg->getValue())
            .Case("input", SYCLBIN::BundleState::Input)
            .Case("object", SYCLBIN::BundleState::Object)
            .Case("executable", SYCLBIN::BundleState::Executable)
            .Default(std::nullopt);

    if (MaybeSYCLBINState)
      SYCLBINState = *MaybeSYCLBINState;
    else
      reportError(
          createStringError("Invalid argument for -syclbin (" +
                            StringRef{SYCLBINArg->getValue()} +
                            "). Must be either input, object or executable."));
  }

  if (OutputSYCLBIN && Args.hasArg(OPT_sycl_embed_ir))
    reportError(createStringError(
        "-sycl-embed_ir and -syclbin can't be used together."));

  if (Args.hasArg(OPT_sycl_module_split_mode_EQ)) {
    if (UseSYCLPostLinkTool)
      reportError(createStringError(
          "-sycl-module-split-mode should be used with "
          "the -no-use-sycl-post-link-tool command line option."));

    StringRef StrMode = Args.getLastArgValue(OPT_sycl_module_split_mode_EQ);
    SYCLModuleSplitMode = module_split::convertStringToSplitMode(StrMode);
    if (!SYCLModuleSplitMode)
      reportError(createStringError(
          inconvertibleErrorCode(),
          formatv("sycl-module-split-mode value isn't recognized: {0}",
                  StrMode)));
  } else
    SYCLModuleSplitMode = module_split::IRSplitMode::SPLIT_NONE;

  if (Args.hasArg(OPT_sycl_dump_device_code_EQ)) {
    Arg *A = Args.getLastArg(OPT_sycl_dump_device_code_EQ);
    OffloadImageDumpDir = A->getValue();
    if (OffloadImageDumpDir.empty())
      sys::path::native(OffloadImageDumpDir = "./");
    else
      OffloadImageDumpDir.append(sys::path::get_separator());
  }

  {
    llvm::TimeTraceScope TimeScope("Execute linker wrapper");

    // Extract the device input files stored in the host fat binary.
    auto DeviceInputFiles = getDeviceInput(Args);
    if (!DeviceInputFiles)
      reportError(DeviceInputFiles.takeError());

    // Check if we should emit fat binary directly without wrapping or host
    // linking.
    bool EmitFatbinOnly = Args.hasArg(OPT_emit_fatbin_only);

    // Link and process the device images. The function may emit a direct fat
    // binary if --emit-fatbin-only is specified.
    auto FilesOrErr = linkAndWrapDeviceFiles(*DeviceInputFiles, Args, Argv,
                                             Argc, EmitFatbinOnly);
    if (!FilesOrErr)
      reportError(FilesOrErr.takeError());

    if (OutputSYCLBIN) {
      if (Error Err = sycl::mergeSYCLBIN(*FilesOrErr, Args))
        reportError(std::move(Err));
    } else if (!EmitFatbinOnly) {
      // Fatbin-only output has already been written by linkAndWrapDeviceFiles.
      if (Args.hasArg(OPT_sycl_device_link)) {
        // Skip host linker if --sycl-device-link option is set.
        // Just copy the output of device linking and wrapping action.
        if (FilesOrErr->empty()) {
          auto OutputFile = emitEmptySYCLWrapperObject(Args);
          if (!OutputFile)
            reportError(OutputFile.takeError());
          FilesOrErr->push_back(*OutputFile);
        }
        if (FilesOrErr->size() != 1)
          reportError(createStringError(
              "Expect single output from the device linker."));
        if (Error Err = sycl::copyFileToFinalExecutable((*FilesOrErr)[0], Args))
          reportError(std::move(Err));
      } else {
        // Run the host linking job with the rendered arguments.
        if (Error Err = runLinker(*FilesOrErr, Args))
          reportError(std::move(Err));
      }
    }
  }

  if (const opt::Arg *Arg = Args.getLastArg(OPT_wrapper_time_trace_eq)) {
    if (Error Err = timeTraceProfilerWrite(Arg->getValue(), ExecutableName))
      reportError(std::move(Err));
    timeTraceProfilerCleanup();
  }

  // Remove the temporary files created.
  if (!SaveTemps)
    for (const auto &TempFile : TempFiles)
      if (std::error_code EC = sys::fs::remove(TempFile))
        reportError(createFileError(TempFile, EC));
  return EXIT_SUCCESS;
}
