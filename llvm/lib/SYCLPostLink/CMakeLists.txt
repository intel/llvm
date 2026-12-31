add_llvm_component_library(LLVMSYCLPostLink
  ComputeModuleRuntimeInfo.cpp
  ESIMDPostSplitProcessing.cpp
  ModuleSplitter.cpp
  PerTargetProperties.cpp
  SanitizerPostSplitProcessing.cpp
  SpecializationConstants.cpp
  SYCLPostLink.cpp
  Utils.cpp

  ADDITIONAL_HEADER_DIRS
  ${LLVM_MAIN_INCLUDE_DIR}/llvm/SYCLPostLink

  DEPENDS
  intrinsics_gen
  LLVMDemangle
  LLVMTransformUtils

  LINK_LIBS
  LLVMDemangle
  LLVMTargetParser
  LLVMTransformUtils
  LLVMSYCLLowerIR

  LINK_COMPONENTS
  Analysis
  BitWriter
  Core
  Demangle
  InstCombine
  IRPrinter
  Linker
  Passes
  ScalarOpts
  Support
  ipo
  )
