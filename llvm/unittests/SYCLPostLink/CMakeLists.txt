set(LLVM_LINK_COMPONENTS
  Support
  SYCLPostLink
  )

add_llvm_unittest(SYCLPostLinkTests
  PerTargetPropertiesTest.cpp
  )
