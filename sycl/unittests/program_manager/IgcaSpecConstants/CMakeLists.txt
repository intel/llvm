# Uses its own test binary: the registered AOT images would otherwise be
# picked up by other tests that use the kernel bundle API.
add_sycl_unittest(IgcaSpecConstantsTests OBJECT
  IgcaSpecConstants.cpp
)
