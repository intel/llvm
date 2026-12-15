// In --offload-arch mode the default is non-rdc. The compiler defines
// SYCL_EXTERNAL only when rdc is on, so without -fsycl-rdc it must be
// undefined, and a kernel cannot call a function from another translation
// unit.

// XFAIL: *
// XFAIL-TRACKER: CMPLRLLVM-79718
// --offload-arch does not default to non-rdc yet.

// RUN: %{igca} --offload-arch=igca_10 -fsyntax-only %s
// RUN: %{igca} --offload-arch=igca_10 -fsycl-rdc -DRDC -fsyntax-only %s

#include <sycl/detail/core.hpp>

#if defined(RDC) && !defined(SYCL_EXTERNAL)
#error "SYCL_EXTERNAL must be defined with -fsycl-rdc"
#endif
#if !defined(RDC) && defined(SYCL_EXTERNAL)
#error "non-rdc must be the default with --offload-arch"
#endif

int main() {}
