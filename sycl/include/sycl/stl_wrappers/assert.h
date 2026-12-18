//== ----------------<assert.h> wrapper around STL--------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Must not be guarded. C++ standard says the macro assert is redefined
// according to the current state of NDEBUG each time that <assert.h> is
// included.

#if defined(__has_include_next)
#include_next <assert.h>
#else
#include <../ucrt/assert.h>
#endif

extern "C++" {
#ifdef __SYCL_DEVICE_ONLY__
#include <sycl/__spirv/spirv_vars.hpp>

// Device assertions on Windows do not work properly so we define these wrappers
// around the STL assertion headers cassert and assert.h where we redefine
// the assert macro to call __devicelib_assert_fail directly and bypass
// _wassert. NVPTX and AMDGCN provide their own native assertion paths.
// Native CPU uses the same wrapper on all host platforms so that device
// assertions reach its __devicelib_assert_fail implementation.
#if defined(assert) &&                                                         \
    ((defined(_WIN32) && !defined(__NVPTX__) && !defined(__AMDGCN__)) ||       \
     defined(__SYCL_NATIVE_CPU__))
extern "C" __DPCPP_SYCL_EXTERNAL void
__devicelib_assert_fail(const char *, const char *, int32_t, const char *,
                        uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                        uint64_t);
#undef assert
#if defined(NDEBUG)
#define assert(e) ((void)0)
#else
// The function name must mirror the host assert, or kernel lambda captures can
// differ between host and device: in a generic lambda __PRETTY_FUNCTION__ is
// dependent, so clang conservatively captures constexpr locals named in `e`.
// The UCRT assert passes no function name, glibc passes __PRETTY_FUNCTION__.
#if defined(_WIN32)
#define __SYCL_ASSERT_FUNCTION nullptr
#else
#define __SYCL_ASSERT_FUNCTION __PRETTY_FUNCTION__
#endif
#define assert(e)                                                              \
  ((e) ? void(0)                                                               \
       : __devicelib_assert_fail(#e, __FILE__, __LINE__,                       \
                                 __SYCL_ASSERT_FUNCTION,                       \
                                 __spirv_BuiltInGlobalInvocationId(0),         \
                                 __spirv_BuiltInGlobalInvocationId(1),         \
                                 __spirv_BuiltInGlobalInvocationId(2),         \
                                 __spirv_BuiltInLocalInvocationId(0),          \
                                 __spirv_BuiltInLocalInvocationId(1),          \
                                 __spirv_BuiltInLocalInvocationId(2)))
#endif
#endif
#endif
}
