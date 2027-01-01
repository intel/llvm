//==------------------- memops2d_utils.hpp ---------------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <vector>

#include <sycl/backend.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/memcpy2d.hpp>
#include <sycl/usm.hpp>

// Experiment C (#23392): diagnostic native-wait path. Only pulled in when
// MEMOPS2D_NATIVE_WAIT_LINKED is defined, i.e. only by the .cpp files that
// REQUIRE level_zero_dev_kit and link ze_loader via %level_zero_options;
// every other memops2d test must not need Level Zero at link time.
#ifdef MEMOPS2D_NATIVE_WAIT_LINKED
#include <level_zero/ze_api.h>
#endif

using namespace sycl;

enum OperationPath { Expanded, ExpandedDependsOn, ShortcutEventList };

enum Alloc {
  Device = (int)usm::alloc::device,
  Host = (int)usm::alloc::host,
  Shared = (int)usm::alloc::shared,
  DirectHost
};

std::string operationPathToString(OperationPath PathKind) {
  switch (PathKind) {
  case Expanded:
    return "no shortcut and no depends_on";
  case ExpandedDependsOn:
    return "no shortcut";
  case ShortcutEventList:
    return "shortcut with dependency event list";
  default:
    return "UNKNOWN";
  }
}

std::string allocTypeToString(Alloc AllocKind) {
  switch (AllocKind) {
  case Alloc::Device:
    return "device USM allocation";
  case Alloc::Host:
    return "host USM allocation";
  case Alloc::Shared:
    return "shared USM allocation";
  case Alloc::DirectHost:
    return "direct host allocation";
  default:
    return "UNKNOWN";
  }
}

template <typename T, Alloc AllocKind> T *allocate(size_t N, sycl::queue &Q) {
  switch (AllocKind) {
  case Alloc::Device:
  case Alloc::Host:
  case Alloc::Shared:
    return sycl::malloc<T>(N, Q, (usm::alloc)AllocKind);
  case Alloc::DirectHost:
    return (T *)malloc(N * sizeof(T));
  default:
    return nullptr;
  }
}

template <Alloc AllocKind> void free(void *Ptr, sycl::queue &Q) {
  switch (AllocKind) {
  case Alloc::Device:
  case Alloc::Host:
  case Alloc::Shared:
    sycl::free(Ptr, Q);
    return;
  case Alloc::DirectHost:
    free(Ptr);
    return;
  default:
    return;
  }
}

template <Alloc AllocKind, typename T>
sycl::event fill(sycl::queue &Q, void *ptr, const T &pattern, size_t count) {
  switch (AllocKind) {
  case Alloc::Device:
  case Alloc::Shared:
    return Q.fill(ptr, pattern, count);
  case Alloc::Host:
  case Alloc::DirectHost:
    std::fill(static_cast<T *>(ptr), static_cast<T *>(ptr) + count, pattern);
    return sycl::event();
  default:
    return sycl::event();
  }
}

template <Alloc AllocKind>
sycl::event memset(sycl::queue &Q, void *ptr, int value, size_t numBytes) {
  return fill<AllocKind, uint8_t>(Q, ptr, (uint8_t)value, numBytes);
}

template <Alloc AllocKind, typename T, typename Functor>
sycl::event fill_with(sycl::queue &Q, T *ptr, size_t count, Functor func) {
  switch (AllocKind) {
  case Alloc::Device:
  case Alloc::Shared:
    return Q.parallel_for(count, [=](item<1> Id) { ptr[Id] = func(Id[0]); });
  case Alloc::Host:
  case Alloc::DirectHost:
    for (size_t I = 0; I < count; ++I)
      ptr[I] = func(I);
    return sycl::event();
  default:
    return sycl::event();
  }
}

template <Alloc SrcAllocKind, typename T>
sycl::event copy_to_host(sycl::queue &Q, T *src_ptr, T *host_dst_ptr,
                         size_t count) {
  switch (SrcAllocKind) {
  case Alloc::Device:
  case Alloc::Shared:
    return Q.copy(src_ptr, host_dst_ptr, count);
  case Alloc::Host:
  case Alloc::DirectHost:
    std::copy(src_ptr, src_ptr + count, host_dst_ptr);
    return sycl::event();
  default:
    return sycl::event();
  }
}

struct TestStruct {
  int a;
  char b;

  bool operator==(const TestStruct &RHS) const {
    return a == RHS.a && b == RHS.b;
  }
  bool operator!=(const TestStruct &RHS) const { return !(*this == RHS); }
};

std::ostream &operator<<(std::ostream &Out, const TestStruct &RHS) {
  Out << '{' << RHS.a << ',' << RHS.b << '}';
  return Out;
}

template <Alloc SrcAllocKind, Alloc DstAllocKind, OperationPath PathKind,
          typename T>
bool checkResult(T &Result, T &Expected, size_t Index,
                 std::string_view TestName) {
  if (Result != Expected) {
    std::cout << TestName << " (" << allocTypeToString(SrcAllocKind);
    if constexpr (SrcAllocKind != DstAllocKind)
      std::cout << " to " << allocTypeToString(DstAllocKind);
    std::cout << ", " << operationPathToString(PathKind) << ")\nValue at "
              << Index << " did not match the expected value; " << Result
              << " != " << Expected << std::endl;
    return false;
  }
  return true;
}

template <Alloc AllocKind, OperationPath PathKind, typename T>
bool checkResult(T &Result, T &Expected, size_t Index,
                 std::string_view TestName) {
  return checkResult<AllocKind, AllocKind, PathKind, T>(Result, Expected, Index,
                                                        TestName);
}

// Experiment B (#23392): report every mismatch in the destination rectangle
// (instead of stopping at the first one) and classify the corruption
// pattern, so we can tell a truncated/partial transfer (remaining elements
// still hold the memset-zero pattern, contiguous to the end) apart from
// scattered/non-deterministic corruption.
template <Alloc SrcAllocKind, Alloc DstAllocKind, OperationPath PathKind,
          typename T, typename GetExpectedValFn>
int reportMismatches(std::vector<T> &Results, size_t Count,
                     GetExpectedValFn GetExpectedVal,
                     std::string_view TestName) {
  size_t Mismatches = 0;
  size_t FirstMismatch = Count;
  size_t LastMismatch = 0;
  bool AllMismatchesAreZero = true;
  T Zero{};
  for (size_t I = 0; I < Count; ++I) {
    T ExpectedVal = GetExpectedVal(I);
    if (Results[I] != ExpectedVal) {
      if (Mismatches == 0)
        FirstMismatch = I;
      LastMismatch = I;
      if (Results[I] != Zero)
        AllMismatchesAreZero = false;
      if (Mismatches < 30)
        checkResult<SrcAllocKind, DstAllocKind, PathKind>(
            Results[I], ExpectedVal, I, TestName);
      ++Mismatches;
    }
  }
  if (Mismatches) {
    bool IsContiguousTrailingRegion =
        (LastMismatch - FirstMismatch + 1 == Mismatches) &&
        (LastMismatch == Count - 1);
    // Note: "all-mismatches-still-zero=yes" doesn't distinguish "never
    // written" from "written, then overwritten back to zero by a racing
    // memset" -- that needs a non-zero poison pattern, not implemented here.
    std::cout << TestName << " total mismatches: " << Mismatches << " / "
              << Count << " (first=" << FirstMismatch
              << ", last=" << LastMismatch << ", contiguous-trailing="
              << (IsContiguousTrailingRegion ? "yes" : "no")
              << ", all-mismatches-still-zero="
              << (AllMismatchesAreZero ? "yes" : "no") << ")" << std::endl;
  }
  return Mismatches ? 1 : 0;
}

template <Alloc AllocKind, OperationPath PathKind, typename T,
          typename GetExpectedValFn>
int reportMismatches(std::vector<T> &Results, size_t Count,
                     GetExpectedValFn GetExpectedVal,
                     std::string_view TestName) {
  return reportMismatches<AllocKind, AllocKind, PathKind>(
      Results, Count, GetExpectedVal, TestName);
}

// Experiment C (#23392): bypass SYCL's event::wait() and instead host-sync
// directly on the native Level Zero event, to check whether the bug is in
// the actual data transfer or in how its completion is reported up through
// UR/SYCL. This only probes the specific event's completion state, not the
// whole immediate command list, and does not by itself prove *where* a
// fix belongs even if it changes the outcome. No-op fallback (plain SYCL
// wait) when the env var isn't set, the backend isn't Level Zero, or the
// event has no native L0 handle (e.g. the default-constructed events
// returned by synchronous host-side fill/memset on Host/DirectHost allocs).
inline bool nativeWaitRequested() {
  static bool Enabled = [] {
    const char *Env = std::getenv("MEMOPS2D_NATIVE_WAIT");
    return Env && std::string_view(Env) == "1";
  }();
  return Enabled;
}

inline void diagnosticWait(queue &Q, event Ev) {
#ifdef MEMOPS2D_NATIVE_WAIT_LINKED
  if (nativeWaitRequested() &&
      Q.get_backend() == backend::ext_oneapi_level_zero) {
    try {
      ze_event_handle_t NativeEvent =
          get_native<backend::ext_oneapi_level_zero>(Ev);
      zeEventHostSynchronize(NativeEvent, UINT64_MAX);
      return;
    } catch (const sycl::exception &) {
      // No native L0 handle for this event; fall through to Ev.wait().
    }
  }
#else
  (void)Q;
#endif
  Ev.wait();
}

inline void diagnosticWaitAll(queue &Q, std::vector<event> Evs) {
#ifdef MEMOPS2D_NATIVE_WAIT_LINKED
  if (nativeWaitRequested() &&
      Q.get_backend() == backend::ext_oneapi_level_zero) {
    for (event &Ev : Evs) {
      try {
        ze_event_handle_t NativeEvent =
            get_native<backend::ext_oneapi_level_zero>(Ev);
        zeEventHostSynchronize(NativeEvent, UINT64_MAX);
        continue;
      } catch (const sycl::exception &) {
        // No native L0 handle for this event; fall through to Ev.wait().
      }
      Ev.wait();
    }
    return;
  }
#else
  (void)Q;
#endif
  event::wait(Evs);
}
