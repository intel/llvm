#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/half_type.hpp>
#include <sycl/usm.hpp>

#include "memops2d_utils.hpp"

using namespace sycl;

constexpr size_t RECT_WIDTH = 30;
constexpr size_t RECT_HEIGHT = 21;

template <typename T, OperationPath PathKind>
event doMemcpy2D(queue &Q, void *Dest, size_t DestPitch, const void *Src,
                 size_t SrcPitch, size_t Width, size_t Height,
                 std::vector<event> DepEvents) {
  if constexpr (PathKind == OperationPath::Expanded) {
    diagnosticWaitAll(Q, DepEvents);
    return Q.submit([&](handler &CGH) {
      CGH.ext_oneapi_memcpy2d(Dest, DestPitch, Src, SrcPitch, Width, Height);
    });
  }
  if constexpr (PathKind == OperationPath::ExpandedDependsOn) {
    return Q.submit([&](handler &CGH) {
      CGH.depends_on(DepEvents);
      CGH.ext_oneapi_memcpy2d(Dest, DestPitch, Src, SrcPitch, Width, Height);
    });
  }
  if constexpr (PathKind == OperationPath::ShortcutEventList) {
    return Q.ext_oneapi_memcpy2d(Dest, DestPitch, Src, SrcPitch, Width, Height,
                                 DepEvents);
  }
}

template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind,
          OperationPath PathKind>
int test(queue &Q, T ExpectedVal1, T ExpectedVal2) {
  int Failures = 0;

  // Test 1 - 2D copy entire buffer.
  {
    constexpr size_t SRC_ELEMS = RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = SRC_ELEMS;

    T *USMMemSrc = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event SrcFillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc, ExpectedVal1, SRC_ELEMS);
    event DstMemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst, 0, DST_ELEMS * sizeof(T));
    event MemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst, RECT_WIDTH * sizeof(T), USMMemSrc, RECT_WIDTH * sizeof(T),
        RECT_WIDTH * sizeof(T), RECT_HEIGHT, {SrcFillEvent, DstMemsetEvent});
    diagnosticWait(Q, MemcpyEvent);
    std::vector<T> Results;
    Results.resize(DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), DST_ELEMS).wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, DST_ELEMS, [=](size_t) { return ExpectedVal1; }, "Test 1");

    free<SrcAllocKind>(USMMemSrc, Q);
    free<DstAllocKind>(USMMemDst, Q);
  }

  // Test 2 - 2D copy to vertically adjacent regions.
  {
    constexpr size_t SRC_ELEMS = RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = 2 * SRC_ELEMS;

    T *USMMemSrc1 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemSrc2 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event Src1FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc1, ExpectedVal1, SRC_ELEMS);
    event Src2FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc2, ExpectedVal2, SRC_ELEMS);
    event DstMemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst, 0, DST_ELEMS * sizeof(T));
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst, RECT_WIDTH * sizeof(T), USMMemSrc1,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst + SRC_ELEMS, RECT_WIDTH * sizeof(T), USMMemSrc2,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    diagnosticWait(Q, SecondMemcpyEvent);
    std::vector<T> Results;
    Results.resize(DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), DST_ELEMS).wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, DST_ELEMS,
        [=](size_t I) { return I >= SRC_ELEMS ? ExpectedVal2 : ExpectedVal1; },
        "Test 2");

    free<SrcAllocKind>(USMMemSrc1, Q);
    free<SrcAllocKind>(USMMemSrc2, Q);
    free<DstAllocKind>(USMMemDst, Q);
  }

  // Test 3 - 2D copy to horizontally adjacent regions.
  {
    constexpr size_t SRC_ELEMS = RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = 2 * SRC_ELEMS;

    T *USMMemSrc1 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemSrc2 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event Src1FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc1, ExpectedVal1, SRC_ELEMS);
    event Src2FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc2, ExpectedVal2, SRC_ELEMS);
    event DstMemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst, 0, DST_ELEMS * sizeof(T));
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst, 2 * RECT_WIDTH * sizeof(T), USMMemSrc1,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst + RECT_WIDTH, 2 * RECT_WIDTH * sizeof(T), USMMemSrc2,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    diagnosticWait(Q, SecondMemcpyEvent);
    std::vector<T> Results;
    Results.resize(DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), DST_ELEMS).wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, DST_ELEMS,
        [=](size_t I) {
          return (I / RECT_WIDTH) % 2 ? ExpectedVal2 : ExpectedVal1;
        },
        "Test 3");

    free<SrcAllocKind>(USMMemSrc1, Q);
    free<SrcAllocKind>(USMMemSrc2, Q);
    free<DstAllocKind>(USMMemDst, Q);
  }

  // Test 4 - 2D copy to 2x2 grid of rectangles.
  {
    constexpr size_t SRC_ELEMS = RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = 4 * SRC_ELEMS;

    T *USMMemSrc1 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemSrc2 = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event Src1FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc1, ExpectedVal1, SRC_ELEMS);
    event Src2FillEvent =
        fill<SrcAllocKind>(Q, USMMemSrc2, ExpectedVal2, SRC_ELEMS);
    event DstMemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst, 0, DST_ELEMS * sizeof(T));
    // Top left rectangle.
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst, 2 * RECT_WIDTH * sizeof(T), USMMemSrc1,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    // Top right rectangle.
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst + RECT_WIDTH, 2 * RECT_WIDTH * sizeof(T), USMMemSrc2,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, Src1FillEvent, Src2FillEvent, DstMemsetEvent});
    // Bottom left rectangle.
    event ThirdMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst + 2 * SRC_ELEMS, 2 * RECT_WIDTH * sizeof(T), USMMemSrc2,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SecondMemcpyEvent, Src1FillEvent, Src2FillEvent,
         DstMemsetEvent});
    // Bottom right rectangle.
    event FourthMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst + 2 * SRC_ELEMS + RECT_WIDTH, 2 * RECT_WIDTH * sizeof(T),
        USMMemSrc1, RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SecondMemcpyEvent, ThirdMemcpyEvent, Src1FillEvent,
         Src2FillEvent, DstMemsetEvent});
    diagnosticWait(Q, FourthMemcpyEvent);
    std::vector<T> Results;
    Results.resize(DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), DST_ELEMS).wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, DST_ELEMS,
        [=](size_t I) {
          return ((I / RECT_WIDTH) + (I / (2 * SRC_ELEMS))) % 2 ? ExpectedVal2
                                                                : ExpectedVal1;
        },
        "Test 4");

    free<SrcAllocKind>(USMMemSrc1, Q);
    free<SrcAllocKind>(USMMemSrc2, Q);
    free<DstAllocKind>(USMMemDst, Q);
  }

  // Test 5 - 2D copy from vertically adjacent regions.
  {
    constexpr size_t SRC_ELEMS = 2 * RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = SRC_ELEMS / 2;

    T *USMMemSrc = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst1 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    T *USMMemDst2 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event SrcFillEvent =
        fill_with<SrcAllocKind>(Q, USMMemSrc, SRC_ELEMS, [=](size_t I) {
          return I < DST_ELEMS ? ExpectedVal1 : ExpectedVal2;
        });
    event Dst1MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst1, 0, DST_ELEMS * sizeof(T));
    event Dst2MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst2, 0, DST_ELEMS * sizeof(T));
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst1, RECT_WIDTH * sizeof(T), USMMemSrc,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent});
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst2, RECT_WIDTH * sizeof(T), USMMemSrc + DST_ELEMS,
        RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent});
    diagnosticWait(Q, SecondMemcpyEvent);
    std::vector<T> Results;
    Results.resize(SRC_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst1, Results.data(), DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst2, Results.data() + DST_ELEMS,
                               DST_ELEMS);
    Q.wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, SRC_ELEMS,
        [=](size_t I) { return I >= DST_ELEMS ? ExpectedVal2 : ExpectedVal1; },
        "Test 5");

    free<SrcAllocKind>(USMMemSrc, Q);
    free<DstAllocKind>(USMMemDst1, Q);
    free<DstAllocKind>(USMMemDst2, Q);
  }

  // Test 6 - 2D copy from horizontally adjacent regions.
  {
    constexpr size_t SRC_ELEMS = 2 * RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = SRC_ELEMS / 2;

    T *USMMemSrc = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst1 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    T *USMMemDst2 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event SrcFillEvent =
        fill_with<SrcAllocKind>(Q, USMMemSrc, SRC_ELEMS, [=](size_t I) {
          return (I / RECT_WIDTH) % 2 ? ExpectedVal2 : ExpectedVal1;
        });
    event Dst1MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst1, 0, DST_ELEMS * sizeof(T));
    event Dst2MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst2, 0, DST_ELEMS * sizeof(T));
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst1, RECT_WIDTH * sizeof(T), USMMemSrc,
        2 * RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent});
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst2, RECT_WIDTH * sizeof(T), USMMemSrc + RECT_WIDTH,
        2 * RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent});
    diagnosticWait(Q, SecondMemcpyEvent);
    std::vector<T> Results;
    Results.resize(SRC_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst1, Results.data(), DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst2, Results.data() + DST_ELEMS,
                               DST_ELEMS);
    Q.wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, SRC_ELEMS,
        [=](size_t I) { return I >= DST_ELEMS ? ExpectedVal2 : ExpectedVal1; },
        "Test 6");

    free<SrcAllocKind>(USMMemSrc, Q);
    free<DstAllocKind>(USMMemDst1, Q);
    free<DstAllocKind>(USMMemDst2, Q);
  }

  // Test 7 - 2D copy from 2x2 grid of rectangles.
  {
    constexpr size_t SRC_ELEMS = 4 * RECT_WIDTH * RECT_HEIGHT;
    constexpr size_t DST_ELEMS = SRC_ELEMS / 4;

    T *USMMemSrc = allocate<T, SrcAllocKind>(SRC_ELEMS, Q);
    T *USMMemDst1 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    T *USMMemDst2 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    T *USMMemDst3 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    T *USMMemDst4 = allocate<T, DstAllocKind>(DST_ELEMS, Q);
    event SrcFillEvent =
        fill_with<SrcAllocKind>(Q, USMMemSrc, SRC_ELEMS, [=](size_t I) {
          return ((I / RECT_WIDTH) + (I / (2 * DST_ELEMS))) % 2 ? ExpectedVal2
                                                                : ExpectedVal1;
        });
    event Dst1MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst1, 0, DST_ELEMS * sizeof(T));
    event Dst2MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst2, 0, DST_ELEMS * sizeof(T));
    event Dst3MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst3, 0, DST_ELEMS * sizeof(T));
    event Dst4MemsetEvent =
        memset<DstAllocKind>(Q, USMMemDst4, 0, DST_ELEMS * sizeof(T));
    // Top left rectangle.
    event FirstMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst1, RECT_WIDTH * sizeof(T), USMMemSrc,
        2 * RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent, Dst3MemsetEvent,
         Dst4MemsetEvent});
    // Bottom right rectangle.
    event SecondMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst2, RECT_WIDTH * sizeof(T),
        USMMemSrc + 2 * DST_ELEMS + RECT_WIDTH, 2 * RECT_WIDTH * sizeof(T),
        RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent,
         Dst3MemsetEvent, Dst4MemsetEvent});
    // Bottom left rectangle.
    event ThirdMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst3, RECT_WIDTH * sizeof(T), USMMemSrc + 2 * DST_ELEMS,
        2 * RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SecondMemcpyEvent, SrcFillEvent, Dst1MemsetEvent,
         Dst2MemsetEvent, Dst3MemsetEvent, Dst4MemsetEvent});
    // Top right rectangle.
    event FourthMemcpyEvent = doMemcpy2D<T, PathKind>(
        Q, USMMemDst4, RECT_WIDTH * sizeof(T), USMMemSrc + RECT_WIDTH,
        2 * RECT_WIDTH * sizeof(T), RECT_WIDTH * sizeof(T), RECT_HEIGHT,
        {FirstMemcpyEvent, SecondMemcpyEvent, ThirdMemcpyEvent, SrcFillEvent,
         Dst1MemsetEvent, Dst2MemsetEvent, Dst3MemsetEvent, Dst4MemsetEvent});
    diagnosticWait(Q, FourthMemcpyEvent);
    std::vector<T> Results;
    Results.resize(SRC_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst1, Results.data(), DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst2, Results.data() + DST_ELEMS,
                               DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst3, Results.data() + 2 * DST_ELEMS,
                               DST_ELEMS);
    copy_to_host<DstAllocKind>(Q, USMMemDst4, Results.data() + 3 * DST_ELEMS,
                               DST_ELEMS);
    Q.wait();

    Failures += reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
        Results, SRC_ELEMS,
        [=](size_t I) {
          return I >= 2 * DST_ELEMS ? ExpectedVal2 : ExpectedVal1;
        },
        "Test 7");

    free<SrcAllocKind>(USMMemSrc, Q);
    free<DstAllocKind>(USMMemDst1, Q);
    free<DstAllocKind>(USMMemDst2, Q);
    free<DstAllocKind>(USMMemDst3, Q);
    free<DstAllocKind>(USMMemDst4, Q);
  }

  return Failures;
}

template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind>
int testForAllPaths(queue &Q, T ExpectedVal1, T ExpectedVal2) {
  int Failures = 0;
  Failures += test<T, SrcAllocKind, DstAllocKind, OperationPath::Expanded>(
      Q, ExpectedVal1, ExpectedVal2);
  Failures +=
      test<T, SrcAllocKind, DstAllocKind, OperationPath::ExpandedDependsOn>(
          Q, ExpectedVal1, ExpectedVal2);
  Failures +=
      test<T, SrcAllocKind, DstAllocKind, OperationPath::ShortcutEventList>(
          Q, ExpectedVal1, ExpectedVal2);
  return Failures;
}

template <Alloc SrcAllocKind, Alloc DstAllocKind> int test() {
  queue Q;

  bool SupportsHalf = Q.get_device().has(aspect::fp16);
  bool SupportsDouble = Q.get_device().has(aspect::fp64);

  TestStruct TestStructRef1{42, 'f'}, TestStructRef2{1234, 'd'};

  int Failures = 0;
  // Experiment A (#23392): run double before char to probe whether the
  // corruption follows "first type tested" (queue/init-state dependent)
  // or stays tied to char specifically (transfer-size dependent).
  if (SupportsDouble)
    Failures +=
        testForAllPaths<double, SrcAllocKind, DstAllocKind>(Q, 42.34, 12.24);
  Failures += testForAllPaths<char, SrcAllocKind, DstAllocKind>(Q, 'f', 'd');
  Failures += testForAllPaths<short, SrcAllocKind, DstAllocKind>(Q, 1234, 42);
  Failures += testForAllPaths<int, SrcAllocKind, DstAllocKind>(Q, 42, 1234);
  Failures += testForAllPaths<long, SrcAllocKind, DstAllocKind>(Q, 1242, 34);
  Failures +=
      testForAllPaths<long long, SrcAllocKind, DstAllocKind>(Q, 34, 1242);
  if (SupportsHalf)
    Failures += testForAllPaths<sycl::half, SrcAllocKind, DstAllocKind>(
        Q, 12.34f, 42.24f);
  Failures +=
      testForAllPaths<float, SrcAllocKind, DstAllocKind>(Q, 42.24f, 12.34f);
  Failures += testForAllPaths<TestStruct, SrcAllocKind, DstAllocKind>(
      Q, TestStructRef1, TestStructRef2);
  return Failures;
}
