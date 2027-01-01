#pragma once

#include "../copy2d_common.hpp"

// #23392 diagnostic: a single, parameterized entire-buffer copy2d (same
// shape as copy2d_common.hpp's "Test 1": SrcPitch == DestPitch == Width,
// so there's no padding to confound the width/height comparison), reusing
// the existing generic doCopy2D/reportMismatches/fill/memset/allocate/free
// utilities with runtime Width/Height instead of the fixed RECT_WIDTH/
// RECT_HEIGHT. Does not modify copy2d_common.hpp, memops2d_utils.hpp, or
// any existing scenario. Callers pick one OperationPath explicitly instead
// of looping over all of them like testForAllPaths, to keep the
// transfer-size comparison decoupled from the path-kind variable.
template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind,
          OperationPath PathKind>
int testVariableSize(queue &Q, size_t Width, size_t Height, T ExpectedVal) {
  size_t Elems = Width * Height;

  T *USMMemSrc = allocate<T, SrcAllocKind>(Elems, Q);
  T *USMMemDst = allocate<T, DstAllocKind>(Elems, Q);
  event SrcFillEvent = fill<SrcAllocKind>(Q, USMMemSrc, ExpectedVal, Elems);
  event DstMemsetEvent =
      memset<DstAllocKind>(Q, USMMemDst, 0, Elems * sizeof(T));
  event CopyEvent =
      doCopy2D<T, PathKind>(Q, USMMemSrc, Width, USMMemDst, Width, Width,
                            Height, {SrcFillEvent, DstMemsetEvent});
  diagnosticWait(Q, CopyEvent);

  std::vector<T> Results;
  Results.resize(Elems);
  copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), Elems).wait();
  int Failures = reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
      Results, Elems, [=](size_t) { return ExpectedVal; }, "VariableSizeCopy");

  free<SrcAllocKind>(USMMemSrc, Q);
  free<DstAllocKind>(USMMemDst, Q);
  return Failures;
}

// #23392 diagnostic: like testVariableSize, but exposes SrcPitch/DestPitch,
// a source offset, and separate source/destination allocation sizes
// instead of assuming a tightly-packed Width x Height buffer on both
// sides. Lets a caller reproduce the exact memory layout of one of
// copy2d_common.hpp's existing subtests (pitch, offset, allocation size -
// read from that implementation, not guessed) in isolation, to compare a
// tightly-packed rectangle against the identical transfer read from a
// padded/strided source.
template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind,
          OperationPath PathKind>
int testPitchedCopy(queue &Q, size_t SrcAllocElems, size_t SrcOffset,
                    size_t SrcPitch, size_t DstAllocElems, size_t DstPitch,
                    size_t Width, size_t Height, T ExpectedVal) {
  T *USMMemSrc = allocate<T, SrcAllocKind>(SrcAllocElems, Q);
  T *USMMemDst = allocate<T, DstAllocKind>(DstAllocElems, Q);
  event SrcFillEvent =
      fill<SrcAllocKind>(Q, USMMemSrc, ExpectedVal, SrcAllocElems);
  event DstMemsetEvent =
      memset<DstAllocKind>(Q, USMMemDst, 0, DstAllocElems * sizeof(T));
  event CopyEvent = doCopy2D<T, PathKind>(Q, USMMemSrc + SrcOffset, SrcPitch,
                                          USMMemDst, DstPitch, Width, Height,
                                          {SrcFillEvent, DstMemsetEvent});
  diagnosticWait(Q, CopyEvent);

  std::vector<T> Results;
  Results.resize(DstAllocElems);
  copy_to_host<DstAllocKind>(Q, USMMemDst, Results.data(), DstAllocElems)
      .wait();
  int Failures = reportMismatches<SrcAllocKind, DstAllocKind, PathKind>(
      Results, DstAllocElems, [=](size_t) { return ExpectedVal; },
      "PitchedCopy");

  free<SrcAllocKind>(USMMemSrc, Q);
  free<DstAllocKind>(USMMemDst, Q);
  return Failures;
}

// #23392 diagnostic: reproduces copy2d_common.hpp's "Test 7" (2D copy from
// a 2x2 grid of rectangles) EXACTLY, including its 4 CHAINED,
// cross-dependent doCopy2D calls (copy N's DepEvents include copy N-1's
// OutEvent, not just its own fill/memset), in isolation - i.e. as the
// ONLY operation on a fresh queue, unlike the real test file where it's
// preceded by 6 other subtests on the same queue. copy2d_char_pitched_*
// only reproduced the FIRST of these 4 copies alone; this reproduces all
// 4 with their exact dependency chain, to test whether Test 7's own
// internal complexity (rather than queue history from Tests 1-6) is
// what's needed to trigger the corruption. Code structure copied
// verbatim from copy2d_common.hpp's Test 7 block, just extracted into a
// standalone, reusable function - not modifying that file.
template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind,
          OperationPath PathKind>
int testChainedGridCopy(queue &Q, T ExpectedVal1, T ExpectedVal2) {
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
  event FirstCopyEvent =
      doCopy2D<T, PathKind>(Q, USMMemSrc, 2 * RECT_WIDTH, USMMemDst1,
                            RECT_WIDTH, RECT_WIDTH, RECT_HEIGHT,
                            {SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent,
                             Dst3MemsetEvent, Dst4MemsetEvent});
  // Bottom right rectangle.
  event SecondCopyEvent = doCopy2D<T, PathKind>(
      Q, USMMemSrc + 2 * DST_ELEMS + RECT_WIDTH, 2 * RECT_WIDTH, USMMemDst2,
      RECT_WIDTH, RECT_WIDTH, RECT_HEIGHT,
      {FirstCopyEvent, SrcFillEvent, Dst1MemsetEvent, Dst2MemsetEvent,
       Dst3MemsetEvent, Dst4MemsetEvent});
  // Bottom left rectangle.
  event ThirdCopyEvent = doCopy2D<T, PathKind>(
      Q, USMMemSrc + 2 * DST_ELEMS, 2 * RECT_WIDTH, USMMemDst3, RECT_WIDTH,
      RECT_WIDTH, RECT_HEIGHT,
      {FirstCopyEvent, SecondCopyEvent, SrcFillEvent, Dst1MemsetEvent,
       Dst2MemsetEvent, Dst3MemsetEvent, Dst4MemsetEvent});
  // Top right rectangle.
  event FourthCopyEvent = doCopy2D<T, PathKind>(
      Q, USMMemSrc + RECT_WIDTH, 2 * RECT_WIDTH, USMMemDst4, RECT_WIDTH,
      RECT_WIDTH, RECT_HEIGHT,
      {FirstCopyEvent, SecondCopyEvent, ThirdCopyEvent, SrcFillEvent,
       Dst1MemsetEvent, Dst2MemsetEvent, Dst3MemsetEvent, Dst4MemsetEvent});
  diagnosticWait(Q, FourthCopyEvent);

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

  // Custom reporting (not the shared reportMismatches) so each mismatch
  // identifies WHICH of the 4 destination buffers it belongs to - a flat
  // index into the concatenated 2520-element Results vector alone isn't
  // enough to tell which of the 4 independent copies/buffers was
  // affected.
  int Failures = 0;
  size_t Mismatches = 0;
  for (size_t I = 0; I < SRC_ELEMS; ++I) {
    T ExpectedVal = I >= 2 * DST_ELEMS ? ExpectedVal2 : ExpectedVal1;
    if (Results[I] == ExpectedVal)
      continue;
    size_t BufferIdx = I / DST_ELEMS + 1; // 1..4, matches USMMemDst1..4
    size_t LocalIdx = I % DST_ELEMS;
    if (Mismatches < 30)
      std::cout << "ChainedGridCopy (" << allocTypeToString(SrcAllocKind)
                << " to " << allocTypeToString(DstAllocKind) << ", "
                << operationPathToString(PathKind) << ")\nValue at " << I
                << " (USMMemDst" << BufferIdx << "[" << LocalIdx
                << "]) did not match the expected value; " << Results[I]
                << " != " << ExpectedVal << std::endl;
    ++Mismatches;
  }
  if (Mismatches) {
    std::cout << "ChainedGridCopy total mismatches: " << Mismatches << " / "
              << SRC_ELEMS << std::endl;
    Failures = 1;
  }

  free<SrcAllocKind>(USMMemSrc, Q);
  free<DstAllocKind>(USMMemDst1, Q);
  free<DstAllocKind>(USMMemDst2, Q);
  free<DstAllocKind>(USMMemDst3, Q);
  free<DstAllocKind>(USMMemDst4, Q);
  return Failures;
}

// #23392 diagnostic: like testChainedGridCopy, but preceded by WarmupCount
// simple whole-buffer 2D copies (testVariableSize, Test 1's shape) on the
// SAME queue first. The original Test 7 only reproduced the corruption as
// the 7th of 7 subtests in the real test file, preceded by 6 other
// allocate/copy/free cycles on that queue; testChainedGridCopy alone (run
// as the ONLY operation on a fresh queue) passed cleanly at 500
// iterations. This isolates whether some amount of prior queue/allocator
// history - not just Test 7's own internal complexity - is needed to
// trigger the corruption, without requiring the exact Tests 1-6 shapes.
template <typename T, Alloc SrcAllocKind, Alloc DstAllocKind,
          OperationPath PathKind>
int testChainedGridCopyWithWarmup(queue &Q, size_t WarmupCount, T ExpectedVal1,
                                  T ExpectedVal2) {
  int Failures = 0;
  for (size_t I = 0; I < WarmupCount; ++I)
    Failures += testVariableSize<T, SrcAllocKind, DstAllocKind, PathKind>(
        Q, RECT_WIDTH, RECT_HEIGHT, ExpectedVal1);
  Failures += testChainedGridCopy<T, SrcAllocKind, DstAllocKind, PathKind>(
      Q, ExpectedVal1, ExpectedVal2);
  return Failures;
}
