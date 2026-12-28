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
