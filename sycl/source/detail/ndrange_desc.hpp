//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <sycl/detail/nd_range_view.hpp>
#include <sycl/exception.hpp>
#include <sycl/nd_range.hpp>
#include <sycl/range.hpp>

#include <array>
#include <cassert>
#include <string>

namespace sycl {
inline namespace _V1 {
namespace detail {
// The structure represents NDRange - global, local sizes, global offset and
// number of dimensions.

// TODO: A lot of tests rely on particular values to be set for dimensions that
// are not used. To clarify, for example, if a 2D kernel is invoked, in
// NDRDescT, the value of index 2 in GlobalSize must be set to either 1 or 0
// depending on which constructor is used for no clear reason.
// Instead, only sensible defaults should be used and tests should be updated
// to reflect this.
class NDRDescT {

public:
  NDRDescT() = default;
  NDRDescT(const NDRDescT &Desc) = default;
  NDRDescT(NDRDescT &&Desc) = default;

  NDRDescT(const detail::nd_range_view &NDRangeView,
           bool SetNumWorkGroups = false)
      : Dims{NDRangeView.MDims} {
    if (!NDRangeView.MGlobalSize) {
      init();
    } else if (!NDRangeView.MLocalSize && !NDRangeView.MOffset) {
      init(&(NDRangeView.MGlobalSize[0]), SetNumWorkGroups);
    } else if (!NDRangeView.MLocalSize) {
      init(NDRangeView.MGlobalSize, NDRangeView.MOffset);
    } else {
      assert(NDRangeView.MOffset &&
             "An ND-range view with local sizes must provide offset storage");
      init(NDRangeView.MGlobalSize, NDRangeView.MLocalSize,
           NDRangeView.MOffset);
    }
  }

  template <int Dims_>
  NDRDescT(sycl::range<Dims_> N, bool SetNumWorkGroups) : Dims{size_t(Dims_)} {
    init(&(N[0]), SetNumWorkGroups);
  }

  template <int Dims_>
  NDRDescT(sycl::range<Dims_> NumWorkItems, sycl::range<Dims_> LocalSizes,
           sycl::id<Dims_> Offset)
      : Dims{size_t(Dims_)} {
    init(&(NumWorkItems[0]), &(LocalSizes[0]), &(Offset[0]));
  }

  template <int Dims_>
  NDRDescT(sycl::range<Dims_> NumWorkItems, sycl::id<Dims_> Offset)
      : Dims{size_t(Dims_)} {
    init(NumWorkItems, Offset);
  }

  template <int Dims_>
  NDRDescT(sycl::nd_range<Dims_> ExecutionRange)
      : NDRDescT(ExecutionRange.get_global_range(),
                 ExecutionRange.get_local_range(),
                 ExecutionRange.get_offset()) {}

  template <int Dims_>
  NDRDescT(sycl::range<Dims_> Range)
      : NDRDescT(Range, /*SetNumWorkGroups=*/false) {}

  template <int Dims_> void setClusterDimensions(sycl::range<Dims_> N) {
    if (this->Dims != size_t(Dims_)) {
      throw std::runtime_error(
          "Dimensionality of cluster, global and local ranges must be same");
    }

    for (int I = 0; I < Dims_; ++I)
      ClusterDimensions[I] = N[I];
  }

  NDRDescT &operator=(const NDRDescT &Desc) = default;
  NDRDescT &operator=(NDRDescT &&Desc) = default;

  std::array<size_t, 3> GlobalSize{0, 0, 0};
  std::array<size_t, 3> LocalSize{0, 0, 0};
  std::array<size_t, 3> GlobalOffset{0, 0, 0};
  /// Number of workgroups, used to record the number of workgroups from the
  /// simplest form of parallel_for_work_group. If set, all other fields must be
  /// zero
  std::array<size_t, 3> NumWorkGroups{0, 0, 0};
  std::array<size_t, 3> ClusterDimensions{1, 1, 1};
  size_t Dims = 0;

private:
  void init(const size_t *N, bool SetNumWorkGroups) {
    if (SetNumWorkGroups) {
      for (size_t I = 0; I < Dims; ++I) {
        NumWorkGroups[I] = N[I];
      }
    } else {
      for (size_t I = 0; I < Dims; ++I) {
        GlobalSize[I] = N[I];
      }

      for (size_t I = Dims; I < 3; ++I) {
        GlobalSize[I] = 1;
      }
    }
  }

  void init(const size_t *NumWorkItems, const size_t *Offset) {
    for (size_t I = 0; I < Dims; ++I) {
      GlobalSize[I] = NumWorkItems[I];
      GlobalOffset[I] = Offset[I];
    }
  }

  void init(const size_t *NumWorkItems, const size_t *LocalSizes,
            const size_t *Offset) {
    for (size_t I = 0; I < Dims; ++I) {
      GlobalSize[I] = NumWorkItems[I];
      LocalSize[I] = LocalSizes[I];
      GlobalOffset[I] = Offset[I];
    }

    for (size_t I = Dims; I < 3; ++I) {
      LocalSize[I] = LocalSizes[0] ? 1 : 0;
    }

    for (size_t I = Dims; I < 3; ++I) {
      GlobalSize[I] = 1;
    }
  }

  void init() {
    size_t GlobalS = 1, LocalS = 1, Offset = 0;
    init(&GlobalS, &LocalS, &Offset);
  }
};

[[noreturn]] inline void throwNonUniformWorkGroups(const NDRDescT &NDRDesc) {
  auto ToString = [&](const std::array<size_t, 3> &Sizes) {
    std::string Str = "{";
    for (size_t I = 0; I < NDRDesc.Dims; ++I) {
      if (I)
        Str += ", ";
      Str += std::to_string(Sizes[I]);
    }
    return Str + "}";
  };
  bool LocalExceedsGlobal = false;
  for (size_t I = 0; I < NDRDesc.Dims; ++I)
    LocalExceedsGlobal =
        LocalExceedsGlobal || NDRDesc.LocalSize[I] > NDRDesc.GlobalSize[I];
  const std::string LocalSize = ToString(NDRDesc.LocalSize);
  const std::string GlobalSize = ToString(NDRDesc.GlobalSize);
  std::string Message =
      LocalExceedsGlobal
          ? "Local work-group size " + LocalSize +
                " is greater than global range size " + GlobalSize + ". "
          : "Global work size " + GlobalSize +
                " is not evenly divisible by local work-group size " +
                LocalSize + ". ";
  throw sycl::exception(
      make_error_code(errc::nd_range),
      Message.append("SYCL 2020 requires uniform work-groups: global size "
                     "must be evenly divisible by local size in every "
                     "dimension"));
}

/// SYCL 2020 only supports uniform work-groups. Validate the nd-range before
/// submission, so the error does not depend on the backend rejecting the
/// launch (some backends silently accept non-uniform work-groups).
inline void checkUniformWorkGroups(const NDRDescT &NDRDesc) {
  for (size_t I = 0; I < NDRDesc.Dims; ++I)
    if (NDRDesc.LocalSize[I] != 0 &&
        NDRDesc.GlobalSize[I] % NDRDesc.LocalSize[I] != 0)
      throwNonUniformWorkGroups(NDRDesc);
}

} // namespace detail
} // namespace _V1
} // namespace sycl
