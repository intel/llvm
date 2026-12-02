// Shared helpers for the IGCA (--offload-arch) E2E tests.
//
// A test builds a kernel for one IGCA target and runs it. Depending on the
// device, the kernel must either run the code built for that target, or fail
// to launch because the device cannot run it. `check_target` decides which
// outcome to expect from the device's IGCA target and checks it, so one test
// source runs unchanged on PVC, BMG, DG2, etc. `check_multiple_targets` does
// the same for a binary built for several targets.

#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/ext/intel/info/device.hpp>

#include <optional>
#include <string_view>
#include <utility>

namespace igca_test {

namespace intel_info = sycl::ext::intel::info;

enum class feature_set { core, compute, render };

// An IGCA target such as igca_20ca: number 20, compute, exact.
struct target {
  int number = 0;
  feature_set set = feature_set::core;
  bool exact = false;

  constexpr bool operator==(const target &O) const {
    return number == O.number && set == O.set && exact == O.exact;
  }
};

// Parses "igca_20ca" into {20, compute, exact}. The name is not validated.
constexpr target parse_target(std::string_view Name) {
  target T;
  size_t Pos = 5; // past "igca_"
  // Name[Pos] - '0' is the digit's value, e.g. '2' - '0' == 2.
  while (Pos < Name.size() && Name[Pos] >= '0' && Name[Pos] <= '9')
    T.number = T.number * 10 + (Name[Pos++] - '0');
  std::string_view Suffix = Name.substr(Pos);
  if (!Suffix.empty()) {
    T.set = Suffix[0] == 'c' ? feature_set::compute : feature_set::render;
    T.exact = Suffix.size() == 2;
  }
  return T;
}

// A device's IGCA target is the intel_info::igca struct returned by
// Dev.get_info<sycl::ext::intel::info::device::igca>(): a number and a bitmask
// of feature sets, e.g. {20, compute} on PVC.
inline bool has_compute(const intel_info::igca &DeviceTarget) {
  return DeviceTarget.feature_sets & intel_info::igca_feature_set_compute;
}

inline bool has_render(const intel_info::igca &DeviceTarget) {
  return DeviceTarget.feature_sets & intel_info::igca_feature_set_render;
}

// Whether a kernel compiled for `KernelTarget` can run on a device whose IGCA
// target is `DeviceTarget`:
//  * Core code (no suffix) runs on any device at the same or a higher number;
//  * "c"/"r" code runs on devices with that feature set at the same or a
//    higher number;
//  * exact "ca"/"ra" code runs only on devices with that feature set at
//    exactly that number.
inline bool can_run_on(const target &KernelTarget,
                       const intel_info::igca &DeviceTarget) {
  if (KernelTarget.set == feature_set::compute && !has_compute(DeviceTarget))
    return false;
  if (KernelTarget.set == feature_set::render && !has_render(DeviceTarget))
    return false;
  return KernelTarget.exact ? KernelTarget.number == DeviceTarget.target
                            : KernelTarget.number <= DeviceTarget.target;
}

// Launches a kernel on Q and returns the IGCA target it was compiled for, as
// described by the IGCA macros (number 0 and Core when none are defined).
// Tests that need several distinct kernels pass their own KernelName.
template <typename KernelName = class igca_kernel>
target launch_igca_kernel(sycl::queue &Q) {
  target Result;
  {
    sycl::buffer<target> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task<KernelName>([=] {
        Acc[0] = target{};
#ifdef __OFFLOAD_ARCH_IGCA__
        Acc[0].number = __OFFLOAD_ARCH_IGCA__;
#endif
#ifdef __OFFLOAD_ARCH_IGCA_COMPUTE__
        Acc[0].set = feature_set::compute;
#endif
#ifdef __OFFLOAD_ARCH_IGCA_RENDER__
        Acc[0].set = feature_set::render;
#endif
#if defined(__OFFLOAD_ARCH_IGCA_COMPUTE_EXACT__) ||                            \
    defined(__OFFLOAD_ARCH_IGCA_RENDER_EXACT__)
        Acc[0].exact = true;
#endif
      });
    });
  }
  return Result;
}

#ifdef IGCA_TARGET
// IGCA_TARGET is the IGCA target the test was built for, passed by the RUN line
// as -DIGCA_TARGET='"igca_20ca"'. For a real device name (e.g. xe-pvc), the RUN
// line passes the target the driver infers for it (igca_20ca); the binary also
// holds that target's IR, so it runs wherever that target is compatible.
//
// The common check of the IGCA tests: if the device can run the built target,
// the kernel must run and report that target; otherwise launching it must
// throw a SYCL exception.
//
// Returns 0 on success, so a test can `return check_target(Q);`.
inline int check_target(sycl::queue &Q) {
  constexpr target KernelTarget = parse_target(IGCA_TARGET);
  auto DeviceTarget = Q.get_device().get_info<intel_info::device::igca>();
  bool CanRun = can_run_on(KernelTarget, DeviceTarget);
  try {
    target ReportedTarget = launch_igca_kernel(Q);
    return CanRun && ReportedTarget == KernelTarget ? 0 : 1;
  } catch (const sycl::exception &) {
    // TODO: check the error code once the runtime settles it (likely
    // errc::invalid).
    return CanRun ? 1 : 0;
  }
}
#endif

// How specific a target's suffix is: exact ("ca"/"ra") over "c"/"r" over none.
constexpr int specificity(const target &T) {
  return T.exact ? 2 : T.set != feature_set::core ? 1 : 0;
}

// The target Level Zero should pick from a comma-separated list of targets in
// one binary, e.g. "igca_10,igca_20ca,igca_40r": among the targets the device
// can run, the highest number, then the most specific suffix. Returns nothing
// if the device can run none of them.
//
// The design also prefers native code over IR, but that never changes the
// picked target: native code for a device is built for that device's own
// target, and the binary also holds that target's IR.
inline std::optional<target>
expected_target(std::string_view Targets,
                const intel_info::igca &DeviceTarget) {
  std::optional<target> Best;
  while (!Targets.empty()) {
    size_t Comma = Targets.find(',');
    target T = parse_target(Targets.substr(0, Comma));
    Targets = Comma == std::string_view::npos ? "" : Targets.substr(Comma + 1);
    if (!can_run_on(T, DeviceTarget))
      continue;
    if (!Best || std::make_pair(T.number, specificity(T)) >
                     std::make_pair(Best->number, specificity(*Best)))
      Best = T;
  }
  return Best;
}

#ifdef IGCA_TARGETS
// IGCA_TARGETS lists the IGCA targets a binary was built for, passed by the RUN
// line as -DIGCA_TARGETS='"igca_10,igca_20ca,igca_40r"'. For a real device name
// (e.g. xe-pvc), the list holds the target the driver infers for it
// (igca_20ca).
//
// Like check_target, for a binary with several targets: if the device can run
// one of them, the kernel must run and report the one expected_target() picks;
// otherwise launching it must throw a SYCL exception.
//
// Returns 0 on success, so a test can `return check_multiple_targets(Q);`.
template <typename KernelName = class igca_kernel>
int check_multiple_targets(sycl::queue &Q) {
  auto DeviceTarget = Q.get_device().get_info<intel_info::device::igca>();
  std::optional<target> Expected = expected_target(IGCA_TARGETS, DeviceTarget);
  try {
    target ReportedTarget = launch_igca_kernel<KernelName>(Q);
    return Expected && ReportedTarget == *Expected ? 0 : 1;
  } catch (const sycl::exception &) {
    // TODO: check the error code once the runtime settles it (likely
    // errc::invalid).
    return Expected ? 1 : 0;
  }
}
#endif

} // namespace igca_test
