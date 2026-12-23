// Builds the same kernel for one virtual IGCA target at a time and checks
// that each binary either runs the image for that target (when the device is
// compatible with it) or fails to launch (when it is not). The same RUN lines
// cover every device: check_target() works out which outcome to expect.
// The igca_10 build must run on every IGCA device, including newer ones: this
// is the portability promise of IGCA.
// Every device gets targets at, below and above its own number: Core, render
// or compute, and exact targets of other devices.
// The valid targets are listed in llvm/TargetParser/IntelGPUTargetParser.def.

// REQUIRES: level_zero, aspect-ext_intel_igca
// UNSUPPORTED: true
// UNSUPPORTED-INTENDED: IGCA is not supported yet.

// RUN: %{igca} --offload-arch=igca_10 -DIGCA_TARGET='"igca_10"' %s -o %t10.out
// RUN: %{run} %t10.out
// RUN: %{igca} --offload-arch=igca_10r -DIGCA_TARGET='"igca_10r"' %s -o %t10r.out
// RUN: %{run} %t10r.out
// RUN: %{igca} --offload-arch=igca_15 -DIGCA_TARGET='"igca_15"' %s -o %t15.out
// RUN: %{run} %t15.out
// RUN: %{igca} --offload-arch=igca_15r -DIGCA_TARGET='"igca_15r"' %s -o %t15r.out
// RUN: %{run} %t15r.out
// RUN: %{igca} --offload-arch=igca_15ra -DIGCA_TARGET='"igca_15ra"' %s -o %t15ra.out
// RUN: %{run} %t15ra.out
// RUN: %{igca} --offload-arch=igca_20 -DIGCA_TARGET='"igca_20"' %s -o %t20.out
// RUN: %{run} %t20.out
// RUN: %{igca} --offload-arch=igca_20c -DIGCA_TARGET='"igca_20c"' %s -o %t20c.out
// RUN: %{run} %t20c.out
// RUN: %{igca} --offload-arch=igca_20ca -DIGCA_TARGET='"igca_20ca"' %s -o %t20ca.out
// RUN: %{run} %t20ca.out
// RUN: %{igca} --offload-arch=igca_30 -DIGCA_TARGET='"igca_30"' %s -o %t30.out
// RUN: %{run} %t30.out
// RUN: %{igca} --offload-arch=igca_30r -DIGCA_TARGET='"igca_30r"' %s -o %t30r.out
// RUN: %{run} %t30r.out
// RUN: %{igca} --offload-arch=igca_35 -DIGCA_TARGET='"igca_35"' %s -o %t35.out
// RUN: %{run} %t35.out
// RUN: %{igca} --offload-arch=igca_35r -DIGCA_TARGET='"igca_35r"' %s -o %t35r.out
// RUN: %{run} %t35r.out
// RUN: %{igca} --offload-arch=igca_35ra -DIGCA_TARGET='"igca_35ra"' %s -o %t35ra.out
// RUN: %{run} %t35ra.out
// RUN: %{igca} --offload-arch=igca_40 -DIGCA_TARGET='"igca_40"' %s -o %t40.out
// RUN: %{run} %t40.out
// RUN: %{igca} --offload-arch=igca_40r -DIGCA_TARGET='"igca_40r"' %s -o %t40r.out
// RUN: %{run} %t40r.out
// RUN: %{igca} --offload-arch=igca_50 -DIGCA_TARGET='"igca_50"' %s -o %t50.out
// RUN: %{run} %t50.out
// RUN: %{igca} --offload-arch=igca_50r -DIGCA_TARGET='"igca_50r"' %s -o %t50r.out
// RUN: %{run} %t50r.out
// RUN: %{igca} --offload-arch=igca_60 -DIGCA_TARGET='"igca_60"' %s -o %t60.out
// RUN: %{run} %t60.out
// RUN: %{igca} --offload-arch=igca_60r -DIGCA_TARGET='"igca_60r"' %s -o %t60r.out
// RUN: %{run} %t60r.out

#include "../Inputs/igca_common.hpp"

int main() {
  sycl::queue Q;
  return igca_test::check_target(Q);
}
