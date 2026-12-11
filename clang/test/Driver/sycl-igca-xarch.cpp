/// Tests for -Xarch_ with IGCA targets and Intel GPUs in --offload-arch. The
/// device compile for an Intel GPU is named after its IGCA target, so
/// -Xarch_<IGCA target> applies to it, and -Xarch_<Intel GPU> does not.

/// -Xarch_igca_40r reaches the device compile for xe-bmg-g21, and
/// -Xarch_xe-bmg-g21 gives a warning that suggests it.
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-new-driver --offload-arch=xe-bmg-g21 -Xarch_igca_40r -DFOO \
// RUN:   -Xarch_xe-bmg-g21 -DBAR -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHK-GPU
// CHK-GPU: warning: '-Xarch_xe-bmg-g21' has no effect: device code for 'xe-bmg-g21' is compiled as part of IGCA target 'igca_40r'; use '-Xarch_igca_40r', which applies to every GPU of that target
// CHK-GPU-NOT: "-D" "BAR"
// CHK-GPU: "-cc1" "-triple" "spirv64-unknown-unknown"{{.*}} "-D" "FOO"{{.*}} "-o" "{{[^"]*}}igca_40r{{[^"]*}}.bc"
// CHK-GPU-NOT: "-D" "BAR"

/// With several IGCA targets, each -Xarch_ reaches only its own device compile.
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-new-driver --offload-arch=igca_10,igca_20ca \
// RUN:   -Xarch_igca_10 -DTEN -Xarch_igca_20ca -DTWENTY -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHK-TARGETS
// CHK-TARGETS-NOT: warning:
// CHK-TARGETS: "-cc1" "-triple" "spirv64-unknown-unknown"
// CHK-TARGETS-NOT: "-D" "TWENTY"
// CHK-TARGETS-SAME: "-D" "TEN"
// CHK-TARGETS-NOT: "-D" "TWENTY"
// CHK-TARGETS-SAME: "-o" "{{[^"]*}}igca_10{{[^"]*}}.bc"
// CHK-TARGETS: "-cc1" "-triple" "spirv64-unknown-unknown"
// CHK-TARGETS-NOT: "-D" "TEN"
// CHK-TARGETS-SAME: "-D" "TWENTY"
// CHK-TARGETS-NOT: "-D" "TEN"
// CHK-TARGETS-SAME: "-o" "{{[^"]*}}igca_20ca{{[^"]*}}.bc"

/// The backend options of an image come from its own device compile, so the
/// options given with -Xarch_ apply to the image of that IGCA target only.
// RUN: %clangxx -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-new-driver --offload-arch=xe-pvc,igca_10 \
// RUN:   -Xarch_igca_20ca -ftarget-register-alloc-mode=pvc:small \
// RUN:   -Xarch_igca_10 -g -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHK-OPTS
// CHK-OPTS-NOT: warning:
// CHK-OPTS: "--image=file={{[^,]*}},triple=spirv64-unknown-unknown,arch=igca_10,kind=sycl,compile-opts=-g -ftarget-register-alloc-mode=pvc:-ze-intel-enable-auto-large-GRF-mode"
// CHK-OPTS: "--image=file={{[^,]*}},triple=spirv64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,compile-opts=-device_options pvc -ze-intel-128-GRF-per-thread"
