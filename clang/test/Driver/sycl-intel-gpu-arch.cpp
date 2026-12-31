/// Tests for Intel GPU names in --offload-arch.

/// The SYCL device libraries are left out, so that the test does not need them
/// installed. --no-offloadlib alone still links the ITT libraries, which
/// -fno-sycl-instrument-device-code leaves out.
// DEFINE: %{no_device_libs} = --no-offloadlib -fno-sycl-instrument-device-code

/// A device job is named after the IGCA target of an Intel GPU, e.g. igca_40r
/// for xe-bmg-g21.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-bmg-g21 \
// RUN:   --offload-arch=xe-dg2 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SYCL %s
// CHK-SYCL-DAG: offload, "device-sycl (spir64-unknown-unknown:igca_40r)"
// CHK-SYCL-DAG: offload, "device-sycl (spir64-unknown-unknown:igca_15ra)"

/// A device name, an alias and a numeric name of the same device result in one
/// device image for its IGCA target, with all names kept as given. The image is
/// compiled ahead of time for these Intel GPUs, so it gets the compile-opts of
/// spir64_gen, which has none for them.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   --offload-arch=xe-arl-u --offload-arch=xe_12.70.0 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-AS-GIVEN %s
// CHK-AS-GIVEN: llvm-offload-binary" "-o" "{{[^"]*}}" "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-arl-u,code=xe-mtl-u,code=xe_12.70.0"{{$}}

/// The devices are sorted, so that objects compiled for the same devices in any
/// order have the same list.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-h,xe-mtl-u -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SORTED %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u,xe-mtl-h -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-SORTED %s
// CHK-SORTED: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-h,code=xe-mtl-u"{{$}}

/// An IGCA target given directly together with one of its Intel GPUs gives one
/// device compile, which lists that GPU.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_30r,xe-mtl-u -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-MIXED-PHASES %s
// CHK-MIXED-PHASES: offload, "device-sycl (spir64-unknown-unknown:igca_30r)"
// CHK-MIXED-PHASES-NOT: device-sycl (spir
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_30r,xe-mtl-u -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-MIXED %s
// CHK-MIXED: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u"{{$}}

/// The compile-opts of an image compiled ahead of time for xe-pvc are those of
/// spir64_gen for pvc, which ocloc takes as given.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-OPTS %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc -O0 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-OPTS-O0 %s
// CHK-PVC-OPTS: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"{{$}}
// CHK-PVC-OPTS-O0: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode -options -cl-opt-disable"{{$}}
/// ocloc matches -device_options to a name in its -device list, which holds
/// the Intel GPUs without "xe-" or "xe_". So the device version number of
/// xe-pvc, xe_12.60.7, gets -device_options 12.60.7, also for the options from
/// -ftarget-register-alloc-mode. If PVC is given by both names, ocloc gets it
/// once, by the first name, xe-pvc, so the options use "pvc" only.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe_12.60.7 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-NUMERIC-OPTS %s
// CHK-PVC-NUMERIC-OPTS: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe_12.60.7,compile-opts=-device_options 12.60.7 -ze-intel-enable-auto-large-GRF-mode"{{$}}
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe_12.60.7 \
// RUN:   -ftarget-register-alloc-mode=pvc:large -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-NUMERIC-REGALLOC %s
// CHK-PVC-NUMERIC-REGALLOC: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe_12.60.7,compile-opts=-device_options 12.60.7 -ze-opt-large-register-file"{{$}}
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc,xe_12.60.7 \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-PVC-BOTH-OPTS %s
// CHK-PVC-BOTH-OPTS: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,code=xe_12.60.7,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"{{$}}
/// The default GRF mode is given for xe-pvc only, also when the image is
/// compiled for other Intel GPUs too.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc,xe-pvc-vg -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-GROUP-OPTS %s
// CHK-PVC-GROUP-OPTS: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc,code=xe-pvc-vg,compile-opts=-device_options pvc -ze-intel-enable-auto-large-GRF-mode"{{$}}
/// xe-pvc-vg shares the IGCA target of xe-pvc but is not PVC, so it gets no
/// compile-opts.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc-vg -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-PVC-VG-OPTS %s
// CHK-PVC-VG-OPTS: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_20ca,kind=sycl,code=xe-pvc-vg"{{$}}

/// -fsycl-fp64-conv-emu is kept for an IGCA target with Intel GPUs, which is
/// compiled ahead of time, and ignored with a warning for an IGCA target alone.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-AOT %s \
// RUN:       --implicit-check-not="warning: '-fsycl-fp64-conv-emu'"
// CHK-FP64-AOT: "-fsycl-is-device"{{.*}} "-fsycl-fp64-conv-emu"
// CHK-FP64-AOT: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-u,compile-opts=-options -ze-fp64-gen-conv-emu"{{$}}
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_30r \
// RUN:   -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-JIT %s \
// RUN:       --implicit-check-not='"-fsycl-fp64-conv-emu"'
// CHK-FP64-JIT: warning: '-fsycl-fp64-conv-emu' option is supported only for AOT compilation of Intel GPUs
/// The warning is given once, also for several values that ignore the option.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown \
// RUN:   --offload-arch=igca_30r,igca_40r,generic,xe-mtl-u \
// RUN:   -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-ONCE %s
// CHK-FP64-ONCE-COUNT-1: warning: '-fsycl-fp64-conv-emu' option is supported only for AOT compilation of Intel GPUs
// CHK-FP64-ONCE-NOT: warning: '-fsycl-fp64-conv-emu'
/// No warning when an IGCA target is given together with one of its Intel
/// GPUs, in either order: the one device job is compiled ahead of time.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_30r,xe-mtl-u \
// RUN:   -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-AOT %s \
// RUN:       --implicit-check-not="warning: '-fsycl-fp64-conv-emu'"
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u,igca_30r \
// RUN:   -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-AOT %s \
// RUN:       --implicit-check-not="warning: '-fsycl-fp64-conv-emu'"
/// The old offloading model, the default for -fsycl, and OpenMP on SPIR-V
/// still get the warning.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   -fsycl-targets=spirv64 --no-offload-new-driver -fsycl-fp64-conv-emu \
// RUN:   -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-WARN %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=spirv64-intel -nogpulib -fsycl-fp64-conv-emu -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-FP64-WARN %s
// CHK-FP64-WARN: warning: '-fsycl-fp64-conv-emu' option is supported only for AOT compilation of Intel GPUs

/// ocloc gets the GPUs from --offload-arch, so a -device from the user is an
/// error.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend "-device pvc" -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend=spir64-unknown-unknown "-device pvc" -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE %s
// CHK-USER-DEVICE: error: '-device' is not supported with '--offload-arch=xe-mtl-u'
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u,xe-mtl-h \
// RUN:   -Xsycl-target-backend "-device pvc" -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE-TWO %s
// CHK-USER-DEVICE-TWO: error: '-device' is not supported with '--offload-arch=xe-mtl-h,xe-mtl-u'
/// The same with "-device" and its value given as two separate values.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend -device -Xsycl-target-backend pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE %s
/// The error is given once, also for two source files.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend "-device pvc" -c %s %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE-ONCE %s
// CHK-USER-DEVICE-ONCE-COUNT-1: error: '-device' is not supported with '--offload-arch=xe-mtl-u'
// CHK-USER-DEVICE-ONCE-NOT: error: '-device'
/// The same with "-device=pvc". Other options that start with -device, e.g.
/// -device_options, are not an error.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend -device=pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-USER-DEVICE %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u \
// RUN:   -Xsycl-target-backend "-device_options mtl-u -ze-opt-large-register-file" \
// RUN:   -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-DEVICE-OPTIONS %s \
// RUN:       --implicit-check-not=error:
// CHK-DEVICE-OPTIONS: compile-opts={{.*}}-device_options mtl-u -ze-opt-large-register-file

/// An IGCA target given directly lists no devices, and its SPIR-V image gets
/// the JIT compile-opts for the default GRF mode.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=igca_30r -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-IGCA-ONLY %s
// CHK-IGCA-ONLY: "--image=file={{[^"]*}},triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,compile-opts=

/// -Xarch_ names the IGCA target of the device compile, not an Intel GPU, as
/// one device compile can be for several Intel GPUs.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc -Xarch_igca_20ca -DFOO -Xarch_xe-pvc -DBAR \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-XARCH %s
// CHK-XARCH: warning: argument unused during compilation: '-Xarch_xe-pvc -DBAR'
// CHK-XARCH-NOT: "-D" "BAR"
// CHK-XARCH: "-cc1" "-triple" "spir64-unknown-unknown"{{.*}} "-D" "FOO"
// CHK-XARCH-NOT: "-D" "BAR"

/// Static libraries are searched for the IGCA target of an Intel GPU, once for
/// Intel GPUs that share it.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-mtl-u,xe-mtl-h %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-EXTRACT %s
// CHK-EXTRACT: clang-linker-wrapper"
// CHK-EXTRACT-SAME: "--should-extract=igca_30r"
// CHK-EXTRACT-NOT: --should-extract=

/// Without --offload-targets, an Intel GPU (by name or numeric device name), an
/// IGCA target or "generic" picks spir64-unknown-unknown, and the Intel GPUs
/// that share an IGCA target give one device job. An Intel CPU instead keeps
/// the SPIR AOT triple from OffloadArchToTriple (spir64_x86_64).
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-arch=xe-pvc --offload-arch=xe-bmg-g21 --offload-arch=graniterapids \
// RUN:   --offload-arch=generic --offload-arch=igca_20ca --offload-arch=xe_12.60.7 \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-NO-TARGETS %s \
// RUN:       --implicit-check-not="device-sycl (spir64_gen"
// CHK-NO-TARGETS-DAG: offload, "device-sycl (spir64_x86_64-unknown-unknown:graniterapids)"
// CHK-NO-TARGETS-DAG: offload, "device-sycl (spir64-unknown-unknown:generic)"
// CHK-NO-TARGETS-DAG: offload, "device-sycl (spir64-unknown-unknown:igca_20ca)"
// CHK-NO-TARGETS-DAG: offload, "device-sycl (spir64-unknown-unknown:igca_40r)"
// CHK-NO-TARGETS: assembler, {{.*}}, object, (host-sycl)
/// A 32-bit host picks spir-unknown-unknown, which has no IGCA targets.
// RUN: not %clang -ccc-print-phases --target=i386-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-IGCA-TRIPLE -DARCH=xe-pvc \
// RUN:       -DTRIPLE=spir-unknown-unknown %s
// RUN: %clang -ccc-print-phases --target=i386-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} --offload-arch=generic -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NO-TARGETS-32 %s
// CHK-NO-TARGETS-32: offload, "device-sycl (spir-unknown-unknown:generic)"
/// Two aliases of one device make one device job, and --no-offload-arch
/// removes a name.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-arch=xe-mtl-u --offload-arch=xe-arl-u --offload-arch=xe-pvc \
// RUN:   --no-offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NO-TARGETS-AS-GIVEN %s \
// RUN:       --implicit-check-not=igca_20ca --implicit-check-not="device-sycl (spir64_gen"
// CHK-NO-TARGETS-AS-GIVEN: offload, "device-sycl (spir64-unknown-unknown:igca_30r)"

/// An old Intel GPU name from the legacy -march option has no IGCA target, so
/// it is kept as given.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-new-driver \
// RUN:   --offload-targets=spirv64-unknown-unknown -Xarch_device -march=pvc \
// RUN:   %{no_device_libs} -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-MARCH-OLD-NAME %s
// CHK-MARCH-OLD-NAME: "--image=file={{[^"]*}},triple=spirv64-unknown-unknown,arch=pvc,kind=sycl

/// As for CUDA and HIP, -foffload-via-llvm gives the inferred target the LLVM
/// environment.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl -foffload-via-llvm \
// RUN:   %{no_device_libs} --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-VIA-LLVM %s
// CHK-VIA-LLVM: "-cc1" "-triple" "spir64-unknown-unknown-llvm"

/// Only SYCL infers a target from an Intel name.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -x cuda -nocudainc \
// RUN:   -nocudalib --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-CUDA %s
// CHK-CUDA: error: unsupported CUDA gpu architecture: xe-pvc

/// On spir64-unknown-unknown or a plain SPIR-V target, a SYCL device must be an
/// Intel GPU or CPU, an IGCA target (e.g. igca_20ca) or "generic".
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pcv -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-ARCH %s
// CHK-BAD-ARCH: error: unsupported SYCL gpu architecture: xe-pcv
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe_12.60. -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-ARCH-NUM %s
// CHK-BAD-ARCH-NUM: error: unsupported SYCL gpu architecture: xe_12.60.

/// A GPU from another vendor is not a SYCL device on spir64-unknown-unknown or
/// a plain SPIR-V target.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=sm_80 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-OTHER-VENDOR -DARCH=sm_80 %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=gfx906 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-OTHER-VENDOR -DARCH=gfx906 %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=gfx90a:xnack+ -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-OTHER-VENDOR -DARCH=gfx90a:xnack+ %s
// CHK-OTHER-VENDOR: error: unsupported SYCL gpu architecture: [[ARCH]]
// CHK-OTHER-VENDOR-NOT: llvm-offload-binary

/// A numeric device name, e.g. xe_40.11.0, is an error unless its device version
/// number is a known Intel GPU.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe_40.11.0 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-ARCH-UNLISTED %s
// CHK-BAD-ARCH-UNLISTED: error: unsupported SYCL gpu architecture: xe_40.11.0
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-arch=xe_40.11.0 -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-ARCH-UNLISTED-INFER %s
// CHK-BAD-ARCH-UNLISTED-INFER: error: unsupported offload gpu architecture: xe_40.11.0
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc:garbage -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-ARCH-SUFFIX %s
// CHK-BAD-ARCH-SUFFIX: error: unsupported SYCL gpu architecture: xe-pvc:garbage
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=generic:foo -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-GENERIC %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-arch=generic:foo -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-GENERIC %s
// CHK-BAD-GENERIC: error: unsupported SYCL gpu architecture: generic:foo

/// As for CUDA and HIP, --no-offload-arch is checked too when the target is
/// given.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=xe-pvc \
// RUN:   --no-offload-arch=foo -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-BAD-NO-ARCH %s
// CHK-BAD-NO-ARCH: error: unsupported SYCL gpu architecture: foo

/// Only spir64-unknown-unknown and a plain SPIR-V target are checked.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spirv64-intel --offload-arch=foo -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-CHECKED %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl %{no_device_libs} \
// RUN:   --offload-targets=spirv64-unknown-amdhsa --offload-arch=foo -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-CHECKED %s
// CHK-NOT-CHECKED-NOT: error:

/// An Intel GPU name is compiled only for spir64-unknown-unknown, and an Intel
/// CPU name needs spir64-unknown-unknown or a plain SPIR-V target.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-IGCA-TRIPLE -DARCH=xe-pvc -DTRIPLE=spirv64-unknown-unknown %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-intel-unknown --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-IGCA-TRIPLE -DARCH=xe-pvc -DTRIPLE=spir64-intel-unknown %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   -fsycl-targets=intel_gpu_pvc --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-IGCA-TRIPLE -DARCH=xe-pvc -DTRIPLE=spir64_gen-unknown-unknown %s
// CHK-NOT-IGCA-TRIPLE: error: the target architecture '[[ARCH]]' is not supported by the target '[[TRIPLE]]'
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-intel --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-PLAIN -DARCH=xe-pvc -DTRIPLE=spirv64-intel %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-amd-amdhsa --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-PLAIN -DARCH=xe-pvc -DTRIPLE=spirv64-amd-amdhsa %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-unknown-amdhsa --offload-arch=xe-pvc -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-PLAIN -DARCH=xe-pvc -DTRIPLE=spirv64-unknown-amdhsa %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-intel --offload-arch=graniterapids -c %s 2>&1 \
// RUN:   | FileCheck -check-prefixes=CHK-NOT-PLAIN -DARCH=graniterapids -DTRIPLE=spirv64-intel %s
// CHK-NOT-PLAIN: error: the target architecture '[[ARCH]]' is not supported by the target '[[TRIPLE]]'

/// An Intel CPU is accepted on spir64-unknown-unknown and on a plain SPIR-V
/// target.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spir64-unknown-unknown --offload-arch=graniterapids \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-GOOD-ARCH -DTRIPLE=spir64 %s
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   %{no_device_libs} \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=graniterapids \
// RUN:   -c %s 2>&1 | FileCheck -check-prefixes=CHK-GOOD-ARCH -DTRIPLE=spirv64 %s
// CHK-GOOD-ARCH: offload, "device-sycl ([[TRIPLE]]-unknown-unknown:graniterapids)"
