/// SYCL device code for Intel GPUs is compiled once per IGCA target. At link
/// time, SYCL device code for the same IGCA target and devices is linked
/// together, and the devices are passed on with --code. The linked device code
/// is compiled ahead of time for these devices.

// REQUIRES: x86-registered-target
// UNSUPPORTED: system-windows

/// The SYCL device libraries are left out, so that the test does not need them
/// installed. --no-offloadlib alone still links the ITT libraries, which
/// -fno-sycl-instrument-device-code leaves out.
// DEFINE: %{no_device_libs} = --no-offloadlib -fno-sycl-instrument-device-code

// RUN: %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-u,xe-mtl-h -c %s -o %t-uh-a.o
// RUN: %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-h,xe-mtl-u -c %s -o %t-uh-b.o
// RUN: %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-u -c %s -o %t-u.o

/// xe-mtl-u and xe-mtl-h share igca_30r, so the SYCL device code of both
/// objects is linked together.
/// FIXME: intel/llvm does not default -fsycl to the new offloading driver, and
/// its clang-linker-wrapper links SYCL device code in-process (llvm-link,
/// sycl-post-link, llvm-spirv) instead of calling clang --sycl-link with
/// -Xlinker --code=<device> as upstream does since
/// https://github.com/llvm/llvm-project/pull/239010. The device list is
/// checked in the names of the extracted device images and in the ocloc
/// -device option instead. ocloc does not accept the "xe-" prefix of the device
/// names yet, so it is dropped.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-uh-a.o %t-uh-b.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SAME-DEVICES
// SAME-DEVICES:      spirv-to-ir-wrapper" {{[^ ]*}}.tmp-uh-a-spirv64-unknown-unknown-igca_30r.xe-mtl-h.xe-mtl-u-{{[^ ]*}}.bc -o [[UH_A:[^ ]*\.bc]]
// SAME-DEVICES-NEXT: spirv-to-ir-wrapper" {{[^ ]*}}.tmp-uh-b-spirv64-unknown-unknown-igca_30r.xe-mtl-h.xe-mtl-u-{{[^ ]*}}.bc -o [[UH_B:[^ ]*\.bc]]
// SAME-DEVICES-NEXT: llvm-link" --suppress-warnings [[UH_A]] [[UH_B]] -o
// SAME-DEVICES-NEXT: sycl-post-link"{{.*}} -spec-const=native
// SAME-DEVICES-NEXT: llvm-spirv"
// SAME-DEVICES-NEXT: ocloc" {{.*}}-device mtl-h,mtl-u{{ }}
// SAME-DEVICES-NEXT: offload-wrapper:
// SAME-DEVICES-NOT:  spirv-to-ir-wrapper"
// SAME-DEVICES-NOT:  llvm-link"

/// An object compiled for xe-mtl-u only has a different list of devices, so its
/// SYCL device code is linked and compiled ahead of time separately.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-u.o %t-uh-a.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DIFFERENT-DEVICES
// DIFFERENT-DEVICES:      spirv-to-ir-wrapper" {{[^ ]*}}.tmp-u-spirv64-unknown-unknown-igca_30r.xe-mtl-u-{{[^ ]*}}.bc -o [[U:[^ ]*\.bc]]
// DIFFERENT-DEVICES-NEXT: llvm-link" --suppress-warnings [[U]] -o
// DIFFERENT-DEVICES-NEXT: sycl-post-link"
// DIFFERENT-DEVICES-NEXT: llvm-spirv"
// DIFFERENT-DEVICES-NEXT: ocloc" {{.*}}-device mtl-u{{ }}
// DIFFERENT-DEVICES-NEXT: offload-wrapper:
// DIFFERENT-DEVICES:      spirv-to-ir-wrapper" {{[^ ]*}}.tmp-uh-a-spirv64-unknown-unknown-igca_30r.xe-mtl-h.xe-mtl-u-{{[^ ]*}}.bc -o [[UH:[^ ]*\.bc]]
// DIFFERENT-DEVICES-NEXT: llvm-link" --suppress-warnings [[UH]] -o
// DIFFERENT-DEVICES-NEXT: sycl-post-link"
// DIFFERENT-DEVICES-NEXT: llvm-spirv"
// DIFFERENT-DEVICES-NEXT: ocloc" {{.*}}-device mtl-h,mtl-u{{ }}
// DIFFERENT-DEVICES-NEXT: offload-wrapper:

/// ocloc gets the Intel GPUs from the code list, so a -device given when
/// linking objects, where the driver does not check it, is an error.
// RUN: not %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe-mtl-u -Xsycl-target-linker "-device bmg" %t-u.o \
// RUN:   -Xlinker --dry-run -o %t.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK-DEVICE --implicit-check-not=ocloc
// LINK-DEVICE: error: '-device' is not supported with '--offload-arch=xe-mtl-u'
// RUN: not %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe-mtl-u -Xsycl-target-backend -device=pvc %t-u.o \
// RUN:   -Xlinker --dry-run -o %t.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK-DEVICE --implicit-check-not=ocloc

/// --no-offload-embed-virtual-arch drops the SPIR-V from the ocloc output.
// RUN: %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe-mtl-u --no-offload-embed-virtual-arch -c %s \
// RUN:   -o %t-u-no-embed.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-u-no-embed.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-EMBED
// NO-EMBED: ocloc" {{.*}}-device mtl-u -exclude_ir

/// If only some objects use --no-offload-embed-virtual-arch, the SPIR-V is
/// kept.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-u-no-embed.o %t-u.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MIXED-EMBED \
// RUN:       --implicit-check-not=-exclude_ir
// MIXED-EMBED: warning: not all device images for 'igca_30r' with code 'xe-mtl-u' were compiled with --no-offload-embed-virtual-arch; keeping the virtual architecture code
// MIXED-EMBED: ocloc" {{.*}}-device mtl-u{{ }}

/// ocloc gets the device version number of a numeric device name, e.g. 12.60.7
/// for xe_12.60.7.
// RUN: %clang --offload-new-driver -fsycl %{no_device_libs} \
// RUN:   --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe_12.60.7 -c %s -o %t-numeric.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-numeric.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NUMERIC
// NUMERIC: ocloc" {{.*}}-device 12.60.7{{ }}
