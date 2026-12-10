/// SYCL device code for Intel GPUs is compiled once per IGCA target. At link
/// time, SYCL device code for the same IGCA target and devices is linked
/// together, and the devices are passed on with --code. The linked device code
/// is compiled ahead of time for these devices.

// REQUIRES: x86-registered-target
// UNSUPPORTED: system-windows

// RUN: %clang --offload-new-driver -fsycl --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-u,xe-mtl-h -c %s -o %t-uh-a.o
// RUN: %clang --offload-new-driver -fsycl --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-h,xe-mtl-u -c %s -o %t-uh-b.o
// RUN: %clang --offload-new-driver -fsycl --target=x86_64-unknown-linux-gnu \
// RUN:   -fsycl-targets=spirv64-unknown-unknown --offload-arch=xe-mtl-u -c %s -o %t-u.o

/// xe-mtl-u and xe-mtl-h share igca_30r, so the SYCL device code of both
/// objects is linked together.
/// FIXME: sycl-web does not default -fsycl to the new offloading driver, and its
/// clang-linker-wrapper links SYCL device code in-process (llvm-link,
/// sycl-post-link, llvm-spirv) instead of calling clang --sycl-link with
/// -Xlinker --code=<device> as upstream #239010 does. The device list is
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
// SAME-DEVICES-NEXT: ocloc" {{.*}}-device mtl-h,mtl-u {{.*}}
// SAME-DEVICES-NEXT: offload-wrapper:
// SAME-DEVICES-NOT:  spirv-to-ir-wrapper"
// SAME-DEVICES-NOT:  llvm-link"

/// An object compiled for xe-mtl-u only has a different list of devices, so its
/// SYCL device code is linked and compiled ahead of time separately.
/// FIXME: These checks fail with the uber-module link flow of
/// clang-linker-wrapper, which links the IGCA targets together and slices them
/// (see createIGCAUberModules), for three reasons:
/// 1. The flow first links the device code of every IGCA target group
///    (spirv-to-ir-wrapper and llvm-link for each group), and only then runs
///    sycl-post-link, llvm-spirv and ocloc for each group, because slicing needs
///    the linked device code of all groups. The checks expect the steps of one
///    group to come before those of the next.
/// 2. The groups are sorted by (arch, code list, triple), so the group for
///    xe-mtl-h,xe-mtl-u comes before the one for xe-mtl-u.
/// 3. With --dry-run, sycl-post-link does not run, so no device image seems to
///    have kernels. Device images without kernels are grouped by their order
///    (this is needed for the bfloat16 device library images), so the two
///    ocloc outputs are combined with "ocloc concat" into one uber-module,
///    and there is one offload-wrapper step instead of two.
/// Without --dry-run, the flow gives what this test intends when the objects
/// have different kernels: two device images, compiled with -device mtl-u and
/// -device mtl-h,mtl-u, and no ocloc concat. When the objects have the same
/// kernels, e.g. because they are compiled from the same source as here, the
/// device images are combined into one uber-module, and Level Zero picks the
/// one for the device. A source without kernels, like this one, gives no
/// device images at all. To test this case, compile objects with different
/// kernels, link them without --dry-run with a fake ocloc that copies its input
/// (see linker-wrapper-sycl-igca-per-target-props.cpp), and check the ocloc
/// commands with -wrapper-verbose, without -NEXT across the groups.
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-u.o %t-uh-a.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=DIFFERENT-DEVICES
// DIFFERENT-DEVICES:      spirv-to-ir-wrapper" {{[^ ]*}}.tmp-u-spirv64-unknown-unknown-igca_30r.xe-mtl-u-{{[^ ]*}}.bc -o [[U:[^ ]*\.bc]]
// DIFFERENT-DEVICES-NEXT: llvm-link" --suppress-warnings [[U]] -o
// DIFFERENT-DEVICES-NEXT: sycl-post-link"
// DIFFERENT-DEVICES-NEXT: llvm-spirv"
// DIFFERENT-DEVICES-NEXT: ocloc" {{.*}}-device mtl-u {{.*}}
// DIFFERENT-DEVICES-NEXT: offload-wrapper:
// DIFFERENT-DEVICES:      spirv-to-ir-wrapper" {{[^ ]*}}.tmp-uh-a-spirv64-unknown-unknown-igca_30r.xe-mtl-h.xe-mtl-u-{{[^ ]*}}.bc -o [[UH:[^ ]*\.bc]]
// DIFFERENT-DEVICES-NEXT: llvm-link" --suppress-warnings [[UH]] -o
// DIFFERENT-DEVICES-NEXT: sycl-post-link"
// DIFFERENT-DEVICES-NEXT: llvm-spirv"
// DIFFERENT-DEVICES-NEXT: ocloc" {{.*}}-device mtl-h,mtl-u {{.*}}
// DIFFERENT-DEVICES-NEXT: offload-wrapper:

/// --no-offload-embed-virtual-arch drops the SPIR-V from the ocloc output.
// RUN: %clang --offload-new-driver -fsycl --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe-mtl-u --no-offload-embed-virtual-arch -c %s \
// RUN:   -o %t-u-no-embed.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-u-no-embed.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NO-EMBED
// NO-EMBED: ocloc" {{.*}}-device mtl-u -exclude_ir {{.*}}

/// ocloc gets the IP version of a numeric name, e.g. 12.60.7 for xe_12.60.7.
// RUN: %clang --offload-new-driver -fsycl --target=x86_64-unknown-linux-gnu \
// RUN:   --offload-arch=xe_12.60.7 -c %s -o %t-numeric.o
// RUN: clang-linker-wrapper --host-triple=x86_64-unknown-linux-gnu --dry-run \
// RUN:   --linker-path=/usr/bin/ld %t-numeric.o -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NUMERIC
// NUMERIC: ocloc" {{.*}}-device 12.60.7 {{.*}}
