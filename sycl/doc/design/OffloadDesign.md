# Proposed design for offloading model

## Introduction

This document covers the proposed design for using the new offloading model for
the DPC++ Compiler.  This leverages the existing community Offloading
design [OffloadingDesign][1] which covers the Clang driver and code generation
steps for creating offloading applications.

[1]: <https://github.com/intel/llvm/blob/clang/docs/OffloadingDesign.rst>

The current offloading model is completely encapsulated within the Clang
Compiler Driver requiring the driver to perform all of the additional steps
for generating the host and device compilation passes.  The Driver is also
responsible for initiating any of the link-time processing that occurs for
each device target.

The updated offloading model removes much of the functionality that is
performed during the link phase of the offloading compilation from the driver
and moves it to a `clang-linker-wrapper` tool.

Below is a general representation of the overall offloading flow that is
performed during a full compilation from source to final executable.  The
compiler driver is responsible for creating the fat object and the
`clang-linker-wrapper` tool is responsible for the general functionality that is
performed during the link.

![High level view of the offloading flow](images/OffloadGeneralFlow.svg
 "General Offload Flow")

*Diagram 1: General Offload Flow*

## Fat Binary Generation

The generation of the fat binary will be controlled by the driver.  The model
from the community is generating the fat binary as a secondary process when
creating the host object.  Generation will be separated from the host
compilation step.  This is being done to enable proper support for using an
external host compiler as well as taking advantage of potential parallelism
during compilation of both the host and target device binaries.

The fat object in the new model is generated during the host compilation.
The host compilation takes an additional argument which points to the device
binary which will be embedded in the final object.  Generation will be
separated out to allow for potential parallelism during compilation of both the
host and target device binaries.

![Creating the fat object](images/OffloadFatObject.svg
 "Fat Object Generation")

*Diagram 2: Fat Object Generation*

### Packager

When dealing with multiple device binaries, an additional step is performed to
package the multiple device binaries before being added to the host object.
This additional step is performed with the `llvm-offload-binary` taking
image inputs containing information relating to the target triple,
architecture setting and offloading kind.

The `llvm-offload-binary` is run during 'fat object' generation regardless
of the number of device binaries being added to the conglomerate fat object.
The device binaries are contained in what is designated as an ‘Offload Binary’.
These binaries can reside in a variety of binary formats including Bitcode
files, ELF objects, executables and shared objects, COFF objects, archives or
simply stored as an offload binary.

We should have the ability to package SPIR-V based device binaries in the
offload section of any given binary.  These device binaries will be packaged
as normal with the packager and placed within the given section.

Example usage of the external `llvm-offload-binary` call:

`llvm-offload-binary --image=file=<name>,triple=<triple>,arch=<arch>,kind=<kind>`

An image for an IGCA target, e.g. `igca_30r`, also has one `code=<device>` entry
for each Intel GPU to compile it for ahead of time.  See
[Intel GPUs with --offload-arch](#intel-gpus-with---offload-arch).

## Clang Linker Wrapper

The `clang-linker-wrapper` provides the interface to perform the needed link
steps when consuming fat binaries.  The linker wrapper performs a majority of
the work involved during the link step during an offload compilation,
significantly reducing the amount of work that is occurring in the compiler
driver.  From the compilation perspective, the linker wrapper replaces the
typical call to the host link.  This allows for the responsibility of the
compiler driver to be nearly identical when performing a regular compilation
vs an offloading compilation.

From a high level, using the `clang-linker-wrapper` provides a few benefits:
 - Moves all of the device linking responsibility out of the compiler driver.
 - Allows for a more direct ability to perform linking for offloading without
   requiring the use of the driver, using more linker like calls.
 - Provides additional flexibility with the ability to dynamically modify
   the toolchain execution.

Example usage of the external `clang-linker-wrapper` call:

`clang-linker-wrapper <wrapper opts> -- <linker opts>`

### Device Extraction

During the compilation step, the device binaries are embedded in a section of
the host binary. When performing the link, this section is extracted from the
object and mapped according to the device kind.  The `clang-linker-wrapper`
is responsible for examining all of the input binaries, grabbing the embedded
device binaries and determining any additional device linking paths that need
to be taken.

For example, when an embedded device binary is of the `OFK_SYCL` kind and of
the `spir64_gen` architecture triple, the resulting extracted binary is linked,
post-link processed and converted to SPIR-V before being passed to `ocloc` to
generate the final device binary. Backend and linker options are passed as
`--device-linker=sycl:spir64_gen-unknown-unknown[/<arch>]=--ocloc-options=<arg>`
and applied to `ocloc`. Unprefixed options are ignored.

The triple alone does not always determine whether an image is compiled ahead
of time. A `spir64` image for an IGCA target with `code` entries is also passed
to `ocloc`; without `code` entries it stays SPIR-V. Images are linked together
only if they have the same IGCA target and the same `code` entries.

Binaries generated during the offload compilation will be 'bundled' together
to create a conglomerate fat binary.  Depending on the type of binary, the
device is embedded as follows:

#### Objects

Object types considered are COFF objects, ELF executables, ELF relocatable
objects and ELF shared objects.  The device section of the object is in a
section marked by `.llvm.offloading` for COFF objects.  For ELF files, there is
a section marked with the `LLVM_OFFLOADING` type.

#### Bitcode

The section which contains the offloading data is from the `.llvm.offloading`
section within the `llvm.embedded.object` metadata.

#### Offload Binary

The binary itself can be represented by just an offload binary, not requiring
to be in a section of another binary.  This representation is used for any
kind of device only binary that is created.  The device only binaries are
represented by the file generated from the [Packager](#packager).

#### Archives

Each item in the archive will be extracted and will be individually checked for
the file type, properly performing extraction based on the file types already
listed above.

#### Support of existing fat object format

The current model generates fat objects using the `clang-offload-bundler`
tool.  This tool creates a binary that contains individual sections that are
labeled with `__CLANG_OFFLOAD_BUNDLE__kind-triple`.  This format does not
match the new format as described above.  To enable an ease of transition
from the old model to the new model, support will be added that allows for
support of identifying and extracting device binaries that are using the old
model.

It is expected that all new binaries generated with the updated offloading
model will represent the embedded fat object format, moving away from the
`clang-offload-bundler` usage.  We will not support a mixing of fat object
formats such as objects created with the bundler combined with embedded objects
in a single archive or objects created with an embedded offload section and
additional sections generated with the bundler.

### Device Linking

During this phase, all of the individual device binaries that are extracted and
are associated with a given target are worked on given the type of binary we
are working with.  The default device code is typically represented in LLVM-IR
which requires an additional link step of the device code before being
wrapped and integrated into the final executable.  As mentioned in
[Packager](#packager) device representation in SPIR-V should be considered
with the ability to link native SPIR-V modules.  Performing the device link
against LLVM-IR is performed by `llvm-link`.

To reduce the potential size of the linked device binary, an additional host
link step is performed to gather dependency information when static device
libraries are being compiled.  This information is sent through the
`clang-offload-deps` tool to generate a dependency IR file which is used
during the device link step.

The use of the clang-linker-wrapper introduces the support of LTO for
device code.  We can leverage this and move away from the dependency gathering
information step with 'clang-offload-deps' and use thinLTO for device code.

There are multiple device linking steps that also occur.  The first step links
together all of the objects and the required device libraries.  The second is
performed including all of optional device libraries, the static device
libraries and the dependency information that was gathered above.  This link
step is performed with `--only-needed` to streamline the final device binary.

A list of device libraries that need to linked in with user code is provided by
the driver.  The driver is also responsible for letting the
`clang-linker-wrapper` know the location of the device libraries.

|            Option                    |   Expected Behavior   |
|--------------------------------------|-----------------------|
| `--sycl-device-libraries=<arg>`      | A comma separated list of device libraries that are linked during the device link |
| `--sycl-device-library-location=<arg>`    | The location in which the device libraries reside |

*Table: Options to pass device libraries to the clang-linker-wrapper*

The device libraries are controlled via the `-fno-sycl-device-lib=arg` option
where the driver determines based on this option which libraries to tell the
linker wrapper to pull in.

### Post-link and SPIR-V translation

After the device binaries are linked together, two additional steps are
performed to prepare the device binary for consumption by an offline compilation
tool for AOT or to be wrapped for JIT processing.

The `sycl-post-link` tool is used after the device link is performed,
applying any changes such as optimizations and code splitting before passing
off to the `llvm-spirv` tool, which translates the LLVM-IR to SPIR-V.

|            Option                    |   Expected Behavior   |
|--------------------------------------|-----------------------|
| `--sycl-post-link-options=<arg>`     | Options that will control sycl-post-link step |
| `--llvm-spirv-options=<arg>`         | Options that will control llvm-spirv step |

*Table: Options to pass sycl-post-link and llvm-spirv options to the clang-linker-wrapper*

Options that will be used by clang-linker-wrapper when invoking the `sycl-post-link`
tool are provided by the driver via the `--sycl-post-link-options=<arg>` option.
Options that will be used by clang-linker-wrapper when invoking the `llvm-spirv`
tool are provided by the driver via the `--llvm-spirv-options=<arg>` option.

### Ahead Of Time Compilation

The updated offloading model will integrate the Ahead of Time (AOT) compilation
behaviors into the clang-linker-wrapper.  The actions will typically take place
after the device link, post link, and LLVM-IR to SPIR-V translation steps.

Regardless of the AOT target, the flow is similar, only modifying the offline
compiler that is used to create the target device image.  It is expected that
the offline compiler will also use unique command lines specific to the tool
to create the image.

To support the needed option passing triggered by use of the
`-Xsycl-target-backend` option and implied options based on the optional
device behaviors for AOT compilations for GPU and CPU, new command line
interfaces are needed to pass along this information.

| Target | Triple        | Offline Tool   | Option for Additional Args                                       |
|--------|---------------|----------------|------------------------------------------------------------------|
| CPU    | spir64_x86_64 | opencl-aot     | `--device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=<arg>` |
| GPU    | spir64_gen    | ocloc          | `--device-linker=sycl:spir64_gen-unknown-unknown[/<arch>]=--ocloc-options=<arg>` |
| GPU (`--offload-arch`) | spir64, with an IGCA target and `code` entries | ocloc | `--device-linker=sycl:spir64-unknown-unknown=--ocloc-options=<arg>` |

*Table: Ahead of Time Info*

### NoRDC Mode support

For the Old Offload Model support of NoRDC Mode see [NonRelocatableDeviceCode.md](NonRelocatableDeviceCode.md).

If `-fno-sycl-rdc` is specified, the compiler finalizes device code and performs
offload processing on every module individually during compile time.

With the new offload model, `-fno-sycl-rdc` is specified at the compile step:
```
clang++ --offload-new-driver -fsycl -fsycl-targets=T -fno-sycl-rdc input1.cpp -c -o object1.o
clang++ --offload-new-driver -fsycl -fsycl-targets=T -fno-sycl-rdc input2.cpp -c -o object2.o
clang++ --offload-new-driver -fsycl -fsycl-targets=T object1.o object2.o -o a.out
```
Only one SYCL offloading target is currently supported with `-fno-sycl-rdc`.

`clang-linker-wrapper --no-sycl-rdc --emit-fatbin-only` is invoked per
translation unit at compile time to finalize each TU's device code
independently. It outputs a wrapper module in bitcode form that holds the
device images and the registration descriptor expected by the SYCL runtime.
The host compilation receives it with `-foffload-include-binary` and links it
into the host module, so the device images are registered at program startup
and the final link performs no SYCL device linking for these objects.

#### Format of mapped device options
The wrapper accepts `--device-compiler=[<kind>:][<triple>[/<arch>]=]<value>`
and `--device-linker=[<kind>:][<triple>[/<arch>]=]<value>`. For SYCL SPIR JIT,
`<value>` must start with `--jit-compiler-options=` or
`--jit-linker-options=` respectively. For SYCL AOT, both backend and linker
arguments use `--device-linker=` with `--ocloc-options=` (GPU) or
`--opencl-aot-options=` (CPU). Each option token is passed separately;
unprefixed options are ignored.

The target selection components are:
- `<kind>` : specifies the offloading kind (e.g., sycl, hip, openmp) and is optional.
- `<triple>` : specifies the target triple (e.g., `spir64_gen-unknown-unknown`, `spir64_x86_64-unknown-unknown`) and is optional.
- `<arch>` : optional architecture qualifier appended to the triple after a `/`. Used for `spir64_gen`, where a single triple may back several GPU architectures.
- `<value>` : a single option token for the selected tool. Multi-token option strings use multiple occurrences with the same key.

In clang-linker-wrapper, `<kind>`, `<triple>`, and `<arch>` select the device
image. A short architecture name such as `spir64_gen` also matches a full
target triple. Omitted filters match all values, but SYCL SPIR still requires
the appropriate tool-specific prefix. A `/pvc` or `/skl` qualifier restricts
an option to the corresponding device image.

For example, to pass distinct options to PVC and SKL images:

```
--device-linker=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-options
--device-linker=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-cl-mad-enable
--device-linker=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-options
--device-linker=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-cl-unsafe-math-optimizations
```

Each option token uses a separate `--device-linker` occurrence. For a single
architecture, the `/arch` qualifier is optional.

#### Other Supported Options
To complete the support needed for the various targets using the
`clang-linker-wrapper` as the main interface, a few additional options will
be needed to communicate from the driver to the tool.  Further details of usage
are given further below.

| Option Name                  | Purpose                                      |
|------------------------------|----------------------------------------------|
| `--parallel-link-sycl=<arg>` | Provide the number of parallel jobs that will be used when processing split jobs |

*Table: Additional Options for clang-linker-wrapper*

The `clang-linker-wrapper` provides an existing option named `-wrapper-jobs`
that may be useful for our usage.

#### spir64_gen support

Compilation behaviors involving AOT for GPU involve an additional call to
the OpenCL Offline compiler (OCLOC).  This call occurs after the post-link
step performed by `sycl-post-link` and the SPIR-V translation step done by
`llvm-spirv`. User options passed via `-Xsycl-target-backend` and
`-Xsycl-target-linker` are forwarded as mapped
`--device-linker=sycl:spir64_gen-unknown-unknown[/<arch>]=--ocloc-options=<arg>`
tokens. With multiple AOT architectures, the `/arch` key routes options to the
corresponding OCLOC invocation; the driver also supplies its `-device` setting.

This section applies to `-fsycl-targets=intel_gpu_<arch>`. Intel GPUs given with
`--offload-arch` use the `spir64` triple instead, see
[Intel GPUs with --offload-arch](#intel-gpus-with---offload-arch).

*Example:*

> -fsycl -fsycl-targets=intel_gpu_pvc,intel_gpu_skl
-Xsycl-target-backend=intel_gpu_pvc "-options -extraopt_pvc"
-Xsycl-target-backend=intel_gpu_skl "-options -extraopt_skl"

produces:

> `--device-linker=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-options`
`--device-linker=sycl:spir64_gen-unknown-unknown/pvc=--ocloc-options=-extraopt_pvc`
`--device-linker=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-options`
`--device-linker=sycl:spir64_gen-unknown-unknown/skl=--ocloc-options=-extraopt_skl`

Each `(triple, arch)` pair produces its own OCLOC call and device binary,
which is individually wrapped and linked into the final executable.

#### --offload-arch

For SYCL offloading to Intel GPUs, Intel CPUs, NVidia and AMD GPUs, specify the device architecture using ``--offload-arch`` option. For instance 
  ``--offload-arch=sm_80`` to target an NVidia Tesla A100, 
  ``--offload-arch=gfx90a`` to target an AMD Instinct MI250X, or 
  ``--offload-arch=sm_80,gfx90a`` to target both.

`--offload-arch` requires the new offloading model and enables it implicitly for
SYCL.

```
Example:

$ clang++ -fsycl --offload-arch=xe-pvc -c foo.cpp    // SYCL AOT for Intel GPU.
$ clang++ -fsycl --offload-arch=broadwell -c foo.cpp // SYCL AOT for Intel CPU.
```

#### Intel GPUs with --offload-arch

Device code for an Intel GPU, e.g. `xe-mtl-u`, is compiled for
`spir64-unknown-unknown` once per IGCA target. An IGCA target, e.g. `igca_30r`,
is shared by a family of Intel GPUs. At link time, `ocloc` compiles the result
ahead of time for each of the given GPUs.

For example, `--offload-arch=xe-mtl-u,xe-mtl-h` compiles the device code once,
and the driver packages it as a single image:

```
--image=file=<name>,triple=spir64-unknown-unknown,arch=igca_30r,kind=sycl,code=xe-mtl-h,code=xe-mtl-u
```

After the device link, `sycl-post-link` and `llvm-spirv` steps, the
`clang-linker-wrapper` calls `ocloc` with the GPUs from the `code` entries,
without their `xe-` or `xe_` prefix, e.g. `-device mtl-h,mtl-u`.

An IGCA target can also be given directly, e.g. `--offload-arch=igca_30r`. The
image then has no `code` entries and stays SPIR-V, which is compiled at run time.

The following table lists the accepted `--offload-arch` values for Intel GPUs, the
IGCA target that the device code is compiled for, and the corresponding `-device`
value passed to `ocloc`.

| Intel GPU device | `--offload-arch` accepted value | IGCA target | OCLOC -device value |
|------------------|---------------------------------|-------------|---------------------|
| Tiger Lake Intel graphics architecture | xe-tgl, xe-tgllp | igca_10r | tgl, tgllp |
| Rocket Lake Intel graphics architecture | xe-rkl | igca_10r | rkl |
| Alder Lake S or Raptor Lake S Intel graphics architecture | xe-adl-s, xe-rpl-s | igca_10r | adl-s, rpl-s |
| Alder Lake P or Raptor Lake P Intel graphics architecture | xe-adl-p, xe-rpl-p | igca_10r | adl-p, rpl-p |
| Alder Lake N Intel graphics architecture | xe-adl-n | igca_10r | adl-n |
| DG1 Intel graphics architecture | xe-dg1 | igca_10r | dg1 |
| Alchemist (all) Intel graphics architecture | xe-dg2 | igca_15ra | dg2 |
| Alchemist G10 Intel graphics architecture | xe-acm-g10, xe-dg2-g10, xe-ats-m150 | igca_15ra | acm-g10, dg2-g10, ats-m150 |
| Alchemist G11 Intel graphics architecture | xe-acm-g11, xe-dg2-g11, xe-ats-m75 | igca_15ra | acm-g11, dg2-g11, ats-m75 |
| Alchemist G12 Intel graphics architecture | xe-acm-g12, xe-dg2-g12 | igca_15ra | acm-g12, dg2-g12 |
| Ponte Vecchio Intel graphics architecture | xe-pvc | igca_20ca | pvc |
| Ponte Vecchio VG Intel graphics architecture | xe-pvc-vg | igca_20ca | pvc-vg |
| Meteor Lake (all) Intel graphics architecture | xe-mtl | igca_30r | mtl |
| Meteor Lake U or Arrow Lake U/S Intel graphics architecture | xe-mtl-u, xe-arl-u, xe-arl-s | igca_30r | mtl-u, arl-u, arl-s |
| Meteor Lake H Intel graphics architecture | xe-mtl-h | igca_30r | mtl-h |
| Arrow Lake H Intel graphics architecture | xe-arl-h | igca_35ra | arl-h |
| Battlemage (all) Intel graphics architecture | xe-bmg | igca_40r | bmg |
| Battlemage G21 Intel graphics architecture | xe-bmg-g21 | igca_40r | bmg-g21 |
| Battlemage G31 Intel graphics architecture | xe-bmg-g31 | igca_40r | bmg-g31 |
| Lunar Lake Intel graphics architecture | xe-lnl-m | igca_40r | lnl-m |
| Panther Lake (all) Intel graphics architecture | xe-ptl | igca_50r | ptl |
| Panther Lake H Intel graphics architecture | xe-ptl-h | igca_50r | ptl-h |
| Panther Lake U Intel graphics architecture | xe-ptl-u | igca_50r | ptl-u |
| Wildcat Lake Intel graphics architecture | xe-wcl | igca_50r | wcl |
| Nova Lake S/HX/UL Intel graphics architecture | xe-nvl-s, xe-nvl-hx, xe-nvl-ul | igca_60r | nvl-s, nvl-hx, nvl-ul |
| Nova Lake U/H Intel graphics architecture | xe-nvl-u, xe-nvl-h | igca_60r | nvl-u, nvl-h |
| Nova Lake P Intel graphics architecture | xe-nvl-p | igca_60r | nvl-p |
| Crescent Island Intel graphics architecture | xe-cri | igca_60 | cri |

For the current list, see
`llvm/include/llvm/TargetParser/IntelGPUTargetParser.def`, which defines the
accepted names and their IGCA targets. A GPU can also be given by its device
version number, e.g. `xe_12.60.7` for `xe-pvc`.

The following are diagnosed as errors:

* old Intel GPU names, e.g. `pvc`. Use `xe-pvc` instead, or
  `-fsycl-targets=intel_gpu_<name>` for a GPU with no `xe-` name, e.g. `skl`;
* an Intel GPU or IGCA target with a triple other than `spir64-unknown-unknown`;
* an Intel GPU or IGCA target when building or linking SYCLBIN files, see
  [SYCLBINDesign.md](SYCLBINDesign.md);
* `-device` in the backend or linker options for an Intel GPU, because `ocloc`
  gets its device list from the `code` entries.

User options for these images are given for the `spir64` target, e.g.
`-Xsycl-target-backend=spir64 <opts>`.

An image with `code` entries is handled as follows:

* The SPIR-V is kept in the `ocloc` output, so that other GPUs can compile it at
  run time. `--no-offload-embed-virtual-arch` drops it, by passing `-exclude_ir`
  to `ocloc`. If only some of the images linked together were compiled with that
  option, the `clang-linker-wrapper` warns and keeps the SPIR-V.
* Specialization constants stay native, as for JIT.
* The bfloat16 device library is linked by the `clang-linker-wrapper`: the native
  library if every GPU in the `code` entries supports it, the fallback library
  otherwise. For JIT, the SYCL runtime selects the library instead.

#### nvptx64-nvidia-cuda support
For SYCL offloading to NVidia GPUs using ``--offload-arch`` option, the following table
lists the accepted values.

| NVidia GPU device name | ``--offload-arch`` accepted values for NVidia GPUs |
|------------------------|----------------------------------------------------|
| NVIDIA Maxwell architecture (compute capability 5.0) | sm_50 |
| NVIDIA Maxwell architecture (compute capability 5.2) | sm_52 |
| NVIDIA Maxwell architecture (compute capability 5.3) | sm_53 |
| NVIDIA Pascal architecture (compute capability 6.0)  | sm_60 |
| NVIDIA Pascal architecture (compute capability 6.1)  | sm_61 |
| NVIDIA Pascal architecture (compute capability 6.2)  | sm_62 |
| NVIDIA Volta architecture (compute capability 7.0)   | sm_70 |
| NVIDIA Volta architecture (compute capability 7.2)   | sm_72 |
| NVIDIA Turing architecture (compute capability 7.5)  | sm_75 |
| NVIDIA Ampere architecture (compute capability 8.0)  | sm_80 |
| NVIDIA Ampere architecture (compute capability 8.6)  | sm_86 |
| NVIDIA Jetson/Drive AGX Orin architecture            | sm_87 |
| NVIDIA Ada Lovelace architecture                     | sm_89 |
| NVIDIA Hopper architecture                           | sm_90 |
| NVIDIA Hopper architecture (with wgmma and setmaxnreg instructions)  | sm_90a |

#### amdgcn-amd-amdhsa support

For SYCL offloading to AMD GPUs using ``--offload-arch`` option, the following table
lists the accepted values.

| AMD GPU device name | ``--offload-arch`` accepted values for AMD GPUs |
|------------------------|----------------------------------------------------|
| AMD GCN GFX7 (Sea Islands (CI)) architecture | gfx700 |
| AMD GCN GFX7 (Sea Islands (CI)) architecture | gfx701 |
| AMD GCN GFX7 (Sea Islands (CI)) architecture | gfx702 |
| AMD GCN GFX8 (Volcanic Islands (VI)) architecture | gfx801 |
| AMD GCN GFX8 (Volcanic Islands (VI)) architecture | gfx802 |
| AMD GCN GFX8 (Volcanic Islands (VI)) architecture | gfx803 |
| AMD GCN GFX8 (Volcanic Islands (VI)) architecture | gfx805 |
| AMD GCN GFX8 (Volcanic Islands (VI)) architecture | gfx810 |
| AMD GCN GFX9 (Vega) architecture | gfx900 |
| AMD GCN GFX9 (Vega) architecture | gfx902 |
| AMD GCN GFX9 (Vega) architecture | gfx904 |
| AMD GCN GFX9 (Vega) architecture | gfx906 |
| AMD GCN GFX9 (Vega) architecture | gfx908 |
| AMD GCN GFX9 (Vega) architecture | gfx909 |
| AMD GCN GFX9 (Vega) architecture | gfx90a |
| AMD GCN GFX9 (Vega) architecture | gfx90c |
| AMD GCN GFX9 (Vega) architecture | gfx940 |
| AMD GCN GFX9 (Vega) architecture | gfx941 |
| AMD GCN GFX9 (Vega) architecture | gfx942 |
| AMD GCN GFX10.1 (RDNA 1) architecture | gfx1010 |
| AMD GCN GFX10.1 (RDNA 1) architecture | gfx1011 |
| AMD GCN GFX10.1 (RDNA 1) architecture | gfx1012 |
| AMD GCN GFX10.1 (RDNA 1) architecture | gfx1013 |
| AMD GCN GFX10.3 (RDNA 2) architecture | gfx1030 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1031 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1032 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1033 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1034 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1035 |
| GCN GFX10.3 (RDNA 2) architecture | gfx1036 |
| GCN GFX11 (RDNA 3) architecture | gfx1100 |
| GCN GFX11 (RDNA 3) architecture | gfx1101 |
| GCN GFX11 (RDNA 3) architecture | gfx1102 |
| GCN GFX11 (RDNA 3) architecture | gfx1103 |
| GCN GFX11 (RDNA 3) architecture | gfx1150 |
| GCN GFX11 (RDNA 3) architecture | gfx1151 |
| GCN GFX12 (RDNA 4) architecture | gfx1200 |
| GCN GFX12 (RDNA 4) architecture | gfx1201 |

#### spir64_x86_64 support

Compilation behaviors involving AOT for CPU involve an additional call to
`opencl-aot`.  This call occurs after the post-link step performed by
`sycl-post-link` and the SPIR-V translation step performed by `llvm-spirv`.
Additional options passed by the user via the
`-Xsycl-target-backend=spir64_x86_64 <opts>` command will be processed by a new
option to the wrapper,
`--device-linker=sycl:spir64_x86_64-unknown-unknown=--opencl-aot-options=<arg>`.

Similar to SYCL offloading to Intel GPUs using `--offload-arch`, SYCL AOT for Intel CPUs
will also leverage the `--offload-arch` option.
The valid CPU device names accepted for `--offload-arch` are CPU names from ``clang -march``.
These names are more verbose, and do not overlap with the Intel GPU names.
These user input CPU names are mapped to the corresponding ``opencl-aot -march`` option.

The following table shows a mapping of the accepted values for `--offload-arch` to enable SYCL offloading to Intel CPUs and the corresponding `-march` value passed to opencl-aot.

| Intel CPU device | ``--offload-arch`` accepted value | opencl-aot -march value |
|----------------|-------------------------|----------------------------|
| Intel(R) Advanced Vector Extensions 512 | skylake-avx512 | avx512     |
| Intel(R) Advanced Vector Extensions 2 | core-avx2 | avx2              |
| Intel(R) Advanced Vector Extensions | corei7-avx | avx                |
| Intel(R) Streaming SIMD Extensions 4.2 | corei7 | sse4.2              |
| Intel(R) microarchitecture code name Westmere | westmere | wsm        |
| Intel(R) microarchitecture code name Sandy Bridge | sandybridge | snb |
| Intel(R) microarchitecture code name Ivy Bridge | ivybridge | ivyb    |
| Intel(R) microarchitecture code name Broadwell | broadwell | bdw      |
| Intel(R) microarchitecture code name Coffee Lake | coffeelake | cfl   |
| Intel(R) microarchitecture code name Alder Lake | alderlake | adl     |
| Intel(R) microarchitecture code name Skylake (client) | skylake | skylake     |
| Intel(R) microarchitecture code name Skylake (server) | skx | skx     |
| Intel(R) microarchitecture code name Cascade Lake | cascadelake | clk |
| Intel(R) microarchitecture code name Ice Lake (client) | icelake-client | icl |
| Intel(R) microarchitecture code name Ice Lake (server) | icelake-server | icx |
| Intel(R) microarchitecture code name Sapphire Rapids | sapphirerapids | spr |
| Intel(R) microarchitecture code name Granite Rapids | graniterapids | gnr |

### Wrapping of device image

Once the device binary is pulled out of the fat binary, the binary must be
wrapped and provided the needed entry points to be used during execution.  This
is performed during the link phase and controlled by the `clang-linker-wrapper`.

It is expected that the wrap information that is generated to be wrapped
around the device binary will match current wrapping information that is used
for the existing offload model.  The wrapping in the old model is using the
`clang-offload-wrapper` tool.

### Integration of llvm-foreach

Use of `llvm-foreach` is used frequently during the offloading process.  The
functionality was introduced due to the toolchain building limitations of the
driver and the need perform multiple compilations during a specific step of
the compilation.  For example, the support for device code splitting performed
by the `sycl-post-link` tool would require consumers of the split code to work
each item individually.  The driver toolchain does not know that this split
occurs, or how many splits were performed.  `llvm-foreach` permits this
obfuscation.

With the new model, the compilation sequence is built dynamically within the
`clang-linker-wrapper`, allowing for the use of `llvm-foreach` to become
obsolete.  The `clang-linker-wrapper` is then responsible for performing the
needed individual calls work item which can be done using parallel for.

#### Beyond llvm-foreach and similar job hiding tools

Tools like `llvm-foreach`, `file-table-tform`, `spirv-to-ir-wrapper` were all
introduced to provide a way to manipulate behaviors that could only be
determined at runtime of the compiler toolchain.  These were needed to work
around the fact that the toolchain commands constructed by the driver is a fixed
state of commands.

Moving the functionality into `clang-linker-wrapper` presents the opportunity
step away from the static command construction and create the call chain on
the fly based on real time output from corresponding tools being called.

### Host Link

The final host link is also performed by the linker wrapper.  This link is
built upon the full link command line as constructed by the compiler driver,
including all libraries and the linked/wrapped device binaries to complete the
compilation process.

The provided command line for the final host link step contains the full list
of libraries and objects to be linked against.  The expectation is for this
list to be complete.  With the old model, the host objects are directly passed
to the host link step.  The device objects are processed separately.  As we are
passing the full command line to the link step, the objects provided will need
to be full fat objects.  This is different from the old model which will
require for an additional step before the link to create the full fat object
that is properly represented on the host link command line.  This additional
step is necessary due to the fact that we are creating the fat objects during
a separate step as opposed to integrating the offload binaries during the
host object generation.  See [Fat Binary Generation](#fat-binary-generation).

## Transitioning from old model to new model

The binary representation of the fat objects is not equivalent when dealing
with differences between the old and the new model.  Behavior of the new
model will be guarded by the `--offload-new-driver` compiler switch.  This will
allow for implementation of the model without disturbing the existing behavior.
When we are ready to make the switch over, it is a matter of making the
switch the default mode.

Initial representation of the fat objects will be represented by the existing
format created by the `clang-offload-bundler`.  This will allow for older
binaries to continue to be consumed with the updated offloading model.  We will
transition to the packager representation at a future date.
