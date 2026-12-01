# Design: -fsycl-link with multiple -fsycl-targets in the new offload model

Issue: https://github.com/intel/llvm/issues/23760

Code references point to intel/llvm `sycl` at [`aee9e285a9a0`](https://github.com/intel/llvm/commit/aee9e285a9a04dcd4f8260fd80142a64e5fb1247) and llvm-project `main` at
[`0b773d2e365c`](https://github.com/llvm/llvm-project/commit/0b773d2e365cbaa46f28d87be3803711865e0f83).

## Non-goals, anti-goals

Non-goals
- NG1. Making NativeCPU `-fsycl-link` work. It isn't supported by the old model.
- NG2. Claiming support for `-fsycl-embed-ir` together with `-fsycl-link`. No test exercises it in
  either model, so it isn't treated as supported. This design adds no code or tests specific to it.
- NG3. Moving SYCL onto `bundleLinkedOutput`/`wrapDeviceImages` (NOM7). This design must not make that
  harder.
- NG4. Lifting the driver restriction on `-fno-sycl-rdc` with more than one SYCL target triple
  ([`Driver.cpp` L1573-L1584](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/Driver.cpp#L1573-L1584), `err_drv_sycl_no_rdc_multiple_targets`, added upstream in
  [llvm/llvm-project#218089](https://github.com/llvm/llvm-project/pull/218089); several architectures of one
  triple are accepted), tracked in [#23526](https://github.com/intel/llvm/issues/23526). That's a separate gap in the
  driver's job graph. On the `clang-linker-wrapper` side, `--emit-fatbin-only`
  already packages all groups into one container ([#23552](https://github.com/intel/llvm/issues/23552)).
- NG5. Changes to the old offload model.

Anti-goals (would be a failure even if the issue's repro passes)
- Any change to the descriptor format or the SYCL runtime ABI.

## Current state

This section first describes upstream llvm/llvm-project, as the reference, and then intel/llvm, which
this design changes.

### llvm/llvm-project (reference)

Upstream `clang-linker-wrapper` handles every offload kind with the same two-step structure in
`linkAndWrapDeviceFiles` ([L1182](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1182)):
1. **Link each target group, in parallel, without wrapping** ([L1195](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1195)). The device linker runs
   per group (`linkDevice`, [L631](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L631)). For SYCL it runs clang with `--sycl-link`, which calls
   `clang-sycl-linker` ([L593-L597](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L593-L597)) and produces one blob per group. A group can't mix SYCL
   with other offload kinds ([L1213-L1219](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1213-L1219)). Each result is stored as an
   `OffloadingImage` with `triple`, `arch` and `code` in `Images[Kind]` ([L1255-L1268](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1255-L1268)). Groups are
   keyed by `OffloadFile::TargetID`, which has `Triple`, `Arch` and `Code` since
   [llvm/llvm-project#239010](https://github.com/llvm/llvm-project/pull/239010) ([`OffloadBinary.h` L223-L229](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/include/llvm/Object/OffloadBinary.h#L223-L229), [L1565](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1565)).
2. **After the loop, bundle and wrap once per offload kind** ([L1279-L1325](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1279-L1325)): sort by
   triple/arch, `bundleLinkedOutput`, then `wrapDeviceImages`, which gives one wrapper object per
   kind.

How the kinds use step 2:
- **OpenMP.** `bundleOmpAcc` ([L931-L938](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L931-L938)) writes each
  target's image as its own `OffloadBinary` entry with triple, arch and kind. `wrapOpenMPBinaries`
  ([L828-L831](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L828-L831)) → `createBinDesc` ([`OffloadWrapper.cpp` L129-L197](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L129-L197)) puts all of them into **one**
  `__tgt_bin_desc`, an array of device images. A `__tgt_device_image` holds only the image bounds
  and entries, no target ([`OffloadWrapper.cpp` L50-L55](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L50-L55)). At registration, libomptarget asks the plugins which
  devices each image is compatible with, based on the image contents, and loads only the first
  compatible image of a descriptor on each device ([`PluginManager.cpp` L300](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/offload/libompaccsupport/src/PluginManager.cpp#L300), [`PluginManager.cpp` L214-L222](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/offload/libompaccsupport/src/PluginManager.cpp#L214-L222)).
- **CUDA / HIP.** The architectures are merged by a vendor tool:
  `bundleCuda` ([L1004-L1027](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1004-L1027)) runs NVIDIA's `fatbinary`, and `bundleHIP` ([L1030-L1054](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1030-L1054))
  makes an AMD fat binary. The wrapper embeds that one opaque buffer (`wrapCudaBinary` /
  `wrapHIPBinary`, [L840-L849](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L840-L849)), and the vendor runtime picks the architecture.
- **SYCL.** Each target group is linked separately, and `bundleSYCL` ([L941-L1001](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L941-L1001)) then merges
  all link outputs into **one** `OffloadBinary` with one entry per image ("The SYCL runtime registers
  one offload binary per wrapper", [L951-L952](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L951-L952);
  [llvm/llvm-project#239010](https://github.com/llvm/llvm-project/pull/239010), 2026-11-23). `wrapSYCLBinaries` ([`OffloadWrapper.cpp` L776](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L776))
  embeds that binary once and registers it with `__sycl_register_lib(start, size)` ([`OffloadWrapper.cpp` L652-L665](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L652-L665)).
  Checked with a build of `0b773d2e365c`: two SYCL target groups give two device links and one
  wrapped offload binary with two entries, for a normal link, for `-r` and for `--emit-fatbin-only`.
  The upstream driver still rejects `-fno-sycl-rdc` with more than one SYCL target ([`Driver.cpp` L1232-L1244](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/lib/Driver/Driver.cpp#L1232-L1244)).

Ahead-of-time device linking:
- Upstream has no `-fsycl-link`. It uses a relocatable link: `clang++ -fsycl -r`, or
  `--offload-link -r` without an offload flag ([`SYCLSupport.md` L110-L125](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/docs/SYCLSupport.md#L110-L125); the general
  description is in [`OffloadingDesign.md` L482-L510](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/docs/OffloadingDesign.md#L482-L510)). `runLinker` ([L358](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L358)) does
  the host relocatable link, then `relocateOffloadSection` ([L307](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L307), [L384-L385](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L384-L385))
  renames the offloading sections so a later link doesn't process them again.
- SYCL support for `-r` landed in [llvm/llvm-project#242098](https://github.com/llvm/llvm-project/pull/242098)
  (2026-11-14): the linked image goes into `.sycl_fatbin` ([`OffloadWrapper.cpp` L644](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L644)).
- Differences from `-fsycl-link`: the `-r` output also contains the host code, and `-r` isn't
  supported for COFF ([L312](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L312)).

What this design takes from upstream: link each target group separately, then register all images of
a kind once, which is what upstream SYCL does with its merged offload binary. It doesn't take
upstream's SYCL registration format itself (§5, U1b).

### intel/llvm new model, `linkAndWrapDeviceFiles` ([L3044](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3044))
1. `main` calls `linkAndWrapDeviceFiles` ([L3935](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3935)). The input groups come from `getDeviceInput`
   ([L3587](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3587), grouping in a `MapVector` at [L3704](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3704)), in a deterministic order.
2. `parallelForEachError` runs over the groups ([L3068](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3068)). The SYCL branch ([L3100](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3100)):
   - takes per-group `LinkerArgs` from `getLinkerArgs(..., OFK_SYCL)`;
   - runs `runSYCLOffloadingPipeline` ([L2383](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2383)): llvm-link, sycl-post-link split, then
     `compileDeviceAndBundle` for each split module ([L2337-L2338](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2337-L2338));
   - returns `vector<SplitModule>`.
3. Then one of three branches:
   - `OutputSYCLBIN` ([L3170](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3170)): stash the modules and package them after the loop.
   - `EmitFatbinOnly` ([L3178-L3204](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3178-L3204), [#23552](https://github.com/intel/llvm/issues/23552)): `createSYCLImages` turns the modules into
     `SYCLImage`s, which go into `Images[OFK_SYCL]` with their SYCL metadata as string data
     (`addSYCLImageStrings`). After the loop, all groups' images are written as **one** offload
     container ([L3314-L3334](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3314-L3334)), and the host compilation wraps it. NativeCPU and NVPTX/AMDGCN
     `--sycl-embed-ir` are rejected in this mode ([L3119-L3128](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3119-L3128)).
   - default ([L3206-L3210](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3206-L3210)): `runWrapperAndCompile` ([L1689](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1689)), which is
     `wrapSYCLBinariesFromFile` ([L1300](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1300)) + `runCompile` ([L1363](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1363)), gives one host `.o`
     **per group**.
4. Extra outputs go through `WrappedOutputCallback` during the pipeline:
   - `-fsycl-embed-ir` on NVPTX/AMDGCN: a second wrapper object ([L2306-L2319](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2306-L2319)), produced before
     `compileDeviceAndBundle` rewrites `ModuleFilePath`.
   - NativeCPU: the compiled native kernel object(s) ([L2363-L2368](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2363-L2368)). These are real host objects that
     must reach the host linker.
5. After the loop, SYCL is skipped by the community bundle/wrap unless `EmitFatbinOnly` is set
   ([L3299-L3300](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3299-L3300)).
6. `main` requires exactly one output for `--sycl-device-link`, and emits an empty wrapper object when
   there is none ([#23545](https://github.com/intel/llvm/issues/23545)) ([L3945-L3956](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3945-L3956)).

`wrapSYCLBinariesFromFile` ([L1300](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1300)) takes the group's triple as a parameter and calls
`createSYCLImages` ([L1248](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1248)), which gives each image its own target string:
- `llvm_<arch>` for embedded IR;
- `spirv64` is mapped to `spir64` ([L1252-L1259](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1252-L1259)).

`createSYCLImages` also copies to the dump dir if requested, reads the files (empty buffers under
`--dry-run`, [L1276-L1278](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1276-L1278)) and runs `compressImages` ([L1205](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1205)). `wrapSYCLBinariesFromFile`
then calls `defineRegisterLibFuncs` ([L1100](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1100), [#23388](https://github.com/intel/llvm/issues/23388)), wraps everything into one
`Module` and writes `.bc`.

The per-group inputs of the wrap step are:
- the triple (passed to `createSYCLImages` as `Target`);
- the triple and arch read from `Args` by `defineRegisterLibFuncs`. It defines the
  `__sycl_registerlib_*` functions that host objects reference (collected in `SYCLRegisterLibFuncMap`
  by `(triple, arch)`, [L3531-L3532](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3531-L3532)), for every key compatible with the group's target.

Everything else the wrap step and `runCompile` use is global:
- `OPT_host_triple_EQ`, `OPT_compress`, `OPT_compression_level_eq`, `OPT_print_wrapped_module`,
  `OPT_shared`;
- the dump dir.

The driver adds `--compress` once per invocation ([`CommonArgs.cpp` L3378](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/ToolChains/CommonArgs.cpp#L3378)).

### 3.2 Old model (from `-###`, observed on a build of [`aee9e285a9a0`](https://github.com/intel/llvm/commit/aee9e285a9a04dcd4f8260fd80142a64e5fb1247))
- `-fsycl-link`: one `clang-offload-wrapper` call with a `-kind=sycl -target=<t> -batch <table>`
  group per target, then one host `-emit-obj`. That's one descriptor across all targets.
- Normal link: one `clang-offload-wrapper` call per target, so N descriptors.
- `-fsycl-embed-ir`: the `llvm_<arch>` image gets a separate wrapper call. With `-fsycl-link`, the final
  call embeds that compiled wrapper `.o` as an `nvptx64` image, the same object-as-image pattern that
  fails for NativeCPU (§3.3).

### 3.3 NativeCPU `-fsycl-link` (run on a NativeCPU-enabled build of [`aee9e285a9a0`](https://github.com/intel/llvm/commit/aee9e285a9a04dcd4f8260fd80142a64e5fb1247))
A single-step NativeCPU compile and run passes in both models.

| Model | Targets | `-fsycl-link` result |
|---|---|---|
| old | `native_cpu` | `clang-offload-wrapper: error: '': No such file or directory` |
| old | `native_cpu,spir64` | `clang-offload-wrapper` assertion in `SimpleTable::Row::getCell` ("column name not found") |
| new | `native_cpu` | `Expect single output from the device linker.` |
| new | `native_cpu,spir64` | `Expect single output from the device linker.` |

The old model fails the same way for direct source input and for the `-c` then `-fsycl-link a.o`
flow. [`sycl/test-e2e/DeviceLib/separate_compile_test.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/DeviceLib/separate_compile_test.cpp) is `XFAIL: target-native_cpu` ([#20142](https://github.com/intel/llvm/issues/20142)).

### 3.4 `-fsycl-embed-ir` + `-fsycl-link` test coverage
Nothing tests this combination.
- The only E2E test using `-fsycl-embed-ir` is [`sycl/test-e2e/AmdNvidiaJIT/kernel_and_bundle.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/AmdNvidiaJIT/kernel_and_bundle.cpp),
  a single-step build.
- `%{embed-ir}` in [`sycl/test-e2e/NewOffloadDriver/lit.local.cfg`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/NewOffloadDriver/lit.local.cfg) is never combined with
  `-fsycl-link`.
- Driver LIT tests ([`sycl-embed-ir.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/Driver/sycl-embed-ir.cpp),
  [`sycl-no-rdc-new-driver.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/Driver/sycl-no-rdc-new-driver.cpp),
  [`sycl-specific-args-diagnostics.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/Driver/sycl-specific-args-diagnostics.cpp),
  [`sycl-offload-new-driver.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/Driver/sycl-offload-new-driver.cpp)) don't combine it
  with `-fsycl-link` either.

So it's treated as unsupported (NG2).

## 4. ABI and runtime compatibility (verified, no break)
- **The format is unchanged.** The wrapper keeps emitting `BinDescStructVersion = 1` and
  `DeviceImageStructVersion = 3` ([`SYCLOffloadWrapper.cpp` L565](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/llvm/lib/Frontend/Offloading/SYCLOffloadWrapper.cpp#L565), [`SYCLOffloadWrapper.cpp` L627](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/llvm/lib/Frontend/Offloading/SYCLOffloadWrapper.cpp#L627)). Descriptors already carry several images
  today: device code split, and all architectures of a `-fno-sycl-rdc` compile ([#23492](https://github.com/intel/llvm/issues/23492)), whose
  container the host compile wraps into one descriptor ([`ModuleLinker.cpp` L79-L88](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/CodeGen/ModuleLinker.cpp#L79-L88)).
- **Several targets fit in one descriptor.** `sycl_device_binaries_struct` holds an array of
  `sycl_device_binary_struct` entries ([`compiler.hpp` L257-L268](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/compiler.hpp#L257-L268)), and each entry records its
  own target in `DeviceTargetSpec` ([`compiler.hpp` L208](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/compiler.hpp#L208), [`compiler.hpp` L227](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/compiler.hpp#L227)).
- **The runtime is per image.**
  - `__sycl_register_lib` → `ProgramManager::addImages` loops over `addImage(&DeviceBinaries[I])`
    ([`program_manager.cpp` L1919-L1922](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L1919-L1922), [`program_manager.cpp` L3688-L3690](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L3688-L3690)).
  - `addImage` ([`program_manager.cpp` L1732](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L1732)) receives only the raw image.
  - `removeImages` ([`program_manager.cpp` L1936](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L1936)) is per image, using each image's entries.
  - Descriptor-level `HostEntriesBegin/End` are null ([`SYCLOffloadWrapper.cpp` L625-L626](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/llvm/lib/Frontend/Offloading/SYCLOffloadWrapper.cpp#L625-L626)).
- **Precedent:**
  - Old-model `-fsycl-link` already emits descriptors with several targets: `clang-offload-wrapper`
    builds one descriptor per offload kind ([`ClangOffloadWrapper.cpp` L1360-L1363](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-offload-wrapper/ClangOffloadWrapper.cpp#L1360-L1363)).
  - [`CompileTarget.cpp` L68-L98](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/unittests/program_manager/CompileTarget.cpp#L68-L98) registers one descriptor with images for `spir64`, `spir64_x86_64`, `intel_gpu_pvc`,
    `intel_gpu_skl` and `intel_gpu_bdw`.
- **Registration order isn't carried into image selection.**
  - Images are stored in an `unordered_multimap` keyed by kernel ID and filtered by
    `doesImageTargetMatchDevice` ([`program_manager.cpp` L1327-L1346](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L1327-L1346)). The order of the filtered list is
    unspecified.
  - The adapter then picks from that list by target type. For example, the OpenCL adapter returns the
    first image whose target matches the device's AOT target, otherwise the last `spir64` image
    ([`device.cpp` L1867](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/unified-runtime/source/adapters/opencl/device.cpp#L1867), [`device.cpp` L1920-L1935](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/unified-runtime/source/adapters/opencl/device.cpp#L1920-L1935)).
- **Not covered by any existing test:** NativeCPU images in the same descriptor as other targets.
  `native_cpu` image data is the `__sycl_native_cpu_decls` table, handled per image like any other.
  §8 adds a NativeCPU + SPIR-V E2E run for this.

## 5. Approaches considered

| | Approach | Trade-offs | Verdict |
|---|---|---|---|
| U1a / B | Keep intel's `SYCLImage`-based wrapper. Collect per-group results in the parallel loop and wrap all SYCL images **once** after it, in every mode. | Same format and ABI. OS independent. Local change. Matches upstream, which registers all images of a kind once for every kind (OpenMP: one `__tgt_bin_desc`; CUDA/HIP: one fat binary; SYCL: one merged offload binary since [llvm/llvm-project#239010](https://github.com/llvm/llvm-project/pull/239010); [upstream `ClangLinkerWrapper.cpp` L1279-L1325](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1279-L1325)), and what `--emit-fatbin-only` already does for SYCL ([#23552](https://github.com/intel/llvm/issues/23552)). Changes the normal-link layout (N descriptors → 1). Still bypasses `bundleLinkedOutput`/`wrapDeviceImages` (NOM7 later). | **Chosen** |
| U1a / A | Same as above, but only under `--sycl-device-link`. | Exact old-model parity, no layout change for normal links. Two SYCL wrapping behaviors to maintain, and further from upstream. | Rejected |
| U1b | Upstream structure: SYCL results go into `Images[OFK_SYCL]` and are wrapped in `wrapDeviceImages`. | Closest to upstream. `Images[OFK_SYCL]` can now carry the SYCL metadata ([#23552](https://github.com/intel/llvm/issues/23552)), but `case OFK_SYCL` in `wrapDeviceImages` uses the upstream SYCL wrapper (`wrapSYCLBinaries(Module&, ArrayRef<char>)`, [`OffloadWrapper.cpp` L776](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L776)), which registers an offload binary with `__sycl_register_lib(start, size)` ([`OffloadWrapper.cpp` L652-L665](https://github.com/llvm/llvm-project/blob/0b773d2e365cbaa46f28d87be3803711865e0f83/llvm/lib/Frontend/Offloading/OffloadWrapper.cpp#L652-L665)). The intel/llvm runtime's entry point is `__sycl_register_lib(sycl_device_binaries)` ([`program_manager.cpp` L3688](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/source/detail/program_manager/program_manager.cpp#L3688)) and reads a descriptor, so this would change the runtime ABI (an anti-goal). Much larger change. | Deferred (NOM7) |
| U2 | Keep per-target wrappers and merge them with a host relocatable link for `--sycl-device-link`. | Small, but N descriptors remain, it needs `ld -r` (no COFF), and it only fixes `-fsycl-link`. | Rejected |

## 6. Design

### 6.1 Collect images instead of wrapping, inside the parallel loop
Add a per-invocation collection, protected by a mutex, next to `SYCLBINModules`:

```cpp
struct SYCLWrapGroup {
  size_t GroupIndex;                          // position in LinkerInputFiles; deterministic order
  OffloadFile::TargetID Target;               // the group's triple and arch
  SmallVector<offloading::SYCLImage> Images;  // from createSYCLImages
};
```

Producers:
- Default branch ([L3206-L3210](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3206-L3210)): push
  `{GroupIndex, Target, createSYCLImages(Modules, LinkerArgs, /*IsEmbeddedIR=*/false, TargetTriple)}`
  instead of calling `runWrapperAndCompile`.
- `-fsycl-embed-ir` in `postLinkProcessModule` ([L2306-L2319](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2306-L2319)): push the result of
  `createSYCLImages(SplitModules, LinkerArgs, /*IsEmbeddedIR=*/true, Triple)` instead of calling
  `runWrapperAndCompile`. `createSYCLImages` reads the files at that point, before
  `compileDeviceAndBundle` rewrites `ModuleFilePath`, so nothing needs to be copied.
- NativeCPU native objects ([L2363-L2368](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L2363-L2368)): unchanged. They still go directly to the host-link
  outputs. NativeCPU's descriptor images are collected by the default branch like any other target.
- `EmitFatbinOnly` ([L3178-L3204](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3178-L3204)) and `OutputSYCLBIN`: unchanged.

### 6.2 Wrap once after the loop
After `parallelForEachError`, next to the SYCLBIN packaging ([L3291-L3296](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3291-L3296)), if the collection
isn't empty:
1. Stable-sort by `GroupIndex`. Within a group, the embedded-IR images come first, because they are
   pushed inside the pipeline before the default branch. This order is deterministic. It isn't the
   `-fsycl-targets` order, and that's intentional: the runtime doesn't select by registration order
   (§4), and new-model normal links already don't keep `-fsycl-targets` order.
2. Build one wrapper module (the part of `wrapSYCLBinariesFromFile` after `createSYCLImages`,
   [L1300](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1300)), with the top-level `Args`:
   - call `defineRegisterLibFuncs` for **every** collected `Target`. Today it reads the triple and arch
     from the per-group `Args` ([L1100](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1100)), so it has to take the target as a
     parameter instead (keeping its `generic` default for an empty arch);
   - call `wrapSYCLBinaries` once with all images;
   - honor `print_wrapped_module`, and write the bitcode.
3. Call `runCompile` once ([L1363](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1363), top-level `Args`) and push the `.o` to `WrappedOutput`.
4. Print the `--dry-run`/`-v` `offload-wrapper: output: ..., input: ...` line once, listing every
   input with its target string. Under `--dry-run`, `createSYCLImages` already substitutes empty
   buffers ([L1276-L1278](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L1276-L1278)), so collecting still works.

Result: one SYCL wrapper output per `clang-linker-wrapper` invocation, plus NativeCPU native objects
if there are any. The `--sycl-device-link` check in `main` ([L3945-L3956](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3945-L3956)) then passes without
changes for every non-NativeCPU case.

### 6.3 NativeCPU + `-fsycl-link` diagnostic
- **Driver (primary).** In the `-fsycl-link` validation ([`Driver.cpp` L1337-L1344](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/Driver.cpp#L1337-L1344)): when the new offload
  model is in use and any SYCL offload toolchain triple `isNativeCPU()`, emit an error such as
  "'-fsycl-link' is not supported with '-fsycl-targets=native_cpu'". This follows the pattern of
  `err_drv_sycl_no_rdc_unsupported` ([`Driver.cpp` L1585-L1596](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/Driver.cpp#L1585-L1596)), which rejects NativeCPU and
  `-fsycl-embed-ir` with `-fno-sycl-rdc`.
- **`clang-linker-wrapper` (backstop for direct invocations).** Under `--sycl-device-link`, a SYCL
  group whose triple is `isNativeCPU()` returns a specific error before device linking, like the
  existing `--emit-fatbin-only` NativeCPU error ([L3119-L3128](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/tools/clang-linker-wrapper/ClangLinkerWrapper.cpp#L3119-L3128)).
- Old model: unchanged (NG5).

### 6.4 What doesn't change
- The driver side of `-fsycl-link` (`--sycl-device-link` is still passed as today, [`Clang.cpp` L12337-L12338](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/ToolChains/Clang.cpp#L12337-L12338)).
- The SYCL runtime, the descriptor format, and `SYCLOffloadWrapper`.
- The `--emit-fatbin-only` and SYCLBIN paths, the non-SYCL offload kinds, and the `Images` loop.
- The `main` single-output check.

## 7. Behavioral impact
- **Normal multi-target links:** one SYCL descriptor and one registration constructor instead of N.
  The same images get registered.
- **Build pipeline:** wrap and host compile run once, after all device links, instead of N times in
  parallel. Device link and compile stay parallel.
- **`-fsycl-embed-ir`:** the `llvm_<arch>` and native images share one descriptor instead of two.
- **`--save-temps`/`--dry-run` output:** one `offload-wrapper:` line and one wrapper `clang -c` per
  invocation.

## 8. Testing
- **LIT, [`linker-wrapper-sycl.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/OffloadTools/clang-linker-wrapper/linker-wrapper-sycl.cpp) (`--dry-run`):**
  - Two SYCL groups (for example `spir64_gen` pvc + `spir64_gen` dg2, and `spir64` +
    `spir64_x86_64`), with and without `--sycl-device-link`.
  - Expect one `offload-wrapper:` line listing both targets' images, one wrapper `clang -c`, and no
    single-output error.
- **LIT:** NVPTX `-fsycl-embed-ir` gives one wrapper with an `llvm_nvptx64` image before the
  `nvptx64` image.
- **LIT:** with two groups whose host objects reference `__sycl_registerlib_*` functions ([#23388](https://github.com/intel/llvm/issues/23388)), the
  combined wrapper defines the functions for both targets.
- **LIT:** `--sycl-device-link` with a NativeCPU group gives the specific error.
- **Driver LIT, [`sycl-offload-new-driver.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/Driver/sycl-offload-new-driver.cpp):**
  - Multi-target `-fsycl-link` gives one `clang-linker-wrapper` job with `--sycl-device-link`.
  - `-fsycl-targets=native_cpu` and `native_cpu,spir64` with `-fsycl-link` give the new driver error.
- **Existing tests:** update those that check the SYCL wrapper commands or output names:
  [`linker-wrapper-sycl.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/OffloadTools/clang-linker-wrapper/linker-wrapper-sycl.cpp), [`linker-wrapper-sycl-image.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/OffloadTools/clang-linker-wrapper/linker-wrapper-sycl-image.cpp),
  [`linker-wrapper-sycl-archive-extract.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/OffloadTools/clang-linker-wrapper/linker-wrapper-sycl-archive-extract.cpp) and [`linker-wrapper-verbose.c`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/test/OffloadTools/clang-linker-wrapper/linker-wrapper-verbose.c).
- **E2E:**
  - New: a new-model multi-target `-fsycl-link` test modeled on
    [`separate_compile_test.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/DeviceLib/separate_compile_test.cpp) (link the host
    object with `dev.o` and run), for a target pair available in CI.
  - New: a new-model normal-link NativeCPU + SPIR-V run (for example `native_cpu,spir64`, run on the
    native_cpu device), covering the one mixed layout no test has exercised so far (§4).
  - Existing new-model multi-target and embed-ir E2E tests must keep passing:
    [`AOT/fallback.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/AOT/fallback.cpp),
    [`OptionalKernelFeatures/is_compatible/is_compatible_several_targets.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/OptionalKernelFeatures/is_compatible/is_compatible_several_targets.cpp),
    [`SpecConstants/2020/image_selection.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/SpecConstants/2020/image_selection.cpp),
    [`AmdNvidiaJIT/kernel_and_bundle.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/AmdNvidiaJIT/kernel_and_bundle.cpp),
    [`NewOffloadDriver/static-lib-multiple-objects-multiple-targets.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/NewOffloadDriver/static-lib-multiple-objects-multiple-targets.cpp)
    and its `-lto` and `-win` variants (single-target `-fsycl-link` objects linked into one
    multi-target program; they exercise the `__sycl_registerlib_*` functions),
    [`SeparateCompile/empty_device_link.cpp`](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/sycl/test-e2e/SeparateCompile/empty_device_link.cpp).

## 9. Left to the builder
- How `postLinkProcessModule` hands embed-ir images to the collection (callback or return value).
- How the group index reaches the parallel lambda (`&Input - LinkerInputFiles.data()`, or iterate
  over indices).
- Helper names and the exact format of the verbose/dry-run line.
- Wording of the two new diagnostics.
- Whether `runWrapperAndCompile` and `wrapSYCLBinariesFromFile` stay as thin wrappers or are removed.
- How the work is split into PRs. Suggested order: (1) collect and wrap once, plus LIT; (2) NativeCPU
  diagnostics; (3) E2E.

## 10. Related gaps (tracked separately)
- NativeCPU `-fsycl-link` support.
- `-fsycl-embed-ir` + `-fsycl-link` (untested in both models).
- `-fno-sycl-rdc` with multiple SYCL targets in the new model ([`Driver.cpp` L1573-L1584](https://github.com/intel/llvm/blob/aee9e285a9a04dcd4f8260fd80142a64e5fb1247/clang/lib/Driver/Driver.cpp#L1573-L1584), [#23526](https://github.com/intel/llvm/issues/23526)).
- NOM7 / U1b: move SYCL onto `bundleLinkedOutput`/`wrapDeviceImages`. Upstream SYCL already
  registers all targets at once (llvm/llvm-project#239010); what's missing is intel/llvm runtime support
  for upstream's registration format (§5).
