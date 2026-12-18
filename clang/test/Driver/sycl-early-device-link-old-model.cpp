// Testing for early AOT device linking.  These tests use -fno-sycl-rdc
// -c to create final device binaries during the link step when using -fsycl.
// Behavior is restricted to spir64_gen targets for now.

// DEFINE: %{clang_install_dir} = %/S/Inputs/SYCL/bin

// Create object that contains final device image
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:          --target=x86_64-unknown-linux-gnu -Xsycl-target-backend \
// RUN:          "-device skl" -ccc-install-dir %{clang_install_dir} -### %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=CREATE_IMAGE
// CREATE_IMAGE: clang{{.*}} "-triple" "spir64_gen-unknown-unknown"{{.*}} "-fsycl-is-device"{{.*}} "-o" "[[DEVICE_BC:.+\.bc]]"
// CREATE_IMAGE: llvm-link{{.*}} "-o" "[[LIB_DEVICE_BC:.+\.bc]]"
// CREATE_IMAGE: llvm-link{{.*}} "[[DEVICE_BC]]" "[[LIB_DEVICE_BC]]"{{.*}} "-o" "[[FINAL_DEVICE_BC:.+\.bc]]"
// CREATE_IMAGE: sycl-post-link{{.*}} "-o" "[[POSTLINK_TABLE:.+\.table]]" "[[FINAL_DEVICE_BC]]"
// CREATE_IMAGE: file-table-tform{{.*}} "-o" "[[TFORM_TXT:.+\.txt]]" "[[POSTLINK_TABLE]]"
// CREATE_IMAGE: llvm-spirv{{.*}} "-o" "[[LLVMSPIRV_TXT:.+\.txt]]"{{.*}} "[[TFORM_TXT]]"
// CREATE_IMAGE: ocloc{{.*}} "-output" "[[OCLOC_OUT:.+\.out]]" "-file" "[[LLVMSPIRV_TXT]]"{{.*}} "-device" "skl"
// CREATE_IMAGE: file-table-tform{{.*}} "-o" "[[TFORM_TABLE:.+\.table]]" "[[POSTLINK_TABLE]]" "[[OCLOC_OUT]]"
// CREATE_IMAGE: clang-offload-wrapper{{.*}} "-o=[[WRAPPER_BC:.+\.bc]]" "-no-bundle-sections"
// CREATE_IMAGE: clang{{.*}} "-fsycl-is-host"{{.*}} "-mlink-bitcode-file" "[[WRAPPER_BC]]"
// CREATE_IMAGE-NOT: clang-offload-bundler
 
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:          --target=x86_64-unknown-linux-gnu -Xsycl-target-backend \
// RUN:          "-device skl" -ccc-install-dir %{clang_install_dir} -ccc-print-phases %s \
// RUN:          -fsycl-instrument-device-code --no-offloadlib 2>&1 \
// RUN:  | FileCheck %s -check-prefix=CREATE_IMAGE_PHASES
// CREATE_IMAGE_PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (host-sycl)
// CREATE_IMAGE_PHASES: 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// CREATE_IMAGE_PHASES: 2: compiler, {1}, ir, (host-sycl)
// CREATE_IMAGE_PHASES: 3: input, "[[INPUT]]", c++, (device-sycl)
// CREATE_IMAGE_PHASES: 4: preprocessor, {3}, c++-cpp-output, (device-sycl)
// CREATE_IMAGE_PHASES: 5: compiler, {4}, ir, (device-sycl)
// CREATE_IMAGE_PHASES: 6: input, "{{.*}}libsycl-itt-user-wrappers.bc", ir, (device-sycl)
// CREATE_IMAGE_PHASES: 7: input, "{{.*}}libsycl-itt-compiler-wrappers.bc", ir, (device-sycl)
// CREATE_IMAGE_PHASES: 8: input, "{{.*}}libsycl-itt-stubs.bc", ir, (device-sycl)
// CREATE_IMAGE_PHASES: 9: linker, {6, 7, 8}, ir, (device-sycl)
// CREATE_IMAGE_PHASES: 10: linker, {5, 9}, ir, (device-sycl)
// CREATE_IMAGE_PHASES: 11: sycl-post-link, {10}, tempfiletable, (device-sycl)
// CREATE_IMAGE_PHASES: 12: file-table-tform, {11}, tempfilelist, (device-sycl)
// CREATE_IMAGE_PHASES: 13: llvm-spirv, {12}, tempfilelist, (device-sycl)
// CREATE_IMAGE_PHASES: 14: backend-compiler, {13}, image, (device-sycl)
// CREATE_IMAGE_PHASES: 15: file-table-tform, {11, 14}, tempfiletable, (device-sycl)
// CREATE_IMAGE_PHASES: 16: clang-offload-wrapper, {15}, ir, (device-sycl)
// CREATE_IMAGE_PHASES: 17: offload, "host-sycl (x86_64-unknown-linux-gnu)" {2}, "device-sycl (spir64_gen-unknown-unknown)" {16}, ir
// CREATE_IMAGE_PHASES: 18: backend, {17}, assembler, (host-sycl)
// CREATE_IMAGE_PHASES: 19: assembler, {18}, object, (host-sycl)
// CREATE_IMAGE_PHASES-NOT: clang-offload-bundler

// Each AOT target has its wrapper module linked into the host object.
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver \
// RUN:          -fsycl-targets=intel_gpu_acm_g10,intel_gpu_bmg_g21 \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} -### %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=MULTI_ARCH
// MULTI_ARCH: llvm-link{{.*}} "--only-needed"
// MULTI_ARCH: clang-offload-wrapper{{.*}} "-o=[[WRAPPER_ACM:.+\.bc]]" "-no-bundle-sections"
// MULTI_ARCH: llvm-link{{.*}} "--only-needed"
// MULTI_ARCH: clang-offload-wrapper{{.*}} "-o=[[WRAPPER_BMG:.+\.bc]]" "-no-bundle-sections"
// MULTI_ARCH: clang{{.*}} "-fsycl-is-host"{{.*}} "-mlink-bitcode-file" "[[WRAPPER_ACM]]" "-mlink-bitcode-file" "[[WRAPPER_BMG]]"
// MULTI_ARCH-NOT: clang-offload-bundler

// -save-temps changes the name of the linked device libraries, which are still
// linked with --only-needed.
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=intel_gpu_acm_g10 \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:          -save-temps -### %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=SAVE_TEMPS
// SAVE_TEMPS: llvm-link{{.*}} "--only-needed"

// An external host compiler can't link in the wrapper module, so the device
// image is bundled.
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:          -fsycl-host-compiler=g++ -### %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=HOST_COMPILER \
// RUN:      --implicit-check-not=-no-bundle-sections --implicit-check-not=-mlink-bitcode-file
// HOST_COMPILER: clang-offload-wrapper
// HOST_COMPILER: clang-offload-bundler{{.*}} "-targets=sycl-spir64_gen_image-unknown-unknown,host-x86_64-unknown-linux-gnu"

// Without a host backend the wrapper module isn't linked in.
// RUN: %clangxx -fsyntax-only -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64_gen \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} -### %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=SYNTAX_ONLY \
// RUN:      --implicit-check-not=-no-bundle-sections --implicit-check-not=-mlink-bitcode-file
// SYNTAX_ONLY: clang{{.*}} "-fsycl-is-host"

// Use of -fno-sycl-rdc -c with non-AOT should not perform the device link.
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64 \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-print-phases %s \
// RUN:          --no-offloadlib 2>&1 \
// RUN:  | FileCheck %s -check-prefix=JIT_ONLY_PHASES
// JIT_ONLY_PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (device-sycl)
// JIT_ONLY_PHASES: 1: preprocessor, {0}, c++-cpp-output, (device-sycl)
// JIT_ONLY_PHASES: 2: compiler, {1}, ir, (device-sycl)
// JIT_ONLY_PHASES: 3: offload, "device-sycl (spir64-unknown-unknown)" {2}, ir
// JIT_ONLY_PHASES: 4: input, "[[INPUT]]", c++, (host-sycl)
// JIT_ONLY_PHASES: 5: preprocessor, {4}, c++-cpp-output, (host-sycl)
// JIT_ONLY_PHASES: 6: offload, "host-sycl (x86_64-unknown-linux-gnu)" {5}, "device-sycl (spir64-unknown-unknown)" {2}, c++-cpp-output
// JIT_ONLY_PHASES: 7: compiler, {6}, ir, (host-sycl)
// JIT_ONLY_PHASES: 8: backend, {7}, assembler, (host-sycl)
// JIT_ONLY_PHASES: 9: assembler, {8}, object, (host-sycl)
// JIT_ONLY_PHASES: 10: clang-offload-bundler, {3, 9}, object, (host-sycl)

// Mix and match JIT and AOT phases check.  Expectation is for AOT to perform
// early device link, and JIT to just produce the LLVM-IR.
// RUN: %clangxx -c -fno-sycl-rdc -fsycl --no-offload-new-driver -fsycl-targets=spir64,spir64_gen \
// RUN:          --target=x86_64-unknown-linux-gnu -ccc-install-dir %{clang_install_dir} \
// RUN:          -Xsycl-target-backend=spir64_gen "-device skl" \
// RUN:          -fsycl-instrument-device-code -ccc-print-phases %s --no-offloadlib 2>&1 \
// RUN:  | FileCheck %s -check-prefix=JIT_AOT_PHASES
// JIT_AOT_PHASES: 0: input, "[[INPUT:.+\.cpp]]", c++, (device-sycl)
// JIT_AOT_PHASES: 1: preprocessor, {0}, c++-cpp-output, (device-sycl)
// JIT_AOT_PHASES: 2: compiler, {1}, ir, (device-sycl)
// JIT_AOT_PHASES: 3: offload, "device-sycl (spir64-unknown-unknown)" {2}, ir
// JIT_AOT_PHASES: 4: input, "[[INPUT]]", c++, (host-sycl)
// JIT_AOT_PHASES: 5: preprocessor, {4}, c++-cpp-output, (host-sycl)
// JIT_AOT_PHASES: 6: compiler, {5}, ir, (host-sycl)
// JIT_AOT_PHASES: 7: input, "[[INPUT]]", c++, (device-sycl)
// JIT_AOT_PHASES: 8: preprocessor, {7}, c++-cpp-output, (device-sycl)
// JIT_AOT_PHASES: 9: compiler, {8}, ir, (device-sycl)
// JIT_AOT_PHASES: 10: input, "{{.*}}libsycl-itt-user-wrappers.bc", ir, (device-sycl)
// JIT_AOT_PHASES: 11: input, "{{.*}}libsycl-itt-compiler-wrappers.bc", ir, (device-sycl)
// JIT_AOT_PHASES: 12: input, "{{.*}}libsycl-itt-stubs.bc", ir, (device-sycl)
// JIT_AOT_PHASES: 13: linker, {10, 11, 12}, ir, (device-sycl)
// JIT_AOT_PHASES: 14: linker, {9, 13}, ir, (device-sycl)
// JIT_AOT_PHASES: 15: sycl-post-link, {14}, tempfiletable, (device-sycl)
// JIT_AOT_PHASES: 16: file-table-tform, {15}, tempfilelist, (device-sycl)
// JIT_AOT_PHASES: 17: llvm-spirv, {16}, tempfilelist, (device-sycl)
// JIT_AOT_PHASES: 18: backend-compiler, {17}, image, (device-sycl)
// JIT_AOT_PHASES: 19: file-table-tform, {15, 18}, tempfiletable, (device-sycl)
// JIT_AOT_PHASES: 20: clang-offload-wrapper, {19}, ir, (device-sycl)
// JIT_AOT_PHASES: 21: offload, "host-sycl (x86_64-unknown-linux-gnu)" {6}, "device-sycl (spir64_gen-unknown-unknown)" {20}, ir
// JIT_AOT_PHASES: 22: backend, {21}, assembler, (host-sycl)
// JIT_AOT_PHASES: 23: assembler, {22}, object, (host-sycl)
// JIT_AOT_PHASES: 24: clang-offload-bundler, {3, 23}, object, (host-sycl)

// Consume object and library that contain final device images.
// RUN: %clangxx -fsycl --no-offload-new-driver --target=x86_64-unknown-linux-gnu -### \
// RUN:          %S/Inputs/SYCL/objgenimage.o %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=CONSUME_OBJ
// CONSUME_OBJ-NOT: linked binaries do not contain expected
// CONSUME_OBJ: clang-offload-bundler{{.*}} "-type=o" "-targets=sycl-spir64_gen_image-unknown-unknown" "-input={{.*}}objgenimage.o" "-output=[[DEVICE_IMAGE_OBJ:.+\.o]]
// CONSUME_OBJ: ld{{.*}} "[[DEVICE_IMAGE_OBJ]]"

// RUN: %clangxx -fsycl --no-offload-new-driver --target=x86_64-unknown-linux-gnu -### \
// RUN:          %S/Inputs/SYCL/libgenimage.a  %s 2>&1 \
// RUN:  | FileCheck %s -check-prefix=CONSUME_LIB
// CONSUME_LIB-NOT: linked binaries do not contain expected
// CONSUME_LIB: clang-offload-bundler{{.*}} "-type=aoo" "-targets=sycl-spir64_gen_image-unknown-unknown" "-input={{.*}}libgenimage.a" "-output=[[DEVICE_IMAGE_LIB:.+\.txt]]
// CONSUME_LIB: ld{{.*}} "@[[DEVICE_IMAGE_LIB]]"
