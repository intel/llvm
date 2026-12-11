// Tests the abilities involved with using an external host compiler

/// enabling with -fsycl-host-compiler
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=/some/dir/g++ %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_COMPILER %s
// HOST_COMPILER: clang{{.*}} "-fsycl-is-device"{{.*}} "-fsycl-int-header=[[INTHEADER:.+\.h]]" "-fsycl-int-footer={{.*}}"
// HOST_COMPILER: g++{{.*}} "-c" "-include" "[[INTHEADER]]"
// HOST_COMPILER-SAME: "-iquote"
// HOST_COMPILER-SAME: "-isystem" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include{{[/\\]+}}sycl"
// HOST_COMPILER-SAME: "-isystem" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include{{[/\\]+}}sycl{{[/\\]+}}stl_wrappers"
// HOST_COMPILER-SAME: "-isystem" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include"
// HOST_COMPILER-SAME: "-o" "[[HOSTOBJ:.+\.o]]"
// HOST_COMPILER: ld{{.*}} "[[HOSTOBJ]]"

// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=/some/dir/cl %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_COMPILER_CL %s
// HOST_COMPILER_CL: clang{{.*}} "-fsycl-is-device"{{.*}} "-fsycl-int-header=[[INTHEADER:.+\.h]]" "-fsycl-int-footer={{.*}}"
// HOST_COMPILER_CL: cl{{.*}} "-c" "-Fo[[HOSTOBJ:.+\.obj]]" "-FI" "[[INTHEADER]]"
// HOST_COMPILER_CL-SAME: "/external:W0"
// HOST_COMPILER_CL-SAME: "/external:I" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include{{[/\\]+}}sycl"
// HOST_COMPILER_CL-SAME: "/external:I" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include{{[/\\]+}}sycl{{[/\\]+}}stl_wrappers"
// HOST_COMPILER_CL-SAME: "/external:I" "{{.*}}bin{{[/\\]+}}..{{[/\\]+}}include"
// HOST_COMPILER_CL: link{{.*}} "[[HOSTOBJ]]"

/// check for additional host options
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -fsycl-host-compiler-options="-DFOO -DBAR" %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_OPTIONS %s
// HOST_OPTIONS: g++{{.*}} "-o" "[[HOSTOBJ:.+\.o]]"{{.*}} "-DFOO" "-DBAR"

// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -fsycl-host-compiler-options="/DFOO /DBAR /O2" %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_OPTIONS_CL %s
// HOST_OPTIONS_CL: cl{{.*}} "-Fo[[HOSTOBJ:.+\.obj]]"{{.*}} "/DFOO" "/DBAR" "/O2"

/// host-side defines: __SYCL_EXTERNAL_HOST_COMPILER__ always, SYCL_EXTERNAL
/// only with relocatable device code (the default)
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_DEFINES_RDC %s
// HOST_DEFINES_RDC: g++{{.*}} "-D" "__SYCL_EXTERNAL_HOST_COMPILER__" "-D" "SYCL_EXTERNAL="
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -fno-sycl-rdc -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_DEFINES_NO_RDC %s
// HOST_DEFINES_NO_RDC: g++{{.*}} "-D" "__SYCL_EXTERNAL_HOST_COMPILER__"
// HOST_DEFINES_NO_RDC-NOT: SYCL_EXTERNAL=
// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_DEFINES_RDC_CL %s
// HOST_DEFINES_RDC_CL: cl{{.*}} "/D" "__SYCL_EXTERNAL_HOST_COMPILER__" "/D" "SYCL_EXTERNAL="
// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -fno-sycl-rdc -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_DEFINES_NO_RDC_CL %s
// HOST_DEFINES_NO_RDC_CL: cl{{.*}} "/D" "__SYCL_EXTERNAL_HOST_COMPILER__"
// HOST_DEFINES_NO_RDC_CL-NOT: SYCL_EXTERNAL=

/// preprocessing
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -E %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_PREPROCESS %s
// HOST_PREPROCESS: append-file{{.*}} "--output=[[APPEND:.+\.cpp]]"
// HOST_PREPROCESS: g++{{.*}} "[[APPEND]]"{{.*}} "-E"{{.*}} "-o" "[[PPOUT2:.+\.ii]]"
// HOST_PREPROCESS: clang-offload-bundler{{.*}} "-input={{.*}}.ii" "-input=[[PPOUT2]]"

// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -E %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_PREPROCESS_CL %s
// HOST_PREPROCESS_CL: append-file{{.*}} "--output=[[APPEND:.+\.cpp]]"
// HOST_PREPROCESS_CL: cl{{.*}} "[[APPEND]]"{{.*}} "-P"{{.*}} "-Fi[[PPOUT2:.+\.ii]]"
// HOST_PREPROCESS_CL: clang-offload-bundler{{.*}} "-input={{.*}}.ii" "-input=[[PPOUT2]]"

/// obj output
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_OBJECT %s
// HOST_OBJECT: g++{{.*}} "-c"{{.*}} "-o" "[[OBJOUT:.+\.o]]"
// HOST_OBJECT: clang-offload-bundler{{.*}} "-input={{.*}}.bc" "-input=[[OBJOUT]]"

// RUN: %clang_cl -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -c %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_OBJECT_CL %s
// HOST_OBJECT_CL: cl{{.*}} "-c"{{.*}} "-Fo[[OBJOUT:.+\.obj]]"
// HOST_OBJECT_CL: clang-offload-bundler{{.*}} "-input={{.*}}.bc" "-input=[[OBJOUT]]"

/// assembly output
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -S %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_ASSEMBLY %s
// HOST_ASSEMBLY: g++{{.*}} "-S"{{.*}} "-o" "[[ASMOUT:.+\.s]]"
// HOST_ASSEMBLY: clang-offload-bundler{{.*}} "-input={{.*}}.bc" "-input=[[ASMOUT]]"

// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=cl -S %s -### 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_ASSEMBLY_CL %s
// HOST_ASSEMBLY_CL: cl{{.*}} "-c"{{.*}} "-Fa[[ASMOUT:.+\.s]]" "-Fo{{.*}}.obj"
// HOST_ASSEMBLY_CL: clang-offload-bundler{{.*}} "-input={{.*}}.bc" "-input=[[ASMOUT]]"

/// missing argument error -fsycl-host-compiler=
// RUN: not %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler= -c -### %s 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_COMPILER_NOARG %s
// HOST_COMPILER_NOARG: missing argument to '-fsycl-host-compiler='

/// error for -fsycl-host-compiler and -fsycl-unnamed-lambda combination 
// RUN: not %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -fsycl-unnamed-lambda -c -### %s 2>&1 \
// RUN:  | FileCheck -check-prefix=HOST_COMPILER_AND_UNNAMED_LAMBDA %s
// HOST_COMPILER_AND_UNNAMED_LAMBDA: error: cannot specify '-fsycl-unnamed-lambda' along with '-fsycl-host-compiler'

// -fsycl-host-compiler implies -fno-sycl-unnamed-lambda
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -c -### %s 2>&1 \
// RUN:  | FileCheck -check-prefix=IMPLY-NO-SYCL-UNNAMED-LAMBDA %s
// IMPLY-NO-SYCL-UNNAMED-LAMBDA: clang{{.*}} "-fno-sycl-unnamed-lambda"

/// -fsycl-host-compiler tells the device compilation that the host compiler is
/// external.
// RUN: %clangxx -### -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ -c %s 2>&1 \
// RUN:  | FileCheck -check-prefix=EXTERNAL_HOST_COMPILER %s
// EXTERNAL_HOST_COMPILER: clang{{.*}} "-fsycl-is-device"{{.*}} "-D__SYCL_EXTERNAL_HOST_COMPILER__"
// RUN: %clangxx -### -fsycl --no-offload-new-driver -c %s 2>&1 \
// RUN:  | FileCheck -check-prefix=NO_EXTERNAL_HOST_COMPILER %s
// NO_EXTERNAL_HOST_COMPILER-NOT: "-D__SYCL_EXTERNAL_HOST_COMPILER__"

/// Warning should not be emitted when using -fsycl-host-compiler when linking
// RUN: touch %t.o
// RUN: %clangxx -fsycl --no-offload-new-driver -fsycl-host-compiler=g++ %t.o -### 2>&1 \
// RUN:  | FileCheck -check-prefix=WARNING_HOST_COMPILER %s
// WARNING_HOST_COMPILER-NOT: warning: argument unused during compilation: '-fsycl-host-compiler=g++' [-Wunused-command-line-argument]

// Zc:__cplusplus, Zc:__cplusplus- check
// RUN: %clang_cl -### -fsycl-host-compiler=cl -fsycl --no-offload-new-driver %s 2>&1 | FileCheck -check-prefix=CHECK-ZC-CPLUSPLUS %s
// RUN: %clang_cl -### -fsycl-host-compiler=cl -fsycl --no-offload-new-driver -fsycl-host-compiler-options=/Zc:__cplusplus- %s 2>&1 | FileCheck -check-prefix=CHECK-ZC-CPLUSPLUS-MINUS %s
// RUN: %clang_cl -### %s 2>&1 | FileCheck -check-prefix=CHECK-NO-ZC-CPLUSPLUS %s
// RUN: %clang_cl -### -fsycl-host-compiler=g++ -fsycl --no-offload-new-driver %s 2>&1 | FileCheck -check-prefix=CHECK-NO-ZC-CPLUSPLUS %s
// CHECK-ZC-CPLUSPLUS: "/Zc:__cplusplus"
// CHECK-ZC-CPLUSPLUS-MINUS: "/Zc:__cplusplus-"
// CHECK-NO-ZC-CPLUSPLUS-NOT: "/Zc:__cplusplus"

/// -fsycl-host-compiler -save-temps behavior
// RUN: %clangxx -### -fsycl-host-compiler=g++ -fsycl --no-offload-new-driver \
// RUN:          -save-temps -c %s 2>&1 \
// RUN:   | FileCheck -check-prefix=CHECK_SAVE_TEMPS %s
// CHECK_SAVE_TEMPS-NOT: error: unsupported output type when using external host compiler
// CHECK_SAVE_TEMPS: clang{{.*}} "-fsycl-is-device"
// CHECK_SAVE_TEMPS-SAME: "-E" {{.*}} "-o" "[[PREPROC_OUT:.+sycl-spir64-unknown-unknown.ii]]"
// CHECK_SAVE_TEMPS-NEXT: clang{{.*}} "-fsycl-is-device"
// CHECK_SAVE_TEMPS-SAME: "-emit-llvm-bc" {{.*}} "-o" "[[DEVICE_BC:.+sycl-spir64-unknown-unknown.bc]]"{{.*}} "[[PREPROC_OUT]]"
// CHECK_SAVE_TEMPS-NEXT: append-file{{.*}} "--output=[[APPEND_CPP:.+\.cpp]]
// CHECK_SAVE_TEMPS-NEXT: g++{{.*}} "[[APPEND_CPP]]"{{.*}} "-c"
// CHECK_SAVE_TEMPS-SAME: "-o" "[[HOST_OBJ:.+\.o]]"
// CHECK_SAVE_TEMPS-NEXT: clang-offload-bundler{{.*}} "-input=[[DEVICE_BC]]" "-input=[[HOST_OBJ]]"

/// Test to verify binary from PATH is used
// RUN: rm -rf %t && mkdir -p %t/test_path
// RUN: touch %t/test_path/clang++ && chmod +x %t/test_path/clang++
// RUN: env "PATH=%t/test_path%{pathsep}%PATH%" \
// RUN: %clangxx -### -fsycl -fsycl-host-compiler=clang++ \
// RUN:   -fsycl-host-compiler-options=-DDUMMY_OPT --no-offload-new-driver \
// RUN:   %s 2>&1 \
// RUN: | FileCheck -check-prefix=PATH_CHECK %s
// PATH_CHECK: {{(/|\\\\)}}test_path{{(/|\\\\)}}clang++{{.*}} "-DDUMMY_OPT"
