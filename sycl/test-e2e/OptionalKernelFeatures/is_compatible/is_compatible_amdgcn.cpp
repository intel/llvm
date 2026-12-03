// REQUIRES: any-target-is-amd

// XFAIL: new-offload-model && windows
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/20797

// RUN: %clangxx -fsycl -fsycl-targets=amdgcn-amd-amdhsa -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=%{amd_arch} %S/Inputs/is_compatible_with_env.cpp -o %t.out

// RUN: %if !hip %{ not %} %{run} %t.out
