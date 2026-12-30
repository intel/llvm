// Test -fsycl-allow-device-image-dependencies with a single dynamic library on Windows
// and Linux.

// RUN: rm -rf %t.dir; mkdir -p %t.dir
// RUN: %clangxx -fsycl %fPIC -I %S/Inputs -c %S/Inputs/d.cpp -o %t.dir/d%obj_ext
// RUN: %clangxx -fsycl %fPIC %shared_lib -fsycl-allow-device-image-dependencies -I %S/Inputs \
// RUN:    %S/Inputs/a.cpp                                                              \
// RUN:    %S/Inputs/b.cpp                                                              \
// RUN:    %S/Inputs/c.cpp                                                              \
// RUN:    %t.dir/d%obj_ext                                                             \
// RUN:    %S/Inputs/wrapper.cpp                                                        \
// RUN:    -o %if windows %{%t.dir/device_single.dll%} %else %{%t.dir/libdevice_single.so%}

// RUN: %if !windows %{%{run-aux}%}              \
// RUN: %{build} -I%S/Inputs -o %t.dir/%{t:stem}.out           \
// RUN: %if windows                              \
// RUN:   %{%t.dir/device_single.lib%}               \
// RUN: %else                                    \
// RUN:   %{-L%t.dir -ldevice_single -Wl,-rpath=%t.dir%}

// RUN: %{run} %t.dir/%{t:stem}.out

// Link d's fat object into a non-SYCL executable too.
// RUN: %if !windows %{%{run-aux}%} %clangxx %if windows %{-fms-runtime-lib=dll%} %if preview-mode %{-Wno-unused-command-line-argument%} -I%S/Inputs %s %t.dir/d%obj_ext -o %t.dir/%{t:stem}.host.out %if windows %{%sycl_options %t.dir/device_single.lib%} %else %{-L%t.dir -ldevice_single -Wl,-rpath=%t.dir%}
// RUN: %{run} %t.dir/%{t:stem}.host.out

// XFAIL: target-native_cpu
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/20142

#include "wrapper.hpp"

int main() { return (wrapper()); }
