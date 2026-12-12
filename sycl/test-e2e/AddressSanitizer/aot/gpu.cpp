// REQUIRES: linux, gpu && level_zero
// REQUIRES: (arch-intel_gpu_pvc || gpu-intel-dg2 || arch-intel_gpu_bmg_g21)

// RUN: %{run-aux} %{build} %device_asan_aot_gpu_flags -O0 -g %S/Inputs/host-usm-oob.cpp -o %t.out
// RUN: %{run} not --crash %t.out 2>&1 | FileCheck %S/Inputs/host-usm-oob.cpp

// RUN: %{run-aux} %{build} %device_asan_aot_gpu_flags -O1 -g %S/Inputs/host-usm-oob.cpp -o %t.out
// RUN: %{run} not --crash %t.out 2>&1 | FileCheck %S/Inputs/host-usm-oob.cpp

// RUN: %{run-aux} %{build} %device_asan_aot_gpu_flags -O2 -g %S/Inputs/host-usm-oob.cpp -o %t.out
// RUN: %{run} not --crash %t.out 2>&1 | FileCheck %S/Inputs/host-usm-oob.cpp

// RUN: %{run-aux} %{build} %device_asan_aot_gpu_flags -O3 -g %S/Inputs/host-usm-oob.cpp -o %t.out
// RUN: %{run} not --crash %t.out 2>&1 | FileCheck %S/Inputs/host-usm-oob.cpp
