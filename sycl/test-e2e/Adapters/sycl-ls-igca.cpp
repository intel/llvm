// Check that sycl-ls --verbose prints the IGCA target name (e.g. igca_20c) of
// devices that support the IGCA query.

// REQUIRES: aspect-ext_intel_igca

// RUN: %{run} sycl-ls --verbose | FileCheck %s

// CHECK: {{.*}}DeviceID          : {{.*}}
// CHECK-NEXT: {{.*}}IGCA              : {{igca_[0-9]+[cr]?$}}
