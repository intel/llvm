// Verify that a host function and its sycl_device_only overload with the same
// extern "C" signature are not reported as an ODR violation or merged when
// the declarations are loaded from modules.
//
// Case 1: Device compilation, header loaded from two modules.
// Case 2: Host compilation, header loaded from two modules.

// RUN: rm -rf %t
// RUN: split-file %s %t

// Case 1:
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device        \
// RUN:   -fsyntax-only %t/test.cpp -verify

// Case 2:
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host        \
// RUN:   -fsyntax-only %t/test.cpp -verify

#--- module.modulemap
module M1 { header "m1.h" }
module M2 { header "m2.h" }

#--- common.h
extern "C"
inline float module_test(float host_arg) { return host_arg; }

extern "C" __attribute__((sycl_device_only))
inline float module_test(float device_arg) { return device_arg; }

#--- m1.h
#include "common.h"

#--- m2.h
#include "common.h"

#--- test.cpp
#include "m1.h"
#include "m2.h"

// expected-no-diagnostics

// Overload resolution must pick a single candidate on both host and device.
float use_module(float x) { return module_test(x); }
