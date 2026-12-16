// Verify that a host function and its sycl_device_only overload with the same
// extern "C" signature are not reported as an ODR violation when the header
// is loaded from a PCH.
//
// Case 1: Device compilation, header loaded from a PCH.
// Case 2: Host compilation, header loaded from a PCH.
// Case 3: Device compilation, header included textually (no PCH, reference).
// Case 4: Host compilation, header included textually (no PCH, reference).

// Case 1:
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -emit-pch -x c++-header %S/Inputs/sycl-device-only-pch.h            \
// RUN:   -o %t.device.pch
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -include-pch %t.device.pch -fsyntax-only -verify %s

// Case 2:
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -emit-pch -x c++-header %S/Inputs/sycl-device-only-pch.h            \
// RUN:   -o %t.host.pch
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -include-pch %t.host.pch -fsyntax-only -verify %s

// Case 3:
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -include %S/Inputs/sycl-device-only-pch.h -fsyntax-only -verify %s

// Case 4:
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -include %S/Inputs/sycl-device-only-pch.h -fsyntax-only -verify %s

// expected-no-diagnostics

// Overload resolution must pick a single candidate on both host and device.
float use_pch(float x) { return pch_test(x); }
