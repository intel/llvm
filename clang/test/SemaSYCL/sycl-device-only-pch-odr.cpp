// Verify that a host function and its sycl_device_only overload with the same
// extern "C" signature are not reported as an ODR violation when the header
// is loaded from a PCH.
//
// Case 1: Device compilation, header loaded from a PCH built with -fmodules.
// Case 2: Device compilation, header loaded from a PCH built without -fmodules.
// Case 3: Host compilation, header loaded from a PCH built with -fmodules.
// Case 4: Device compilation, header included textually (no PCH, reference).
// Case 5: Host compilation, header included textually (no PCH, reference).

// Case 1:
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -fmodules -emit-pch -x c++-header %S/Inputs/sycl-device-only-pch.h  \
// RUN:   -o %t.pch
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -fmodules -include-pch %t.pch -fsyntax-only -verify %s

// Case 2:
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -emit-pch -x c++-header %S/Inputs/sycl-device-only-pch.h            \
// RUN:   -o %t.nomod.pch
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -include-pch %t.nomod.pch -fsyntax-only -verify %s

// Case 3:
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -fmodules -emit-pch -x c++-header %S/Inputs/sycl-device-only-pch.h  \
// RUN:   -o %t.host.pch
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -fmodules -include-pch %t.host.pch -fsyntax-only -verify %s

// Case 4:
// RUN: %clang_cc1 -std=c++20 -triple spir64-unknown-unknown -fsycl-is-device \
// RUN:   -fmodules -include %S/Inputs/sycl-device-only-pch.h -fsyntax-only   \
// RUN:   -verify %s

// Case 5:
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fsycl-is-host \
// RUN:   -fmodules -include %S/Inputs/sycl-device-only-pch.h -fsyntax-only   \
// RUN:   -verify %s

// expected-no-diagnostics

// Overload resolution must pick a single candidate on both host and device.
float use_pch(float x) { return pch_test(x); }
