; Test that the entry points of different slices given with -igca-slices are
; put into different device images, in every split mode, and that the code
; they use is copied into every image.

; RUN: split-file %s %t

; -- No split: one image per slice.
; RUN: sycl-post-link -symbols -split=none -igca-slices=%t/slices.txt -S \
; RUN:   < %t/input.ll -o %t/none.table
; RUN: FileCheck %s -input-file=%t/none.table --check-prefix=NONE-TABLE
; RUN: FileCheck %s -input-file=%t/none_0.sym --check-prefix=NONE-SYM0
; RUN: FileCheck %s -input-file=%t/none_1.sym --check-prefix=NONE-SYM1
; RUN: FileCheck %s -input-file=%t/none_0.ll --check-prefix=NONE-IR0
; RUN: FileCheck %s -input-file=%t/none_1.ll --check-prefix=NONE-IR1
; NONE-TABLE: [Code|Symbols]
; NONE-TABLE-NEXT: none_0.ll|{{.*}}none_0.sym
; NONE-TABLE-NEXT: none_1.ll|{{.*}}none_1.sym
; NONE-TABLE-EMPTY:
; NONE-SYM0: k2
; NONE-SYM0-EMPTY:
; NONE-SYM1: k1
; NONE-SYM1-NEXT: k3
; NONE-SYM1-EMPTY:
; NONE-IR0-DAG: define {{.*}}spir_kernel void @k2(
; NONE-IR0-DAG: define {{.*}}spir_func void @helper(
; NONE-IR0-NOT: @k1(
; NONE-IR0-NOT: @k3(
; NONE-IR1-DAG: define {{.*}}spir_kernel void @k1(
; NONE-IR1-DAG: define {{.*}}spir_kernel void @k3(
; NONE-IR1-DAG: define {{.*}}spir_func void @helper(
; NONE-IR1-NOT: @k2(

; -- Per-source split: the slices split the translation units further.
; RUN: sycl-post-link -symbols -split=source -igca-slices=%t/slices.txt -S \
; RUN:   < %t/input.ll -o %t/source.table
; RUN: FileCheck %s -input-file=%t/source.table --check-prefix=SOURCE-TABLE
; RUN: FileCheck %s -input-file=%t/source_0.sym --check-prefix=SOURCE-SYM0
; RUN: FileCheck %s -input-file=%t/source_1.sym --check-prefix=SOURCE-SYM1
; RUN: FileCheck %s -input-file=%t/source_2.sym --check-prefix=SOURCE-SYM2
; SOURCE-TABLE: [Code|Symbols]
; SOURCE-TABLE-NEXT: source_0.ll|{{.*}}source_0.sym
; SOURCE-TABLE-NEXT: source_1.ll|{{.*}}source_1.sym
; SOURCE-TABLE-NEXT: source_2.ll|{{.*}}source_2.sym
; SOURCE-TABLE-EMPTY:
; SOURCE-SYM0: k3
; SOURCE-SYM0-EMPTY:
; SOURCE-SYM1: k2
; SOURCE-SYM1-EMPTY:
; SOURCE-SYM2: k1
; SOURCE-SYM2-EMPTY:

; -- Per-kernel split: every kernel is in its own image anyway.
; RUN: sycl-post-link -symbols -split=kernel -igca-slices=%t/slices.txt -S \
; RUN:   < %t/input.ll -o %t/kernel.table
; RUN: FileCheck %s -input-file=%t/kernel.table --check-prefix=KERNEL-TABLE
; KERNEL-TABLE: [Code|Symbols]
; KERNEL-TABLE-NEXT: kernel_0.ll|{{.*}}kernel_0.sym
; KERNEL-TABLE-NEXT: kernel_1.ll|{{.*}}kernel_1.sym
; KERNEL-TABLE-NEXT: kernel_2.ll|{{.*}}kernel_2.sym
; KERNEL-TABLE-EMPTY:

; -- An invalid slices file is an error.
; RUN: not sycl-post-link -symbols -split=none -igca-slices=%t/invalid.txt -S \
; RUN:   < %t/input.ll -o %t/invalid.table 2>&1 \
; RUN:   | FileCheck %s --check-prefix=INVALID
; INVALID: invalid entry point slice 'k1 first' in '{{.*}}invalid.txt'

;--- slices.txt
k1 0
k2 1
k3 0

;--- invalid.txt
k1 first

;--- input.ll
target triple = "spir64-unknown-unknown"

define spir_func void @helper() {
  ret void
}

define spir_kernel void @k1() #0 {
  call spir_func void @helper()
  ret void
}

define spir_kernel void @k2() #0 {
  call spir_func void @helper()
  ret void
}

define spir_kernel void @k3() #1 {
  ret void
}

attributes #0 = { "sycl-module-id"="a.cpp" }
attributes #1 = { "sycl-module-id"="b.cpp" }
