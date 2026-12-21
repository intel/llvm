// RUN: %clang_cc1 -fsycl-is-device -internal-isystem %S/Inputs -triple spir64-unknown-unknown -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck %s --check-prefix=GLOBAL < %t.ll
// RUN: FileCheck %s --implicit-check-not=__cxa_atexit --implicit-check-not=_ZGV --implicit-check-not=llvm.global_ctors < %t.ll

// This test checks the code generated for variables with a non-trivial
// destructor declared at work group scope. These variables are placed in local
// memory, but keep automatic storage duration: their destructor is called at
// the end of their scope, and is never registered with __cxa_atexit. Variables
// at work group scope that do not need a destructor are checked in
// pfwg-locals.cpp.
//
// The kernel object is also placed in local memory, but it is not lowered as
// work group scope code: every work item copies it and destroys it. This is
// allowed because a capture must be a legal kernel parameter (SYCL 2020
// 4.12.4), so its copy is a bitwise copy and its destructor has no effect
// (SYCL 2020 3.13.1 and 4.5.2).
//
// The SYCL lowering pass (LowerWGScope) always runs in clang for SYCL device
// compilation, so the checks are on the lowered code: work group scope code is
// executed by the work group leader only, between barriers.
//
// The globals are checked with a separate prefix so the GLOBAL-DAG lines can
// be placed next to the declarations they match.

#include "sycl.hpp"

// NonTrivial is captured by the KernelCapture kernel below. A type with a
// non-trivial destructor is only a legal kernel parameter if it is declared
// device copyable, so real code would need a specialization of
// sycl::is_device_copyable for it. It is omitted because the compiler does not
// check it and the mock sycl.hpp does not provide is_device_copyable.
struct NonTrivial {
  int I;
  ~NonTrivial() {}
};

void wg_func(sycl::group<1> G) {
  // GLOBAL-DAG: @_ZZ7wg_funcN4sycl3_V15groupILi1EEEE6InFunc = internal addrspace(3) global %struct.NonTrivial undef, align 4
  NonTrivial InFunc;
  G.parallel_for_work_item();
}

// CHECK-LABEL: define internal spir_func void @_ZZZ4mainENKUlRN4sycl3_V17handlerEE_clES2_ENKUlNS0_5groupILi1EEEE_clES5_(
// CHECK-SAME: !work_group_scope
// The destructors are called by the work group leader, between barriers.
// The variable in the loop body is destroyed at the end of every iteration.
// CHECK: for.body:
// CHECK: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: %[[CMP:cmpz[0-9]+]] = icmp eq i64
// CHECK-NEXT: br i1 %[[CMP]], label %[[LEADER:wg_leader[0-9]+]], label %[[CF:wg_cf[0-9]+]]
// CHECK: [[LEADER]]:
// CHECK-NEXT: call spir_func void @_ZN10NonTrivialD1Ev(ptr addrspace(4) {{.*}}addrspacecast (ptr addrspace(3) @_ZZZZ4mainENKUlRN4sycl3_V17handlerEE_clES2_ENKUlNS0_5groupILi1EEEE_clES5_E6InLoop to ptr addrspace(4)))
// CHECK-NEXT: br label %[[CF]]
// CHECK: [[CF]]:
// CHECK-NEXT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK: for.end:
// CHECK: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: %[[CMP:cmpz[0-9]+]] = icmp eq i64
// CHECK-NEXT: br i1 %[[CMP]], label %[[LEADER:wg_leader[0-9]+]], label %[[CF:wg_cf[0-9]+]]
// CHECK: [[LEADER]]:
// CHECK: call spir_func void @_ZN10NonTrivialD1Ev(ptr addrspace(4) {{.*}}addrspacecast (ptr addrspace(3) @_ZZZZ4mainENKUlRN4sycl3_V17handlerEE_clES2_ENKUlNS0_5groupILi1EEEE_clES5_E2NT to ptr addrspace(4)))
// CHECK-NEXT: br label %[[CF]]
// CHECK: [[CF]]:
// CHECK-NEXT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: ret void

int main() {
  sycl::queue Q;
  Q.submit([&](sycl::handler &CGH) {
    CGH.parallel_for_work_group<class Kernel>(
        sycl::range<1>{1}, sycl::range<1>{1}, [=](sycl::group<1> G) {
          // GLOBAL-DAG: @{{.*}}E2NT = internal addrspace(3) global %struct.NonTrivial undef, align 4
          NonTrivial NT;
          for (int J = 0; J < 2; ++J) {
            // GLOBAL-DAG: @{{.*}}E6InLoop = internal addrspace(3) global %struct.NonTrivial undef, align 4
            NonTrivial InLoop;
          }
        });
  });
  Q.submit([&](sycl::handler &CGH) {
    CGH.parallel_for_work_group<class KernelWGFunc>(
        sycl::range<1>{1}, sycl::range<1>{1},
        [=](sycl::group<1> G) { wg_func(G); });
  });
  // NonTrivial is a legal capture if it is declared device copyable, since its
  // destructor has no effect.
  NonTrivial CapDtor;
  Q.submit([&](sycl::handler &CGH) {
    CGH.parallel_for_work_group<class KernelCapture>(
        sycl::range<1>{1}, sycl::range<1>{1}, [=](sycl::group<1> G) {
          (void)CapDtor;
          G.parallel_for_work_item();
        });
  });
  Q.submit([&](sycl::handler &CGH) {
    CGH.parallel_for_work_group<class KernelArray>(
        sycl::range<1>{1}, sycl::range<1>{1}, [=](sycl::group<1> G) {
          // GLOBAL-DAG: @{{.*}}E5NTArr = internal addrspace(3) global [2 x %struct.NonTrivial] undef, align 4
          NonTrivial NTArr[2];
        });
  });
  return 0;
}

// A work group function other than the parallel_for_work_group lambda. It has
// work group scope because it calls parallel_for_work_item. It is called from
// a separate kernel because LowerWGScope does not lower a work group function
// that calls a work group function but does not call parallel_for_work_item.
// CHECK-LABEL: define linkonce_odr spir_func void @_Z7wg_funcN4sycl3_V15groupILi1EEE(
// CHECK-SAME: !work_group_scope
// The variable is destroyed by the work group leader after the work items are
// done with parallel_for_work_item.
// CHECK: call spir_func void @_ZN4sycl3_V15groupILi1EE22parallel_for_work_itemEv(
// CHECK: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: %cmpz = icmp eq i64
// CHECK-NEXT: br i1 %cmpz, label %wg_leader, label %wg_cf
// CHECK: wg_leader:
// CHECK-NEXT: call spir_func void @_ZN10NonTrivialD1Ev(ptr addrspace(4) {{.*}}addrspacecast (ptr addrspace(3) @_ZZ7wg_funcN4sycl3_V15groupILi1EEEE6InFunc to ptr addrspace(4)))
// CHECK-NEXT: br label %wg_cf
// CHECK: wg_cf:
// CHECK-NEXT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: ret void

// The kernel function of a kernel with a capture that has a non-trivial
// destructor. The kernel function is not work group scope, so it is not
// lowered: every work item copies the kernel object into local memory, calls
// the parallel_for_work_group lambda, and destroys the kernel object.
// CHECK-LABEL: define weak_odr spir_kernel void @_ZTSZZ4mainENKUlRN4sycl3_V17handlerEE1_clES2_E13KernelCapture(
// CHECK-NOT: !work_group_scope
// CHECK-SAME: {{[{]$}}
// CHECK-NOT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK: call void @llvm.memcpy.p4.p4.i64(ptr addrspace(4) {{.*}}addrspacecast (ptr addrspace(3) @[[KOBJ:_ZZ[0-9]+_ZTSZZ4mainENKUlRN4sycl3_V17handlerEE1_clES2_E13KernelCapture10NonTrivialE12__SYCLKernel]] to ptr addrspace(4)), ptr addrspace(4) {{.*}}%_arg_CapDtor.ascast
// CHECK-NOT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK: call spir_func void @_ZZZ4mainENKUlRN4sycl3_V17handlerEE1_clES2_ENKUlNS0_5groupILi1EEEE_clES5_(ptr addrspace(4) {{.*}}@[[KOBJ]]
// CHECK-NOT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK: call spir_func void @_ZZZ4mainENKUlRN4sycl3_V17handlerEE1_clES2_ENUlNS0_5groupILi1EEEE_D1Ev(ptr addrspace(4) {{.*}}@[[KOBJ]]
// CHECK-NEXT: ret void

// The elements of an array are destroyed in reverse order by a loop. Every
// iteration destroys one element on the work group leader, between barriers,
// and the loop state is shared with the other work items through local memory.
// CHECK-LABEL: define internal spir_func void @_ZZZ4mainENKUlRN4sycl3_V17handlerEE2_clES2_ENKUlNS0_5groupILi1EEEE_clES5_(
// CHECK-SAME: !work_group_scope
// CHECK: arraydestroy.body:
// CHECK-NEXT: %arraydestroy.elementPast = phi ptr addrspace(4) [ getelementptr inbounds nuw (i8, ptr addrspace(4) addrspacecast (ptr addrspace(3) @[[NTARR:_ZZZZ4mainENKUlRN4sycl3_V17handlerEE2_clES2_ENKUlNS0_5groupILi1EEEE_clES5_E5NTArr]] to ptr addrspace(4)), i64 8), %wg_cf ], [ %wg_val_arraydestroy.element, %[[CF:wg_cf[0-9]+]] ]
// CHECK: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: %[[CMP:cmpz[0-9]+]] = icmp eq i64
// CHECK-NEXT: br i1 %[[CMP]], label %[[LEADER:wg_leader[0-9]+]], label %[[CF]]
// CHECK: [[LEADER]]:
// CHECK-NEXT: %arraydestroy.element = getelementptr inbounds %struct.NonTrivial, ptr addrspace(4) %arraydestroy.elementPast, i64 -1
// CHECK-NEXT: store ptr addrspace(4) %arraydestroy.element, ptr addrspace(3) @[[ELEM:.*WG_arraydestroy.element]], align 8
// CHECK-NEXT: call spir_func void @_ZN10NonTrivialD1Ev(ptr addrspace(4) {{.*}}%arraydestroy.element)
// CHECK-NEXT: %arraydestroy.done = icmp eq ptr addrspace(4) %arraydestroy.element, addrspacecast (ptr addrspace(3) @[[NTARR]] to ptr addrspace(4))
// CHECK-NEXT: store i1 %arraydestroy.done, ptr addrspace(3) @[[DONE:.*WG_arraydestroy.done]], align 1
// CHECK-NEXT: br label %[[CF]]
// CHECK: [[CF]]:
// CHECK-NEXT: call spir_func void @_Z22__spirv_ControlBarrieriii(
// CHECK-NEXT: %wg_val_arraydestroy.done = load i1, ptr addrspace(3) @[[DONE]], align 1
// CHECK-NEXT: %wg_val_arraydestroy.element = load ptr addrspace(4), ptr addrspace(3) @[[ELEM]], align 8
// CHECK-NEXT: br i1 %wg_val_arraydestroy.done, label %{{arraydestroy.done[0-9]*}}, label %arraydestroy.body
