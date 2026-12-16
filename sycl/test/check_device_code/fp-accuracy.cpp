// DEFINE: %{common_opts} = -fsycl -fsycl-device-only -fno-math-errno \
// DEFINE: -ffp-accuracy=high -S -emit-llvm -o - %s

// RUN: %clangxx %{common_opts} | FileCheck %s

// RUN: %clangxx %{common_opts} -ffp-accuracy=low:exp \
// RUN: | FileCheck %s --check-prefix=CHECK-LOW-EXP
// RUN: %clangxx %{common_opts} -ffp-accuracy=low:tanh \
// RUN: | FileCheck %s --check-prefix=CHECK-LOW-TANH

#include <sycl/sycl.hpp>

#include <cmath>

SYCL_EXTERNAL auto foo(double x) { return std::cos(std::exp(std::log(x))); }

SYCL_EXTERNAL auto bar(double x) {
  return std::atan(x) + std::atanh(x) + std::acosh(x) + std::asinh(x) +
         std::cosh(x) + std::erf(x) + std::erfc(x) + std::exp2(x) +
         std::expm1(x) + std::log1p(x) + std::log2(x) + std::sinh(x) +
         std::tanh(x);
}

// CHECK-LABEL: define {{.*}}food
// CHECK: tail call noundef double @llvm.fpbuiltin.log.f64(double {{.*}}) #[[ATTR_HIGH:[0-9]+]]
// CHECK: tail call noundef double @llvm.fpbuiltin.exp.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.cos.f64(double {{.*}}) #[[ATTR_HIGH]]

// CHECK-LABEL: define {{.*}}bard
// CHECK: tail call noundef double @llvm.fpbuiltin.atan.f64(double {{.*}}) #[[ATTR_HIGH]], !sycl_used_aspects !{{[0-9]+}}
// CHECK: tail call noundef double @llvm.fpbuiltin.atanh.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.acosh.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.asinh.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.cosh.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.erf.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.erfc.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.exp2.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.expm1.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.log1p.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.log2.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.sinh.f64(double {{.*}}) #[[ATTR_HIGH]]
// CHECK: tail call noundef double @llvm.fpbuiltin.tanh.f64(double {{.*}}) #[[ATTR_HIGH]]

// CHECK: attributes #[[ATTR_HIGH]] = {{.*}}"fpbuiltin-max-error"="1.0"

// CHECK-LOW-EXP-LABEL: define {{.*}}food
// CHECK-LOW-EXP: tail call noundef double @llvm.fpbuiltin.log.f64(double {{.*}}) #[[ATTR_F1_HIGH:[0-9]+]]
// CHECK-LOW-EXP: tail call noundef double @llvm.fpbuiltin.exp.f64(double {{.*}}) #[[ATTR_F1_LOW:[0-9]+]]
// CHECK-LOW-EXP: tail call noundef double @llvm.fpbuiltin.cos.f64(double {{.*}}) #[[ATTR_F1_HIGH]]

// CHECK-LOW-EXP-LABEL: define {{.*}}bard
// CHECK-LOW-EXP: tail call noundef double @llvm.fpbuiltin.tanh.f64(double {{.*}}) #[[ATTR_F1_HIGH]]

// CHECK-F1: attributes #[[ATTR_F1_HIGH]] = {{.*}}"fpbuiltin-max-error"="1.0"
// CHECK-F1: attributes #[[ATTR_F1_LOW]] = {{.*}}"fpbuiltin-max-error"="67108864.0"

// CHECK-LOW-TANH-LABEL: define {{.*}}bard
// CHECK-LOW-TANH: tail call noundef double @llvm.fpbuiltin.tanh.f64(double {{.*}}) #[[ATTR_TANH_LOW:[0-9]+]]
// CHECK-LOW-TANH: attributes #[[ATTR_TANH_LOW]] = {{.*}}"fpbuiltin-max-error"="{{.*}}"
