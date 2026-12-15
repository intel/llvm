// Device code compiled for IGCA targets can be put in a shared library. The
// kernels of the library and of the executable are registered separately and
// must all be found. With -fsycl-allow-device-image-dependencies, a kernel of
// the executable can also call a SYCL_EXTERNAL function defined in the library.

// REQUIRES: level_zero, ocloc, arch-intel_gpu_pvc, llvm-spirv-igca-target
// UNSUPPORTED: windows
// UNSUPPORTED-INTENDED: The test links the shared library with -rpath.

// DEFINE: %{lib} = %{igca} %fPIC %shared_lib -DSOURCE2
// DEFINE: %{exe} = %{igca} -DSOURCE1 -L%t.dir -Wl,-rpath=%t.dir

// RUN: rm -rf %t.dir; mkdir -p %t.dir

// RUN: %{lib} --offload-arch=xe-pvc %s -o %t.dir/libaot.so
// RUN: %{exe} --offload-arch=xe-pvc %s -laot -o %t.dir/aot.out
// RUN: %{run} %t.dir/aot.out

// RUN: %{lib} --offload-arch=igca_20ca %s -o %t.dir/libspirv.so
// RUN: %{exe} --offload-arch=igca_20ca %s -lspirv -o %t.dir/spirv.out
// RUN: %{run} %t.dir/spirv.out

// RUN: %{lib} --offload-arch=xe-pvc,xe-mtl-u %s -o %t.dir/libmulti.so
// RUN: %{exe} --offload-arch=xe-pvc,xe-mtl-u %s -lmulti -o %t.dir/multi.out
// RUN: %{run} %t.dir/multi.out

// RUN: %if ocloc-concat-spirv %{ %{lib} --offload-arch=xe-pvc,igca_10 %s -o %t.dir/libmixed.so %}
// RUN: %if ocloc-concat-spirv %{ %{exe} --offload-arch=xe-pvc,igca_10 %s -lmixed -o %t.dir/mixed.out %}
// RUN: %if ocloc-concat-spirv %{ %{run} %t.dir/mixed.out %}

// RUN: %{lib} -DDEPS -fsycl-allow-device-image-dependencies --offload-arch=igca_20ca %s -o %t.dir/libdeps-spirv.so
// RUN: %{exe} -DDEPS -fsycl-allow-device-image-dependencies --offload-arch=igca_20ca %s -ldeps-spirv -o %t.dir/deps-spirv.out
// RUN: %{run} %t.dir/deps-spirv.out

// Device image dependencies are only tested for an IGCA target kept as SPIR-V.
// Level Zero links native binaries and the fat binaries of `ocloc concat` only
// statically, like for DeviceImageDependencies/dynamic_aot.cpp.

#include "Inputs/link_common.hpp"

SYCL_EXTERNAL int external_value();
bool run_second(sycl::queue &Q);

#ifdef SOURCE1
int main() {
  sycl::queue Q;
  bool OK =
      igca_link_test::run_and_check<class first_kernel>(Q, [] { return 1; }, 1);
#ifdef DEPS
  OK = OK && igca_link_test::run_and_check<class deps_kernel>(
                 Q, [] { return external_value(); }, 42);
#endif
  return OK && run_second(Q) ? 0 : 1;
}
#endif

#ifdef SOURCE2
bool run_second(sycl::queue &Q) {
  return igca_link_test::run_and_check<class second_kernel>(
      Q, [] { return 2; }, 2);
}

#ifdef DEPS
SYCL_EXTERNAL int external_value() { return 42; }
#endif
#endif
