// Shared helpers for the IGCA specialization constant tests.

#pragma once

#include <sycl/detail/core.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/kernel_handler.hpp>
#include <sycl/specialization_id.hpp>

#include <optional>

namespace igca_test {

// A composite specialization constant: each member gets its own ID.
struct int_float {
  int i = 0;
  float f = 0;
};

constexpr bool operator==(const int_float &L, const int_float &R) {
  return L.i == R.i && L.f == R.f;
}

constexpr sycl::specialization_id<int> IntId(1);
constexpr sycl::specialization_id<float> FloatId(2.5f);
constexpr sycl::specialization_id<int_float> StructId(int_float{3, 4.5f});

struct spec_values {
  int i = 0;
  float f = 0;
  int_float s;
};

constexpr bool operator==(const spec_values &L, const spec_values &R) {
  return L.i == R.i && L.f == R.f && L.s == R.s;
}

constexpr bool operator!=(const spec_values &L, const spec_values &R) {
  return !(L == R);
}

// The default values of IntId, FloatId and StructId, and other values to set.
constexpr spec_values Defaults{1, 2.5f, {3, 4.5f}};
constexpr spec_values NonDefaults{42, 0.5f, {7, 8.5f}};

// Reads IntId, FloatId and StructId in a kernel.
inline spec_values read_spec_values(sycl::kernel_handler &KH) {
  return {KH.get_specialization_constant<IntId>(),
          KH.get_specialization_constant<FloatId>(),
          KH.get_specialization_constant<StructId>()};
}

// Launches a kernel on Q that reads IntId, FloatId and StructId. With Values,
// the host first sets them; otherwise the kernel sees their defaults.
inline spec_values
launch_spec_const_kernel(sycl::queue &Q,
                         std::optional<spec_values> Values = std::nullopt) {
  spec_values Result;
  {
    sycl::buffer<spec_values> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      if (Values) {
        CGH.set_specialization_constant<IntId>(Values->i);
        CGH.set_specialization_constant<FloatId>(Values->f);
        CGH.set_specialization_constant<StructId>(Values->s);
      }
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task(
          [=](sycl::kernel_handler KH) { Acc[0] = read_spec_values(KH); });
    });
  }
  return Result;
}

class bundle_kernel;

// The input kernel bundle of the kernel launch_with_kernel_bundle() runs.
inline sycl::kernel_bundle<sycl::bundle_state::input>
get_input_bundle(sycl::queue &Q) {
  return sycl::get_kernel_bundle<sycl::bundle_state::input>(
      Q.get_context(), {Q.get_device()},
      {sycl::get_kernel_id<bundle_kernel>()});
}

// Like launch_spec_const_kernel(), but through a kernel bundle: Values are set
// on the input bundle, which is then built and used for the launch.
inline spec_values
launch_with_kernel_bundle(sycl::queue &Q,
                          std::optional<spec_values> Values = std::nullopt) {
  auto Input = get_input_bundle(Q);
  if (Values) {
    Input.set_specialization_constant<IntId>(Values->i);
    Input.set_specialization_constant<FloatId>(Values->f);
    Input.set_specialization_constant<StructId>(Values->s);
  }
  auto Exe = sycl::build(Input);
  spec_values Result;
  {
    sycl::buffer<spec_values> Buf(&Result, 1);
    Q.submit([&](sycl::handler &CGH) {
      CGH.use_kernel_bundle(Exe);
      sycl::accessor Acc(Buf, CGH, sycl::write_only);
      CGH.single_task<bundle_kernel>(
          [=](sycl::kernel_handler KH) { Acc[0] = read_spec_values(KH); });
    });
  }
  return Result;
}

// Both the default values and the values set by the host must reach the
// kernel. Returns 0 on success.
inline int check_spec_constants(sycl::queue &Q) {
  return launch_spec_const_kernel(Q) == Defaults &&
                 launch_spec_const_kernel(Q, NonDefaults) == NonDefaults
             ? 0
             : 1;
}

} // namespace igca_test
