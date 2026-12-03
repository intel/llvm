// RUN-IF: target-nvidia && cuda_dev_kit, %{build} -o %t.out %cuda_options
// RUN-IF: target-nvidia && run-mode, %{run} %t.out

// REQUIRES: target-nvidia

#include <cuda.h>
#include <sycl/backend.hpp>
#include <sycl/detail/core.hpp>
#include <vector>

class mykernel;

int main() {
  sycl::queue q;
  sycl::context ctxt = q.get_context();
  sycl::kernel_id k_id = sycl::get_kernel_id<mykernel>();
  auto bundle =
      sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctxt, {k_id});
  assert(!bundle.empty());
  sycl::kernel krn = bundle.get_kernel(k_id);
  sycl::buffer<int> buf(sycl::range<1>(1));
  q.submit([&](sycl::handler &cgh) {
    sycl::accessor acc(buf, cgh);
    cgh.single_task<mykernel>([=]() { acc[0] = 42; });
  });
  const auto img = *(bundle.begin());
  const auto bytes = img.ext_oneapi_get_backend_content();
  CUmodule m;
  CUresult result =
      cuModuleLoadData(&m, reinterpret_cast<const void *>(bytes.data()));
  assert(result == CUDA_SUCCESS);
  return 0;
}
