extern "C"
inline float pch_test(float host_arg) { return host_arg; }

extern "C" __attribute__((sycl_device_only))
inline float pch_test(float device_arg) { return device_arg; }
