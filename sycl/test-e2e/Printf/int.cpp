// This test is written with an aim to check that experimental::printf behaves
// in the same way as printf from C99/C11
//
// The test is written using conversion specifiers table from cppreference [1]
// [1]: https://en.cppreference.com/w/cpp/io/c/fprintf
//
// UNSUPPORTED: target-amd
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/22300
// XFAIL: spirv-backend && gpu && run-mode
// XFAIL-TRACKER: https://github.com/intel/llvm/issues/21314
// RUN: %{build} -o %t.out
// RUN: %{run} %t.out | FileCheck %s
// FIXME: Remove dedicated constant address space testing once generic AS
//        support is considered stable.
// RUN: %{build} -o %t.constant.out -DTEST_CONSTANT_AS
// RUN: %{run} %t.constant.out | FileCheck %s

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/builtins.hpp>

#include "helper.hpp"

using namespace sycl;

void do_d_i_test(
    bool is_cuda,
    bool is_qualcomm_opencl) { // %d, %i signed integer, decimal representation
  // Some reference values
  constexpr char CHAR_VALUE = 0x7B;     // 123
  constexpr short SHORT_VALUE = 0x3039; // 12345
  constexpr int INT_VALUE = 0x499602D3; // 1234567891
  constexpr long LONG_VALUE = INT_VALUE;
  constexpr long long LONG_LONG_VALUE =
      0x112210F4B2D230A2; // 1234567891011121314

  signed char hhd = CHAR_VALUE;
  short hd = SHORT_VALUE;
  int d = INT_VALUE;
  long ld = LONG_VALUE;
  long long lld = LONG_LONG_VALUE;
  intmax_t jd = LONG_LONG_VALUE;
  size_t zd = LONG_LONG_VALUE;
  ptrdiff_t td = LONG_LONG_VALUE;

  // Format strings for %d specifier
  FORMAT_STRING(fmt_d_default) = "\tsigned char: %hhd\n"
                                 "\tshort: %hd\n"
                                 "\tint: %d\n"
                                 "\tlong: %ld\n"
                                 "\tlong long: %lld\n"
                                 "\tintmax_t: %jd\n"
                                 "\tsigned size_t: %zd\n"
                                 "\tptrdiff_t: %td\n";
  FORMAT_STRING(fmt_d_cuda) = "\tsigned char: %d\n"
                              "\tshort: %d\n"
                              "\tint: %d\n"
                              "\tlong: %ld\n"
                              "\tlong long: %lld\n"
                              "\tintmax_t: %lld\n"
                              "\tsigned size_t: %lld\n"
                              "\tptrdiff_t: %lld\n";
  FORMAT_STRING(fmt_d_opencl) = "\tsigned char: %hhd\n"
                                "\tshort: %hd\n"
                                "\tint: %d\n"
                                "\tlong: %ld\n"
                                "\tlong long: %ld\n"
                                "\tintmax_t: %ld\n"
                                "\tsigned size_t: %ld\n"
                                "\tptrdiff_t: %ld\n";
  // Format strings for %i specifier
  FORMAT_STRING(fmt_i_default) = "\tsigned char: %hhi\n"
                                 "\tshort: %hi\n"
                                 "\tint: %i\n"
                                 "\tlong: %li\n"
                                 "\tlong long: %lli\n"
                                 "\tintmax_t: %ji\n"
                                 "\tsigned size_t: %zi\n"
                                 "\tptrdiff_t: %ti\n";
  FORMAT_STRING(fmt_i_cuda) = "\tsigned char: %i\n"
                              "\tshort: %i\n"
                              "\tint: %i\n"
                              "\tlong: %li\n"
                              "\tlong long: %lli\n"
                              "\tintmax_t: %lli\n"
                              "\tsigned size_t: %lli\n"
                              "\tptrdiff_t: %lli\n";
  FORMAT_STRING(fmt_i_opencl) = "\tsigned char: %hhi\n"
                                "\tshort: %hi\n"
                                "\tint: %i\n"
                                "\tlong: %li\n"
                                "\tlong long: %li\n"
                                "\tintmax_t: %li\n"
                                "\tsigned size_t: %li\n"
                                "\tptrdiff_t: %li\n";

  ext::oneapi::experimental::printf("Decimal positive values:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_d_cuda, hhd, hd, d, ld, lld, jd, zd,
                                      td);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_d_opencl, (int)hhd, (int)hd, d,
                                      (long long)ld, lld, jd, zd, td);
  } else {
    ext::oneapi::experimental::printf(fmt_d_default, hhd, hd, d, ld, lld, jd,
                                      zd, td);
  }
  // CHECK: Decimal positive values:
  // CHECK-NEXT: signed char: 123
  // CHECK-NEXT: short: 12345
  // CHECK-NEXT: int: 1234567891
  // CHECK-NEXT: long: 1234567891
  // CHECK-NEXT: long long: 1234567891011121314
  // CHECK-NEXT: intmax_t: 1234567891011121314
  // CHECK-NEXT: signed size_t: 1234567891011121314
  // CHECK-NEXT: ptrdiff_t: 1234567891011121314

  ext::oneapi::experimental::printf("Integer positive values:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_i_cuda, hhd, hd, d, ld, lld, jd, zd,
                                      td);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_i_opencl, (int)hhd, (int)hd, d,
                                      (long long)ld, lld, jd, zd, td);
  } else {
    ext::oneapi::experimental::printf(fmt_i_default, hhd, hd, d, ld, lld, jd,
                                      zd, td);
  }
  // CHECK: Integer positive values:
  // CHECK-NEXT: signed char: 123
  // CHECK-NEXT: short: 12345
  // CHECK-NEXT: int: 1234567891
  // CHECK-NEXT: long: 1234567891
  // CHECK-NEXT: long long: 1234567891011121314
  // CHECK-NEXT: intmax_t: 1234567891011121314
  // CHECK-NEXT: signed size_t: 1234567891011121314
  // CHECK-NEXT: ptrdiff_t: 1234567891011121314

  hhd = -hhd;
  hd = -hd;
  d = -d;
  ld = -ld;
  lld = -lld;
  jd = -jd;
  zd = -zd;
  td = -td;

  ext::oneapi::experimental::printf("Decimal negative values:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_d_cuda, hhd, hd, d, ld, lld, jd, zd,
                                      td);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_d_opencl, (int)hhd, (int)hd, d,
                                      (long long)ld, lld, jd, zd, td);
  } else {
    ext::oneapi::experimental::printf(fmt_d_default, hhd, hd, d, ld, lld, jd,
                                      zd, td);
  }
  // CHECK: Decimal negative values:
  // CHECK-NEXT: signed char: -123
  // CHECK-NEXT: short: -12345
  // CHECK-NEXT: int: -1234567891
  // CHECK-NEXT: long: -1234567891
  // CHECK-NEXT: long long: -1234567891011121314
  // CHECK-NEXT: intmax_t: -1234567891011121314
  // CHECK-NEXT: signed size_t: -1234567891011121314
  // CHECK-NEXT: ptrdiff_t: -1234567891011121314

  ext::oneapi::experimental::printf("Integer negative values:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_i_cuda, hhd, hd, d, ld, lld, jd, zd,
                                      td);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_i_opencl, (int)hhd, (int)hd, d,
                                      (long long)ld, lld, jd, zd, td);
  } else {
    ext::oneapi::experimental::printf(fmt_i_default, hhd, hd, d, ld, lld, jd,
                                      zd, td);
  }
  // CHECK: Integer negative values:
  // CHECK-NEXT: signed char: -123
  // CHECK-NEXT: short: -12345
  // CHECK-NEXT: int: -1234567891
  // CHECK-NEXT: long: -1234567891
  // CHECK-NEXT: long long: -1234567891011121314
  // CHECK-NEXT: intmax_t: -1234567891011121314
  // CHECK-NEXT: signed size_t: -1234567891011121314
  // CHECK-NEXT: ptrdiff_t: -1234567891011121314
}

void do_o_test(
    bool is_cuda,
    bool is_qualcomm_opencl) { // %o unsigned integer, octal representation
  // Some reference values
  constexpr unsigned char CHAR_VALUE = 0123;
  constexpr unsigned short SHORT_VALUE = 0123456;
  constexpr unsigned int INT_VALUE = 012345670123;
  constexpr unsigned long LONG_VALUE = INT_VALUE;
  constexpr unsigned long long LONG_LONG_VALUE = 01234567012345670123456;

  unsigned char hho = CHAR_VALUE;
  unsigned short ho = SHORT_VALUE;
  unsigned int o = INT_VALUE;
  unsigned long lo = LONG_VALUE;
  unsigned long long llo = LONG_LONG_VALUE;
  uintmax_t jo = LONG_LONG_VALUE;
  size_t zo = LONG_LONG_VALUE;
  ptrdiff_t to = LONG_LONG_VALUE;

  FORMAT_STRING(fmt_o_default) = "\tunsigned char: %hho\n"
                                 "\tunsigned short: %ho\n"
                                 "\tunsigned int: %o\n"
                                 "\tunsigned long: %lo\n"
                                 "\tunsigned long long: %llo\n"
                                 "\tuintmax_t: %jo\n"
                                 "\tsize_t: %zo\n"
                                 "\tptrdiff_t (unsigned version): %to\n";
  FORMAT_STRING(fmt_o_cuda) = "\tunsigned char: %o\n"
                              "\tunsigned short: %o\n"
                              "\tunsigned int: %o\n"
                              "\tunsigned long: %lo\n"
                              "\tunsigned long long: %llo\n"
                              "\tuintmax_t: %llo\n"
                              "\tsize_t: %llo\n"
                              "\tptrdiff_t (unsigned version): %llo\n";
  FORMAT_STRING(fmt_o_opencl) = "\tunsigned char: %hho\n"
                                "\tunsigned short: %ho\n"
                                "\tunsigned int: %o\n"
                                "\tunsigned long: %lo\n"
                                "\tunsigned long long: %lo\n"
                                "\tuintmax_t: %lo\n"
                                "\tsize_t: %lo\n"
                                "\tptrdiff_t (unsigned version): %lo\n";

  ext::oneapi::experimental::printf("Octal:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_o_cuda, hho, ho, o, lo, llo, jo, zo,
                                      to);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_o_opencl, (unsigned)hho, (unsigned)ho,
                                      o, (unsigned long long)lo, llo, jo, zo,
                                      to);
  } else {
    ext::oneapi::experimental::printf(fmt_o_default, hho, ho, o, lo, llo, jo,
                                      zo, to);
  }
  // CHECK: Octal:
  // CHECK-NEXT: unsigned char: 123
  // CHECK-NEXT: unsigned short: 123456
  // CHECK-NEXT: unsigned int: 12345670123
  // CHECK-NEXT: unsigned long: 12345670123
  // CHECK-NEXT: unsigned long long: 1234567012345670123456
  // CHECK-NEXT: uintmax_t: 1234567012345670123456
  // CHECK-NEXT: size_t: 1234567012345670123456
  // CHECK-NEXT: ptrdiff_t (unsigned version): 1234567012345670123456
}

void do_x_test(bool is_cuda,
               bool is_qualcomm_opencl) { // %x, %X unsigned integer,
                                          // hexadecimal representation
  // Some reference values
  constexpr unsigned char CHAR_VALUE = 0x12;
  constexpr unsigned short SHORT_VALUE = 0x1234;
  constexpr unsigned int INT_VALUE = 0x12345678;
  constexpr unsigned long LONG_VALUE = INT_VALUE;
  constexpr unsigned long long LONG_LONG_VALUE = 0x123456789ABCDEF0;

  unsigned char hhx = CHAR_VALUE;
  unsigned short hx = SHORT_VALUE;
  unsigned int x = INT_VALUE;
  unsigned long lx = LONG_VALUE;
  unsigned long long llx = LONG_LONG_VALUE;
  uintmax_t jx = LONG_LONG_VALUE;
  size_t zx = LONG_LONG_VALUE;
  ptrdiff_t tx = LONG_LONG_VALUE;

  FORMAT_STRING(fmt_x_default) = "\tunsigned char: %hhx\n"
                                 "\tunsigned short: %hx\n"
                                 "\tunsigned int: %x\n"
                                 "\tunsigned long: %lx\n"
                                 "\tunsigned long long: %llx\n"
                                 "\tuintmax_t: %jx\n"
                                 "\tsize_t: %zx\n"
                                 "\tptrdiff_t: %tx\n";
  FORMAT_STRING(fmt_x_cuda) = "\tunsigned char: %x\n"
                              "\tunsigned short: %x\n"
                              "\tunsigned int: %x\n"
                              "\tunsigned long: %lx\n"
                              "\tunsigned long long: %llx\n"
                              "\tuintmax_t: %llx\n"
                              "\tsize_t: %llx\n"
                              "\tptrdiff_t: %llx\n";
  FORMAT_STRING(fmt_x_opencl) = "\tunsigned char: %hhx\n"
                                "\tunsigned short: %hx\n"
                                "\tunsigned int: %x\n"
                                "\tunsigned long: %lx\n"
                                "\tunsigned long long: %lx\n"
                                "\tuintmax_t: %lx\n"
                                "\tsize_t: %lx\n"
                                "\tptrdiff_t: %lx\n";
  FORMAT_STRING(fmt_X_default) = "\tunsigned char: %hhX\n"
                                 "\tunsigned short: %hX\n"
                                 "\tunsigned int: %X\n"
                                 "\tunsigned long: %lX\n"
                                 "\tunsigned long long: %llX\n"
                                 "\tuintmax_t: %jX\n"
                                 "\tsize_t: %zX\n"
                                 "\tptrdiff_t: %tX\n";
  FORMAT_STRING(fmt_X_cuda) = "\tunsigned char: %X\n"
                              "\tunsigned short: %X\n"
                              "\tunsigned int: %X\n"
                              "\tunsigned long: %lX\n"
                              "\tunsigned long long: %llX\n"
                              "\tuintmax_t: %llX\n"
                              "\tsize_t: %llX\n"
                              "\tptrdiff_t: %llX\n";
  FORMAT_STRING(fmt_X_opencl) = "\tunsigned char: %hhX\n"
                                "\tunsigned short: %hX\n"
                                "\tunsigned int: %X\n"
                                "\tunsigned long: %lX\n"
                                "\tunsigned long long: %lX\n"
                                "\tuintmax_t: %lX\n"
                                "\tsize_t: %lX\n"
                                "\tptrdiff_t: %lX\n";

  ext::oneapi::experimental::printf("Hexadecimal:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_x_cuda, hhx, hx, x, lx, llx, jx, zx,
                                      tx);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_x_opencl, (unsigned)hhx, (unsigned)hx,
                                      x, (unsigned long long)lx, llx, jx, zx,
                                      tx);
  } else {
    ext::oneapi::experimental::printf(fmt_x_default, hhx, hx, x, lx, llx, jx,
                                      zx, tx);
  }
  // CHECK: Hexadecimal:
  // CHECK-NEXT: unsigned char: 12
  // CHECK-NEXT: unsigned short: 1234
  // CHECK-NEXT: unsigned int: 12345678
  // CHECK-NEXT: unsigned long: 12345678
  // CHECK-NEXT: unsigned long long: 123456789abcdef0
  // CHECK-NEXT: uintmax_t: 123456789abcdef0
  // CHECK-NEXT: size_t: 123456789abcdef0
  // CHECK-NEXT: ptrdiff_t: 123456789abcdef0

  ext::oneapi::experimental::printf("Hexadecimal (capital letters):\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_X_cuda, hhx, hx, x, lx, llx, jx, zx,
                                      tx);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_X_opencl, (unsigned)hhx, (unsigned)hx,
                                      x, (unsigned long long)lx, llx, jx, zx,
                                      tx);
  } else {
    ext::oneapi::experimental::printf(fmt_X_default, hhx, hx, x, lx, llx, jx,
                                      zx, tx);
  }
  // CHECK: Hexadecimal (capital letters):
  // CHECK-NEXT: unsigned char: 12
  // CHECK-NEXT: unsigned short: 1234
  // CHECK-NEXT: unsigned int: 12345678
  // CHECK-NEXT: unsigned long: 12345678
  // CHECK-NEXT: unsigned long long: 123456789ABCDEF0
  // CHECK-NEXT: uintmax_t: 123456789ABCDEF0
  // CHECK-NEXT: size_t: 123456789ABCDEF0
  // CHECK-NEXT: ptrdiff_t: 123456789ABCDEF0
}

void do_u_test(
    bool is_cuda,
    bool is_qualcomm_opencl) { // %u unsigned integer, decimal representation
  // Some reference values
  constexpr char CHAR_VALUE = 0x7B;     // 123
  constexpr short SHORT_VALUE = 0x3039; // 12345
  constexpr int INT_VALUE = 0x499602D3; // 1234567891
  constexpr long LONG_VALUE = INT_VALUE;
  constexpr long long LONG_LONG_VALUE =
      0x112210F4B2D230A2; // 1234567891011121314

  unsigned char hhu = CHAR_VALUE;
  unsigned short hu = SHORT_VALUE;
  unsigned int u = INT_VALUE;
  unsigned long lu = LONG_VALUE;
  unsigned long long llu = LONG_LONG_VALUE;
  uintmax_t ju = LONG_LONG_VALUE;
  size_t zu = LONG_LONG_VALUE;
  ptrdiff_t tu = LONG_LONG_VALUE;

  FORMAT_STRING(fmt_u_default) = "\tunsigned char: %hhu\n"
                                 "\tunsigned short: %hu\n"
                                 "\tunsigned int: %u\n"
                                 "\tunsigned long: %lu\n"
                                 "\tunsigned long long: %llu\n"
                                 "\tuintmax_t: %ju\n"
                                 "\tsize_t: %zu\n"
                                 "\tptrdiff_t: %tu\n";
  FORMAT_STRING(fmt_u_cuda) = "\tunsigned char: %u\n"
                              "\tunsigned short: %u\n"
                              "\tunsigned int: %u\n"
                              "\tunsigned long: %lu\n"
                              "\tunsigned long long: %llu\n"
                              "\tuintmax_t: %llu\n"
                              "\tsize_t: %llu\n"
                              "\tptrdiff_t: %llu\n";
  FORMAT_STRING(fmt_u_opencl) = "\tunsigned char: %hhu\n"
                                "\tunsigned short: %hu\n"
                                "\tunsigned int: %u\n"
                                "\tunsigned long: %lu\n"
                                "\tunsigned long long: %lu\n"
                                "\tuintmax_t: %lu\n"
                                "\tsize_t: %lu\n"
                                "\tptrdiff_t: %lu\n";

  ext::oneapi::experimental::printf("Unsigned decimal:\n");
  if (is_cuda) {
    ext::oneapi::experimental::printf(fmt_u_cuda, hhu, hu, u, lu, llu, ju, zu,
                                      tu);
  } else if (is_qualcomm_opencl) {
    ext::oneapi::experimental::printf(fmt_u_opencl, (unsigned)hhu, (unsigned)hu,
                                      u, (unsigned long long)lu, llu, ju, zu,
                                      tu);
  } else {
    ext::oneapi::experimental::printf(fmt_u_default, hhu, hu, u, lu, llu, ju,
                                      zu, tu);
  }
  // CHECK: Unsigned decimal:
  // CHECK-NEXT: unsigned char: 123
  // CHECK-NEXT: unsigned short: 12345
  // CHECK-NEXT: unsigned int: 1234567891
  // CHECK-NEXT: unsigned long: 1234567891
  // CHECK-NEXT: unsigned long long: 1234567891011121314
  // CHECK-NEXT: uintmax_t: 1234567891011121314
  // CHECK-NEXT: size_t: 1234567891011121314
  // CHECK-NEXT: ptrdiff_t: 1234567891011121314
}

class IntTest;

int main() {
  queue q;

  // CUDA device-side printf does not support the hh, h, j, z, and t length
  // modifiers. When running on the CUDA backend, this test uses
  // %d/%i/%o/%x/%X/%u for char/short types (automatically promoted to int by
  // varargs) and %lld/%lli/%llo/%llx/%llX/%llu for intmax_t/size_t/ptrdiff_t
  // types. See:
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#formatted-output
  const bool is_cuda = (q.get_backend() == backend::ext_oneapi_cuda);

  // OpenCL printf follows OpenCL C rules: operands of conversions without a
  // length modifier or with hh/h must be 32-bit integers, 'l' requires a 64-bit
  // operand, the ll and j modifiers are undefined and z and t are only defined
  // from OpenCL 3.1. Some OpenCL implementations (currently Qualcomm's) enforce
  // this, so for them the test passes char/short types as int and uses
  // %ld/%li/%lo/%lx/%lX/%lu with 64-bit operands for long, long long, intmax_t,
  // size_t and ptrdiff_t types. See the OpenCL SPIR-V environment spec, 2.11.
  constexpr uint32_t qualcomm_vendor_id = 0x5143;
  const bool is_qualcomm_opencl =
      (q.get_backend() == backend::opencl &&
       q.get_device().get_info<info::device::vendor_id>() ==
           qualcomm_vendor_id);

  q.submit([&](handler &cgh) {
    cgh.single_task<IntTest>([=]() {
      do_d_i_test(is_cuda, is_qualcomm_opencl);
      do_o_test(is_cuda, is_qualcomm_opencl);
      do_x_test(is_cuda, is_qualcomm_opencl);
      do_u_test(is_cuda, is_qualcomm_opencl);
    });
  });
  q.wait();

  return 0;
}
