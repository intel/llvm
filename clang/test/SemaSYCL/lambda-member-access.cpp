// RUN: %clang_cc1 -fsycl-is-device -std=c++17 -verify %s
// RUN: %clang_cc1 -fsycl-is-host -std=c++17 -verify %s

// For SYCL compilations, user specified names are saved for lambda captures.
// Accessing a capture by name must not reveal that the field exists via a
// 'private member' diagnostic. Other private members of the lambda class (e.g.
// the static invoker) are not SYCL specific and get the regular access error.

void capture_field() {
  int x = 0;
  auto L = [x] { return x; };
  (void)L.x; // expected-error {{invalid attempt to access member of lambda}}
}

auto e = [](int x) { return x; }; // #lambda

int static_invoker(int n) {
  return decltype(e)::__invoke(n); // expected-error {{'__invoke' is a private member of '(lambda at}}
                                   // expected-note@#lambda {{implicitly declared private here}}
}
