// Header-only timing harness for sycl/test-e2e/PerformanceTests/RunTime.
// See ../README.md.
//
//   perf::measure("my op", [&] { op(); });                 // ms, 10 samples
//   perf::measure("slow op", [&] { op(); }, perf::Opts().reps(4));
//   perf::measure("fast op", [&] { op(); }, perf::Opts().unit(perf::Unit::ns));
//
// Each call prints one line:
//   PERF_RESULT {"name":"my op","unit":"ms","value":<median>,
//                "stddev":<s>,"min":<m>,"reps":<n>}

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace perf {

enum class Unit { s, ms, us, ns };

struct Opts {
  Opts &warmup(int N) { return Warmup = N, *this; } // untimed runs, >= 1
  Opts &reps(int N) { return Reps = N, *this; }     // timed samples
  Opts &unit(Unit U) { return U_ = U, *this; }

  int Warmup = 1;
  int Reps = 10;
  Unit U_ = Unit::ms;
};

namespace detail {
inline const char *unit_name(Unit U) {
  const char *Names[] = {"s", "ms", "us", "ns"};
  return Names[static_cast<int>(U)];
}
inline double per_second(Unit U) {
  const double Scale[] = {1, 1e3, 1e6, 1e9};
  return Scale[static_cast<int>(U)];
}
template <class F> double run_batch(F &Fn, long long K) {
  auto Start = std::chrono::steady_clock::now();
  for (long long I = 0; I < K; ++I)
    Fn();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - Start)
      .count();
}
inline double median_sorted(const std::vector<double> &V) {
  size_t N = V.size();
  return N % 2 ? V[N / 2] : (V[N / 2 - 1] + V[N / 2]) / 2;
}
} // namespace detail

// Times Fn and prints one PERF_RESULT line. Fn is called many times, so it
// must be repeatable; do setup and verification outside it. Name must not
// contain '"' or '\'.
template <class F>
void measure(const std::string &Name, F &&Fn, Opts O = Opts()) {
  // Calibration (counts as the first warm-up): grow the batch size K until one
  // batch takes >= 1 ms, so that very short operations are measurable.
  constexpr double MinSampleTime = 1e-3;
  constexpr long long MaxBatch = 10000000;
  long long K = 1;
  for (double T;
       (T = detail::run_batch(Fn, K)) < MinSampleTime && K < MaxBatch;)
    K = std::min(MaxBatch, std::max(2 * K, static_cast<long long>(std::ceil(
                                               K * MinSampleTime / T))));
  for (int I = 1; I < O.Warmup; ++I)
    detail::run_batch(Fn, K);

  std::vector<double> S;
  for (int I = 0; I < std::max(O.Reps, 1); ++I)
    S.push_back(detail::run_batch(Fn, K) * detail::per_second(O.U_) / K);
  std::sort(S.begin(), S.end());

  double Mean = 0, Var = 0;
  for (double X : S)
    Mean += X / S.size();
  for (double X : S)
    Var += (X - Mean) * (X - Mean);
  double Stddev = S.size() > 1 ? std::sqrt(Var / (S.size() - 1)) : 0;

  std::printf("PERF_RESULT {\"name\":\"%s\",\"unit\":\"%s\",\"value\":%.9g,"
              "\"stddev\":%.9g,\"min\":%.9g,\"reps\":%zu}\n",
              Name.c_str(), detail::unit_name(O.U_), detail::median_sorted(S),
              Stddev, S.front(), S.size());
  std::fflush(stdout);
}

} // namespace perf
