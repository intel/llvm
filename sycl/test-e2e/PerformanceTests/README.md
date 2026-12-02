# SYCL performance tests

The tests in this directory measure the run time (`RunTime/`) or the compile
time (`CompileTime/`) of SYCL features. They are ordinary E2E tests that lit
runs only when asked to (`lit.local.cfg` requires `enable-perf-tests`):

```
llvm-lit --param enable-perf-tests=True --param sycl_devices="level_zero:gpu" \
  <e2e build dir>/PerformanceTests
```

Every measurement is printed as one line (`-a` shows them under lit):

```
PERF_RESULT {"name":"<name>","unit":"<s|ms|us|ns>","value":<median>,"stddev":<s>,"min":<m>,"reps":<n>}
```

The nightly benchmark job also runs these tests and plots every `PERF_RESULT`
on the [performance dashboard](https://intel.github.io/llvm/benchmarks) (see
`devops/scripts/benchmarks/README.md`). The `name` identifies a result's
history there, so keep names stable.

## Runtime tests: `perf_harness.hpp`

Wrap the code to time in `perf::measure(name, fn[, opts])`; everything else
in the test stays as it is. `fn` is called repeatedly, so keep setup and
verification outside it.

```c++
#include "../perf_harness.hpp"

int main() {
  sycl::queue Q;                                           // setup, not timed
  perf::measure("single_task + wait", [&] { Q.single_task([] {}).wait(); });
  perf::measure("slow op", [&] { slow(); }, perf::Opts().reps(4));
  perf::measure("fast op", [&] { fast(); }, perf::Opts().unit(perf::Unit::ns));
}
```

`measure` first calibrates a batch size so that one sample takes at least
1 ms (this doubles as the warm-up), then takes `reps` timed samples and
prints their median, sample standard deviation and minimum.

| `perf::Opts` setter | Default | Meaning |
|---|---|---|
| `.reps(N)` | 10 | Timed samples. Use a small value for slow operations. |
| `.unit(perf::Unit::u)` | `ms` | `s`, `ms`, `us` or `ns`. |

If one source is built with several flags, pass a label on the `%{run}` line
and append it to the name (see `RunTime/parallel_for_range_roundup.cpp`).

## Compile-time tests: `perf_compile.py`

Prefix the compile command on the RUN line with the script:

```
// RUN: %{perf_compile} --benchmark-name "my_header.hpp, full build" -- %{build} -o %t.out
```

It runs the command `--warmup` (default 1) + `--reps` (default 10) times and
prints one `PERF_RESULT` line with the wall time in seconds. A failing compile
fails the test.
