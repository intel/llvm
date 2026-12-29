// UNSUPPORTED: native_cpu
// UNSUPPORTED-TRACKER: https://github.com/intel/llvm/issues/24200
// RUN: %{build} -O3 -o %t.out
// RUN: %{run} %t.out

// One parallel_for with a sycl::reduction per test, timed until wait()
// returns. Instead of every type and operator, one representative of each
// group that takes its own code path in sycl/reduction.hpp: how the work-group
// reduction is done (natively, natively after promotion to int, or with
// sub-group shuffles), whether partial results are combined with atomics, and
// the element size. The sizes are on both sides of the thresholds of the
// launch heuristics. A few representatives also update a user variable instead
// of initializing it, write to a buffer or a span, or queue several
// reductions before one wait. Inputs use all bits of the type where the
// result stays exact (some devices compress low-entropy data, which hides the
// cost of memory-bound reductions); every result is checked on the host.

#include "../perf_harness.hpp"

#include <sycl/accessor.hpp>
#include <sycl/buffer.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/half_type.hpp>
#include <sycl/reduction.hpp>
#include <sycl/usm.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

// A user-defined operator, which has no native work-group reduction.
struct UserPlus {
  template <typename T> T operator()(const T &A, const T &B) const {
    return A + B;
  }
};

template <typename T, typename Op>
constexpr bool IsAdd =
    std::is_same_v<Op, sycl::plus<T>> || std::is_same_v<Op, UserPlus>;
template <typename T, typename Op>
constexpr bool IsMul = std::is_same_v<Op, sycl::multiplies<T>>;

inline uint64_t mix(uint64_t X) { // splitmix64
  X += 0x9E3779B97F4A7C15ull;
  X = (X ^ (X >> 30)) * 0xBF58476D1CE4E5B9ull;
  X = (X ^ (X >> 27)) * 0x94D049BB133111EBull;
  return X ^ (X >> 31);
}

// Inputs with an exact result: integers use all their bits (unsigned sums and
// products wrap around), floating-point sums use integers small enough for
// every partial sum of N elements to be exact, products use +-1, min and max
// use any value.
template <typename T, typename Op> T input(size_t I, size_t N) {
  uint64_t H = mix(I);
  if constexpr (std::is_integral_v<T>) {
    return IsMul<T, Op> ? T(H | 1) : T(H);
  } else if constexpr (IsAdd<T, Op>) {
    return T(H % ((uint64_t{1} << std::numeric_limits<T>::digits) / N + 1));
  } else if constexpr (IsMul<T, Op>) {
    return (H >> 63) ? T(-1) : T(1);
  } else {
    return T(static_cast<int16_t>(H));
  }
}

// Host reference; integer sums and products are computed unsigned to wrap.
template <typename T, typename Op> T combine(T A, T B) {
  if constexpr (std::is_integral_v<T> && (IsAdd<T, Op> || IsMul<T, Op>)) {
    using U =
        std::conditional_t<(sizeof(T) < 4), uint32_t, std::make_unsigned_t<T>>;
    return static_cast<T>(IsMul<T, Op> ? U(A) * U(B) : U(A) + U(B));
  } else {
    return Op{}(A, B);
  }
}

// Element E of a span reduction gets the input plus E.
template <typename T> T elem(T V, size_t E) { return E ? T(V + T(E)) : V; }

template <typename T> struct Input {
  Input(sycl::queue &Q, size_t N, T (*Gen)(size_t, size_t))
      : Q(Q), Host(new T[N]), Dev(sycl::malloc_device<T>(N, Q)) {
    for (size_t I = 0; I < N; ++I)
      Host[I] = Gen(I, N);
    Q.copy(Host.get(), Dev, N).wait();
  }
  ~Input() { sycl::free(Dev, Q); }
  sycl::queue &Q;
  std::unique_ptr<T[]> Host;
  T *Dev;
};

template <typename T, typename Op> T identity() {
  if constexpr (sycl::has_known_identity_v<Op, T>)
    return sycl::known_identity_v<Op, T>;
  else
    return T(0);
}

// Update: combine with the value in the output instead of overwriting it.
template <bool Update, typename T, typename Op, typename... Dst>
auto makeReduction(Dst &&...D) {
  sycl::property::reduction::initialize_to_identity Init;
  if constexpr (sycl::has_known_identity_v<Op, T>) {
    if constexpr (Update)
      return sycl::reduction(D..., Op{});
    else
      return sycl::reduction(D..., Op{}, Init);
  } else {
    if constexpr (Update)
      return sycl::reduction(D..., T(0), Op{});
    else
      return sycl::reduction(D..., T(0), Op{}, Init);
  }
}

template <size_t Elems, typename Red, typename T>
void combineAll(Red &Sum, T V) {
  if constexpr (Elems == 1) {
    Sum.combine(V);
  } else {
    for (size_t E = 0; E < Elems; ++E)
      Sum[E].combine(elem(V, E));
  }
}

// Target is a queue or a handler.
template <size_t Elems, typename Target, typename Red, typename T>
decltype(auto) launch(Target &Tgt, Red Reduction, const T *In, size_t N,
                      bool NdRange) {
  if (NdRange) {
    constexpr size_t WG = 256;
    return Tgt.parallel_for(sycl::nd_range<1>{(N + WG - 1) / WG * WG, WG},
                            Reduction, [=](sycl::nd_item<1> It, auto &Sum) {
                              size_t I = It.get_global_id(0);
                              if (I < N)
                                combineAll<Elems>(Sum, In[I]);
                            });
  }
  return Tgt.parallel_for(
      sycl::range<1>{N}, Reduction,
      [=](sycl::id<1> I, auto &Sum) { combineAll<Elems>(Sum, In[I]); });
}

template <typename T, typename Op>
T hostReduce(const Input<T> &In, size_t N, T Start, size_t E = 0) {
  for (size_t I = 0; I < N; ++I)
    Start = combine<T, Op>(Start, elem(In.Host[I], E));
  return Start;
}

std::string label(const char *Tag, bool NdRange, const std::string &Name,
                  size_t N) {
  return (NdRange ? "nd_range " : "range ") + std::string(Tag) + Name +
         ", N=" + std::to_string(N);
}

using Sizes = std::initializer_list<size_t>;

// Batch reductions, each into its own output, are queued before one wait.
template <typename T, typename Op, bool Update = false, size_t Elems = 1>
bool test(sycl::queue &Q, const char *Name, Sizes RangeN, Sizes NdN,
          const char *Tag = "", int Batch = 1) {
  bool OK = true;
  for (bool NdRange : {false, true}) {
    for (size_t N : NdRange ? NdN : RangeN) {
      Input<T> In(Q, N, input<T, Op>);
      const T Start = Update ? T(7) : identity<T, Op>();
      T Want[Elems];
      for (size_t E = 0; E < Elems; ++E)
        Want[E] = hostReduce<T, Op>(In, N, Start, E);

      const size_t NOut = Batch * Elems;
      T *Out = sycl::malloc_device<T>(NOut, Q);
      std::unique_ptr<T[]> Got(new T[NOut]);
      std::string Label = label(Tag, NdRange, Name, N);
      auto Run = [&] {
        sycl::event E;
        for (int K = 0; K < Batch; ++K) {
          T *O = Out + K * Elems;
          if constexpr (Elems == 1)
            E = launch<Elems>(Q, makeReduction<Update, T, Op>(O), In.Dev, N,
                              NdRange);
          else
            E = launch<Elems>(
                Q, makeReduction<Update, T, Op>(sycl::span<T, Elems>(O, Elems)),
                In.Dev, N, NdRange);
        }
        if (Batch > 1)
          Q.wait();
        else
          E.wait();
      };
      auto Check = [&] {
        Q.copy(Out, Got.get(), NOut).wait();
        for (size_t I = 0; I < NOut; ++I)
          if (!(Got[I] == Want[I % Elems])) {
            std::cerr << "FAIL: " << Label << "\n";
            return false;
          }
        return true;
      };

      std::fill_n(Got.get(), NOut, Start);
      Q.copy(Got.get(), Out, NOut).wait();
      Run();
      OK &= Check();
      perf::measure(Label, Run, perf::Opts().unit(perf::Unit::us));
      // An update accumulates over the repetitions; the others are checked
      // again.
      if (!Update)
        OK &= Check();
      sycl::free(Out, Q);
    }
  }
  return OK;
}

// Output in a buffer, which has its own code paths in the runtime.
template <bool Update> bool testBuffer(sycl::queue &Q, Sizes Ns) {
  using T = unsigned;
  using Op = sycl::plus<T>;
  bool OK = true;
  for (bool NdRange : {false, true}) {
    for (size_t N : Ns) {
      Input<T> In(Q, N, input<T, Op>);
      const T Start = Update ? 7 : 0;
      const T Want = hostReduce<T, Op>(In, N, Start);
      sycl::buffer<T, 1> Buf{sycl::range<1>{1}};
      auto Run = [&] {
        Q.submit([&](sycl::handler &H) {
           launch<1>(H, makeReduction<Update, T, Op>(Buf, H), In.Dev, N,
                     NdRange);
         }).wait();
      };
      auto Check = [&] {
        bool Same = sycl::host_accessor{Buf}[0] == Want;
        if (!Same)
          std::cerr << "FAIL: buffer N=" << N << "\n";
        return Same;
      };

      sycl::host_accessor{Buf}[0] = Start;
      Run();
      OK &= Check();
      perf::measure(label(Update ? "buffer update " : "buffer ", NdRange,
                          "plus unsigned int", N),
                    Run, perf::Opts().unit(perf::Unit::us));
      if (!Update)
        OK &= Check();
    }
  }
  return OK;
}

// One work-group, the most items for one work-group, just above it, 256 and
// 257 work-groups of 256 for nd_range, a ragged size, either side of 1M items,
// and a bandwidth-bound size.
constexpr Sizes RangeSizes = {1,      1024,    8192,          8193,   65536,
                              100003, 1 << 20, (1 << 20) + 1, 1 << 24};
constexpr Sizes NdSizes = {1, 8192, 65536, 65792, 1 << 20, 1 << 24};

int main() {
  sycl::queue Q{sycl::property::queue::in_order{}};
  sycl::queue QOutOfOrder;
  sycl::device D = Q.get_device();
  bool OK = true;

  // Promoted to int for the work-group reduction, no atomics.
  OK &= test<char, sycl::plus<char>>(Q, "plus char", RangeSizes, NdSizes);
  OK &= test<short, sycl::plus<short>>(Q, "plus short", RangeSizes, NdSizes);
  // Native work-group reduction, atomics.
  OK &= test<unsigned, sycl::plus<unsigned>>(Q, "plus unsigned int", RangeSizes,
                                             NdSizes);
  OK &= test<float, sycl::plus<float>>(Q, "plus float", RangeSizes, NdSizes);
  OK &= test<unsigned long long, sycl::plus<unsigned long long>>(
      Q, "plus unsigned long long", RangeSizes, NdSizes);
  // The same, with operators that are not the most common ones.
  OK &= test<int, sycl::bit_xor<int>>(Q, "bit_xor int", RangeSizes, NdSizes);
  OK &= test<long long, sycl::bit_or<long long>>(Q, "bit_or long long",
                                                 RangeSizes, NdSizes);
  // Native work-group reduction, no atomics.
  OK &= test<unsigned, sycl::multiplies<unsigned>>(Q, "mul unsigned int",
                                                   RangeSizes, NdSizes);
  if (D.has(sycl::aspect::fp16))
    OK &= test<sycl::half, sycl::minimum<sycl::half>>(Q, "min sycl::half",
                                                      RangeSizes, NdSizes);
  // Sub-group shuffles for the work-group reduction, no atomics.
  OK &= test<unsigned long long, sycl::multiplies<unsigned long long>>(
      Q, "mul unsigned long long", RangeSizes, NdSizes);
  OK &= test<unsigned, UserPlus>(Q, "user_plus unsigned int", RangeSizes,
                                 NdSizes);
  if (D.has(sycl::aspect::fp64)) {
    OK &=
        test<double, sycl::plus<double>>(Q, "plus double", RangeSizes, NdSizes);
    OK &= test<double, sycl::multiplies<double>>(Q, "mul double", RangeSizes,
                                                 NdSizes);
  }

  // Updating the user's variable: atomics, promoted and shuffles.
  const Sizes UpdateRange = {1, 8192, 65536, 1 << 20};
  const Sizes UpdateNd = {1, 65536, 65792, 1 << 20};
  OK &= test<unsigned, sycl::plus<unsigned>, true>(
      Q, "plus unsigned int", UpdateRange, UpdateNd, "update ");
  OK &= test<short, sycl::plus<short>, true>(Q, "plus short", UpdateRange,
                                             UpdateNd, "update ");
  OK &= test<unsigned long long, sycl::plus<unsigned long long>, true>(
      Q, "plus unsigned long long", UpdateRange, UpdateNd, "update ");
  OK &= test<unsigned, UserPlus, true>(Q, "user_plus unsigned int", UpdateRange,
                                       UpdateNd, "update ");

  const Sizes Few = {1, 65536, 1 << 20};
  OK &= testBuffer<false>(Q, Few);
  OK &= testBuffer<true>(Q, Few);
  OK &= test<unsigned, sycl::plus<unsigned>, false, 4>(
      Q, "plus unsigned int", {8192, 1 << 20}, {8192, 1 << 20}, "span4 ");

  // 16 reductions queued before one wait, with and without ordering between
  // them.
  const Sizes Queued = {1024, 65536, 1 << 20};
  for (sycl::queue *QQ : {&Q, &QOutOfOrder}) {
    const char *Tag = QQ == &Q ? "pipelined16 " : "ooo16 ";
    OK &= test<unsigned, sycl::plus<unsigned>>(*QQ, "plus unsigned int", Queued,
                                               Queued, Tag, 16);
    OK &= test<short, sycl::plus<short>>(*QQ, "plus short", Queued, Queued, Tag,
                                         16);
  }
  return OK ? 0 : 1;
}
