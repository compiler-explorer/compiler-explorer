// Add new... > Benchmark runs this and charts the results.
#include <benchmark/benchmark.h>

#include <algorithm>
#include <numeric>
#include <vector>

static void Accumulate(benchmark::State& state) {
  std::vector<int> v(state.range(0), 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(std::accumulate(v.begin(), v.end(), 0));
  }
}
BENCHMARK(Accumulate)->Range(8, 8 << 10);

static void MaxElement(benchmark::State& state) {
  std::vector<int> v(state.range(0), 1);
  for (auto _ : state) {
    benchmark::DoNotOptimize(*std::max_element(v.begin(), v.end()));
  }
}
BENCHMARK(MaxElement)->Range(8, 8 << 10);

BENCHMARK_MAIN();
