#include <atomic>
#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "numa_parallel.hpp"

using breifast::numa_parallel_for;

TEST_CASE("numa_parallel_for processes every item once for any thread count", "[numa_parallel_for]")
{
  constexpr size_t n_items = 1000;
  // 1 thread leaves every NUMA node but one without a thread on a machine with several nodes
  for (const int num_threads : {1, 2, 3, 0})
  {
    std::vector<std::atomic<int>> hits(n_items);
    numa_parallel_for(n_items, num_threads,
                      [&](size_t begin, size_t end)
                      {
                        for (size_t i = begin; i < end; ++i)
                        {
                          ++hits[i];
                        }
                      });
    INFO("num_threads=" << num_threads);
    size_t once = 0;
    for (const auto &hit : hits)
    {
      if (hit == 1)
      {
        ++once;
      }
    }
    CHECK(once == n_items);
  }
}

TEST_CASE("numa_parallel_for never calls process_range without items", "[numa_parallel_for]")
{
  int calls = 0;
  numa_parallel_for(0, 0, [&](size_t, size_t) { ++calls; });
  CHECK(calls == 0);
}
