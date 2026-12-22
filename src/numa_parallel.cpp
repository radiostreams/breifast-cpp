#include "numa_parallel.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

#include <oneapi/tbb/info.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>

#include "itt_compat.hpp"

namespace breifast
{

void numa_parallel_for(size_t n_items, int num_threads, const std::function<void(size_t, size_t)> &process_range)
{
  if (n_items == 0)
  {
    return;
  }
  // One task_arena per NUMA node, each pinned to it, so a thread's scratch buffers land on the same
  // socket as the thread (first-touch). Needs libtbbbind, which needs hwloc at TBB build time; without
  // it numa_nodes() returns a single sentinel node and every arena below is silently unconstrained.
  auto numa_nodes = tbb::info::numa_nodes();

  std::vector<int> node_concurrency(numa_nodes.size());
  int total_natural = 0;
  for (size_t i = 0; i < numa_nodes.size(); ++i)
  {
    node_concurrency[i] = tbb::info::default_concurrency(numa_nodes[i]);
    total_natural += node_concurrency[i];
  }

  // Split num_threads across nodes in proportion to their natural concurrency (largest remainder).
  std::vector<int> arena_concurrency = node_concurrency;
  if (num_threads > 0 && num_threads < total_natural)
  {
    int assigned = 0;
    std::vector<double> remainders(numa_nodes.size());
    for (size_t i = 0; i < numa_nodes.size(); ++i)
    {
      const double share = static_cast<double>(num_threads) * node_concurrency[i] / total_natural;
      arena_concurrency[i] = static_cast<int>(share);
      remainders[i] = share - arena_concurrency[i];
      assigned += arena_concurrency[i];
    }
    std::vector<size_t> order(numa_nodes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return remainders[a] > remainders[b]; });
    for (int i = 0; i < num_threads - assigned; ++i)
    {
      arena_concurrency[order[i]]++;
    }
  }

  // a node left without a thread gets no arena and no items
  size_t n_active = 0;
  for (size_t i = 0; i < numa_nodes.size(); ++i)
  {
    if (arena_concurrency[i] > 0)
    {
      numa_nodes[n_active] = numa_nodes[i];
      arena_concurrency[n_active] = arena_concurrency[i];
      ++n_active;
    }
  }
  numa_nodes.resize(n_active);
  arena_concurrency.resize(n_active);

  std::vector<tbb::task_arena> arenas;
  arenas.reserve(numa_nodes.size());
  for (size_t i = 0; i < numa_nodes.size(); ++i)
  {
    arenas.emplace_back(
        tbb::task_arena::constraints{}.set_numa_id(numa_nodes[i]).set_max_concurrency(arena_concurrency[i]));
  }

  const int total_concurrency = std::accumulate(arena_concurrency.begin(), arena_concurrency.end(), 0);

  // Fixed contiguous item range per node. Arenas are separate scheduling domains, so this split is
  // also the load-balancing boundary: a node that finishes early cannot steal from a slower one.
  std::vector<size_t> item_offsets(numa_nodes.size() + 1, 0);
  size_t assigned_items = 0;
  for (size_t i = 0; i < numa_nodes.size(); ++i)
  {
    const size_t count =
        (i + 1 == numa_nodes.size()) ? n_items - assigned_items : n_items * arena_concurrency[i] / total_concurrency;
    item_offsets[i + 1] = item_offsets[i] + count;
    assigned_items += count;
  }

  const auto process_tbb_range = [&](const tbb::blocked_range<size_t> &range)
  { process_range(range.begin(), range.end()); };
  const auto run_slice = [&](size_t node)
  {
    arenas[node].execute(
        [&]()
        {
          tbb::parallel_for(tbb::blocked_range<size_t>(item_offsets[node], item_offsets[node + 1]), process_tbb_range);
        });
  };

  const IttScope itt_scope;
  // A plane that throws cancels the planes not started yet, and wait() rethrows its exception once every slice has
  // stopped. The calling thread runs queued slices while it waits instead of sitting idle.
  tbb::task_group task_group;
  for (size_t node = 0; node < arenas.size(); ++node)
  {
    task_group.run([&, node]() { run_slice(node); });
  }
  task_group.wait();
}

} // namespace breifast
