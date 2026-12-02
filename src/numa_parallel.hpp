/**
 * \file numa_parallel.hpp
 * \brief The parallel loop over the planes of a lot, shared by the plane-lot and spectron pipelines.
 */
#pragma once
#include <cstddef>
#include <functional>

namespace breifast
{

/**
 * \brief Calls `process_range(begin, end)` over sub-ranges of `[0, n_items)`, in parallel, one TBB arena per NUMA node.
 *
 * Each arena is pinned to its node and gets a fixed contiguous share of the items, in proportion to its concurrency.
 * The ranges never overlap and together cover `[0, n_items)`. An exception thrown by `process_range` cancels the
 * ranges not started yet and is rethrown once every arena has stopped.
 *
 * \param n_items        number of items
 * \param num_threads    total number of threads; `<= 0` uses every core
 * \param process_range  called concurrently from the worker threads with each `[begin, end)`
 */
void numa_parallel_for(size_t n_items, int num_threads, const std::function<void(size_t, size_t)> &process_range);

} // namespace breifast
