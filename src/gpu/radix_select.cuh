#pragma once
#include <algorithm>
#include <cstdint>

#include <cub/block/block_scan.cuh>
#include <cuda/std/functional>

#include "common/check.hpp"
#include "gpu_device_utils.cuh"
#include "gpu_kernels.hpp"
#include "radix_keys.cuh"

namespace breifast::gpu
{
/**
 * \brief Blocks of a radix select pass at most: a few waves on any current GPU.
 */
inline constexpr unsigned int select_max_blocks = 1024;

/**
 * \brief The median's radix select: three digits of 11, 11 and 10 bits, most significant first.
 */
inline constexpr uint32_t select_bins = 2048;
inline constexpr std::int32_t select_shifts[] = {21, 10, 0};
inline constexpr uint32_t select_masks[] = {0x7FFU, 0x7FFU, 0x3FFU};
inline constexpr uint32_t bins_per_thread = select_bins / block_size; ///< the last block scans 8 bins per thread
static_assert(MedianScratch::histogram_bins == select_bins);

/**
 * \brief The values a radix select pass counts: `load4(i4)` gives four of the first 4 * (n / 4) values, each of them
 *        for one i4 < n / 4 (here values 4 * i4 to 4 * i4 + 3), `operator()(i)` value i; the pass counts them in any
 *        order.
 *
 * This one reads them from memory. A kernel that produces the values folds the first pass in through a source that
 * computes them.
 */
struct RadixValues
{
  const float *values;
  __device__ float4 load4(const size_t i4) const
  {
    return reinterpret_cast<const float4 *>(values)[i4];
  }
  __device__ float operator()(const size_t i) const
  {
    return values[i];
  }
};

/**
 * \brief Run by every thread of the block that finishes a radix select pass last, once every block's counts are in
 * `histogram`.
 *
 * Finds the bin that holds rank n/2 of the `n` keys and records it in `state` (below, prefix, coverage) for the next
 * pass; after the last pass (shift 0), writes the median times `scale` to `out_median`, NaN when `n` is 0. `below`,
 * `prefix` and `coverage` are the state the pass started from. Clears the histogram and `done` for the next pass.
 *
 * \param histogram   [in,out] counts of the current digit of the keys that match the prefix; cleared
 * \param n           number of keys that are not NaN (all of them when NaNs are not skipped)
 * \param shift       bit position of the current digit
 * \param mask        mask of the current digit, applied after the shift
 * \param abs_mode    whether the keys are abs_key()s (else signed_key()s)
 * \param below       count of the keys ordered before the prefix, at the start of the pass
 * \param prefix      digits of the selected key found before this pass
 * \param coverage    bits of `prefix` that are known before this pass
 * \param state       [in,out] below, prefix, coverage: the state for the next pass
 * \param lower_max   largest key below the 22-bit prefix, when tracked (last pass, even `n`)
 * \param done        [out] blocks finished with the pass; reset to 0
 * \param scale       factor applied to the median
 * \param out_median  [out] the median times `scale`, written after the last pass
 */
__device__ inline void finish_radix_pass(uint32_t *histogram, const size_t n, const std::int32_t shift,
                                         const uint32_t mask, const bool abs_mode, const uint32_t below,
                                         const uint32_t prefix, const uint32_t coverage, uint32_t *state,
                                         const uint32_t *lower_max, uint32_t *done, const float scale,
                                         float *out_median)
{
  // Thread t owns bins [8t, 8t + 8).
  uint32_t counts[bins_per_thread];
  uint32_t thread_total = 0;
  for (uint32_t j = 0; j < bins_per_thread; ++j)
  {
    counts[j] = __ldcg(&histogram[threadIdx.x * bins_per_thread + j]);
    thread_total += counts[j];
  }
  using BlockScan = cub::BlockScan<uint32_t, block_size>;
  __shared__ typename BlockScan::TempStorage scan_storage;
  __shared__ uint32_t selected_bin;
  uint32_t before = 0;
  BlockScan(scan_storage).ExclusiveSum(thread_total, before);
  const size_t rank = n / 2;
  size_t first = size_t{below} + before;
  for (uint32_t j = 0; j < bins_per_thread; ++j)
  {
    if (counts[j] != 0 && first <= rank && rank < first + counts[j])
    {
      const uint32_t bin = threadIdx.x * bins_per_thread + j;
      selected_bin = bin;
      state[0] = static_cast<uint32_t>(first);
      state[1] = prefix | (bin << shift);
      state[2] = coverage | (mask << shift);
    }
    first += counts[j];
  }
  __syncthreads();

  if (shift == 0)
  {
    // Rank n/2 - 1 when it is not a repeat: the highest non-empty bin below the selected one, else the largest key
    // below the 22-bit prefix.
    uint32_t thread_lower = 0;
    for (uint32_t j = 0; j < bins_per_thread; ++j)
    {
      const uint32_t bin = threadIdx.x * bins_per_thread + j;
      if (counts[j] != 0 && bin < selected_bin)
      {
        thread_lower = bin + 1;
      }
    }
    const uint32_t lower_bin = block_reduce(thread_lower, UintMax{});
    if (threadIdx.x == 0)
    {
      const uint32_t key = prefix | selected_bin;
      const uint32_t lower = lower_bin != 0 ? (prefix | (lower_bin - 1)) : __ldcg(lower_max);
      *out_median =
          n == 0 ? __int_as_float(0x7FC00000) : median_of_keys(n, __ldcg(&state[0]), key, lower, abs_mode) * scale;
    }
  }

  for (uint32_t j = 0; j < bins_per_thread; ++j) // every thread has read its bins: the next pass starts from zero
  {
    histogram[threadIdx.x * bins_per_thread + j] = 0;
  }
  if (threadIdx.x == 0)
  {
    *done = 0;
  }
}

/**
 * \brief Threads an SM can hold on the architecture being compiled.
 *
 * 1536 on sm_86, sm_87, sm_89 and sm_12x (GB10 and the consumer Blackwells), 2048 on the data-centre parts the caps
 * were tuned on (sm_80, sm_90, sm_100). The host pass, which only parses the launch bounds, takes 2048.
 *
 * \return the maximum number of resident threads per SM
 */
constexpr unsigned int max_threads_per_sm()
{
#if defined(__CUDA_ARCH__) &&                                                                                          \
    (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
  return 1536;
#else
  return 2048;
#endif
}

/**
 * \brief Blocks of radix_select_pass_kernel that must fit on an SM for `Source`.
 *
 * Its `min_blocks_per_sm` when it declares one, else 8, what the 32 registers of the plain pass already allow. A source
 * that computes the values can use many registers, and too few warps then leave its loads uncovered. Capped at what
 * the SM holds, so that ptxas does not drop the bound on architectures with fewer threads per SM.
 *
 * \return the minimum number of blocks per SM
 */
template <typename Source> constexpr unsigned int radix_min_blocks()
{
  unsigned int blocks = 8;
  if constexpr (requires { Source::min_blocks_per_sm; })
  {
    blocks = Source::min_blocks_per_sm;
  }
  const unsigned int fitting = max_threads_per_sm() / block_size;
  return blocks < fitting ? blocks : fitting;
}

/**
 * \brief One pass of the radix select over the keys whose resolved high digits equal the prefix.
 *
 * A block counts into a histogram of its own in shared memory, then adds it to the device-wide one once; the grid is
 * capped and strides over the values, so that the merge costs one atomic per bin per block. Scratch:
 * histogram[select_bins], then state = below, prefix, coverage, then lower_max, done (blocks finished with this
 * pass) and the count of NaNs. With `skip_nan`, NaNs are keyed as positive NaNs, so that they sort after every other
 * value, the first pass counts them, and every pass selects rank n_valid / 2 of the n_valid = n - NaNs other keys,
 * as the CPU's nanmedian. The last block to finish picks the digit for the next pass and, after the last pass, writes
 * the median; it clears the histogram and the counter behind it.
 *
 * \param source      the values to count, see RadixValues
 * \param n           number of values
 * \param histogram   [in,out] counts of the current digit of the keys that match the prefix
 * \param shift       bit position of the current digit
 * \param mask        mask of the current digit, applied after the shift
 * \param abs_mode    whether the keys are abs_key()s (else signed_key()s)
 * \param state       [in,out] below, prefix, coverage: the radix select state
 * \param lower_max   [in,out] largest key below the 22-bit prefix, tracked on the last pass for even `n`
 * \param done        [in,out] blocks finished with this pass
 * \param n_nan       [in,out] count of the NaNs, added to by the first pass when `skip_nan`
 * \param skip_nan    whether to leave the NaNs out, as np.nanmedian
 * \param scale       factor applied to the median
 * \param out_median  [out] the median times `scale`, written after the last pass
 */
template <typename Source>
__global__ void __launch_bounds__(block_size, radix_min_blocks<Source>())
    radix_select_pass_kernel(const Source source, size_t n, uint32_t *histogram, std::int32_t shift, uint32_t mask,
                             bool abs_mode, uint32_t *state, uint32_t *lower_max, uint32_t *done, uint32_t *n_nan,
                             bool skip_nan, float scale, float *out_median)
{
  static_assert(select_bins % block_size == 0);
  __shared__ uint32_t local[select_bins];
  for (uint32_t bin = threadIdx.x; bin < select_bins; bin += blockDim.x)
  {
    local[bin] = 0;
  }
  __syncthreads();

  const uint32_t below = state[0];
  const uint32_t prefix = state[1];
  const uint32_t coverage = state[2];
  // The first pass counts the NaNs; the later ones know their count.
  const bool count_nans = skip_nan && shift == select_shifts[0];
  const size_t n_valid = skip_nan && !count_nans ? n - __ldcg(n_nan) : n;
  // Last pass, even count: also the largest key below the 22-bit prefix, for rank n/2 - 1.
  const bool track_lower = shift == 0 && n_valid % 2 == 0;
  uint32_t local_lower = 0;
  uint32_t thread_nans = 0;
  // Four values per load and two loads in flight per iteration: one 4-byte load per thread does not cover the memory
  // latency (the pass stalled on its loads, not on the shared atomics).
  const auto count_value = [&](const float value)
  {
    const bool nan = skip_nan && isnan(value);
    thread_nans += nan ? 1U : 0U;
    const float keyed = nan ? fabsf(value) : value;
    const uint32_t key = abs_mode ? abs_key(keyed) : signed_key(keyed);
    if ((key & coverage) == prefix)
    {
      atomicAdd(&local[(key >> shift) & mask], 1U);
    }
    else if (track_lower && key < prefix)
    {
      local_lower = max(local_lower, key);
    }
  };
  const auto count_values = [&](const float4 v)
  {
    count_value(v.x);
    count_value(v.y);
    count_value(v.z);
    count_value(v.w);
  };

  const size_t n4 = n / 4;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t i = global_index();
  for (; i + stride < n4; i += 2 * stride)
  {
    const float4 a = source.load4(i);
    const float4 b = source.load4(i + stride);
    count_values(a);
    count_values(b);
  }
  if (i < n4)
  {
    count_values(source.load4(i));
  }
  for (size_t idx = 4 * n4 + global_index(); idx < n; idx += stride) // the last n % 4 values
  {
    count_value(source(idx));
  }
  __syncthreads();
  for (uint32_t bin = threadIdx.x; bin < select_bins; bin += blockDim.x)
  {
    if (local[bin] != 0)
    {
      atomicAdd(&histogram[bin], local[bin]);
    }
  }
  if (track_lower)
  {
    const uint32_t block_lower = block_reduce(local_lower, UintMax{});
    if (threadIdx.x == 0 && block_lower != 0)
    {
      atomicMax(lower_max, block_lower);
    }
  }
  if (count_nans)
  {
    const uint32_t block_nans = block_reduce(thread_nans, cuda::std::plus<>{});
    if (threadIdx.x == 0 && block_nans != 0)
    {
      atomicAdd(n_nan, block_nans);
    }
  }

  __threadfence();
  __syncthreads();
  __shared__ bool last_block;
  if (threadIdx.x == 0)
  {
    last_block = atomicAdd(done, 1U) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last_block)
  {
    return;
  }
  // every block's NaNs are counted by now (each block added them before its fence)
  finish_radix_pass(histogram, skip_nan ? n - __ldcg(n_nan) : n, shift, mask, abs_mode, below, prefix, coverage, state,
                    lower_max, done, scale, out_median);
}

/**
 * \brief Median of the `n` values of `values` (of their absolute values in `abs_mode`), times `scale`, into
 * `out_median`: three radix select passes on `stream`.
 *
 * The first pass reads the values through `first`, so that the kernel producing them can be the first pass; the other
 * two read `values`, where `first` must have left them.
 *
 * \param first       source of the values of the first pass, see RadixValues
 * \param values      the `n` values, 16-byte aligned; where `first` must have left them for the other two passes
 * \param n           number of values, at least 1
 * \param abs_mode    whether to take the median of the absolute values
 * \param scale       factor applied to the median
 * \param out_median  [out] one device float
 * \param scratch     [in,out] device scratch of the radix select
 * \param stream      stream the passes are enqueued on
 * \param skip_nan    whether to leave the NaNs out, as np.nanmedian: NaN when every value is NaN
 */
template <typename First>
void radix_median(const First &first, const float *values, size_t n, bool abs_mode, float scale, float *out_median,
                  MedianScratch &scratch, cudaStream_t stream, bool skip_nan = false)
{
  BREIFAST_CHECK(n > 0, "there is a value");
  BREIFAST_CHECK(scratch.words.size() == select_bins + 6, "the scratch holds the histogram and the pass state");
  // whole buffers: 256-byte aligned
  BREIFAST_CHECK(reinterpret_cast<std::uintptr_t>(values) % alignof(float4) == 0, "the values are 16-byte aligned");

  uint32_t *histogram = scratch.words.data();
  uint32_t *state = histogram + select_bins; // below, prefix, coverage
  uint32_t *lower_max = state + 3;
  uint32_t *done = state + 4;
  uint32_t *n_nan = state + 5;
  // One memset per median: the passes clear the histogram and the block counter behind them.
  CHECK_GPU(cudaMemsetAsync(scratch.words.data(), 0, scratch.words.size() * sizeof(uint32_t), stream));

  const auto grid = static_cast<unsigned int>(std::min<size_t>((n + block_size - 1) / block_size, select_max_blocks));
  launch(radix_select_pass_kernel<First>, grid, block_size, stream, first, n, histogram, select_shifts[0],
         select_masks[0], abs_mode, state, lower_max, done, n_nan, skip_nan, scale, out_median);
  for (std::int32_t pass = 1; pass < 3; ++pass)
  {
    launch(radix_select_pass_kernel<RadixValues>, grid, block_size, stream, RadixValues{values}, n, histogram,
           select_shifts[pass], select_masks[pass], abs_mode, state, lower_max, done, n_nan, skip_nan, scale,
           out_median);
  }
}
} // namespace breifast::gpu
