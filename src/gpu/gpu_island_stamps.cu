#include <cfloat>
#include <cstdint>

#include <cuda/std/functional>
#include <limits>
#include <math_constants.h>

#include "common/check.hpp"
#include "gpu_kernels.hpp"

#include "gpu_device_utils.cuh"
#include "radix_keys.cuh"
#include "radix_select.cuh"

namespace breifast::gpu
{
namespace
{

/**
 * \brief One radix select pass over the nonzero pixels of every stamp, for gpu_donut_median_abs.
 *
 * stamp_blocks consecutive blocks per stamp, striding over its pixels. A block counts the digit at `shift` of the abs
 * keys that match the prefix into a histogram of its own in shared memory, then adds it to its stamp's. The last block
 * of a stamp picks the digit for the next pass (finish_radix_pass), and after the last pass writes `scale * median`.
 * The first pass sees every nonzero pixel, so its last block also records their count, the median's n; a stamp with
 * none gets 0 and the later passes skip it.
 *
 * \param windows   the stamps, one per island
 * \param shift     bit position of the digit of this pass
 * \param mask      mask of the digit, applied after the shift
 * \param scale     factor applied to the median that is written
 * \param states    [in,out] radix select state of every stamp
 * \param out_lmad  [out] `scale * median` of the absolute values of the nonzero pixels of every stamp, written by the
 *                  last pass
 */
__global__ void donut_median_abs_kernel(const StampWindows windows, std::int32_t shift, uint32_t mask, float scale,
                                        DonutMedianState *states, float *out_lmad)
{
  const IslandLabel i_stamp = blockIdx.x / stamp_blocks;
  const unsigned int i_block = blockIdx.x % stamp_blocks;
  DonutMedianState &state = states[i_stamp];
  const bool first_pass = shift == select_shifts[0];
  if (!first_pass && state.count == 0)
  {
    return;
  }

  __shared__ uint32_t local[select_bins];
  for (uint32_t bin = threadIdx.x; bin < select_bins; bin += blockDim.x)
  {
    local[bin] = 0;
  }
  __syncthreads();

  const uint32_t below = state.select[0];
  const uint32_t prefix = state.select[1];
  const uint32_t coverage = state.select[2];
  // Last pass, even count: also the largest key below the 22-bit prefix, for rank count/2 - 1.
  const bool track_lower = shift == 0 && state.count % 2 == 0;
  uint32_t local_lower = 0;

  const Stamp stamp(windows, i_stamp);
  const size_t stamp_pixels = stamp.size();
  const size_t stride = size_t{stamp_blocks} * blockDim.x;
  for (size_t i = size_t{i_block} * blockDim.x + threadIdx.x; i < stamp_pixels; i += stride)
  {
    const float value = stamp[i];
    if (value == 0.F)
    {
      continue;
    }
    const uint32_t key = abs_key(value);
    if ((key & coverage) == prefix)
    {
      atomicAdd(&local[(key >> shift) & mask], 1U);
    }
    else if (track_lower && key < prefix)
    {
      local_lower = max(local_lower, key);
    }
  }
  __syncthreads();
  for (uint32_t bin = threadIdx.x; bin < select_bins; bin += blockDim.x)
  {
    if (local[bin] != 0)
    {
      atomicAdd(&state.histogram[bin], local[bin]);
    }
  }
  if (track_lower)
  {
    const uint32_t block_lower = block_reduce(local_lower, UintMax{});
    if (threadIdx.x == 0 && block_lower != 0)
    {
      atomicMax(&state.lower_max, block_lower);
    }
  }

  __threadfence();
  __syncthreads();
  __shared__ bool last_block;
  if (threadIdx.x == 0)
  {
    last_block = atomicAdd(&state.done, 1U) == stamp_blocks - 1;
  }
  __syncthreads();
  if (!last_block)
  {
    return;
  }

  uint32_t count = state.count;
  if (first_pass)
  {
    uint32_t thread_total = 0;
    for (uint32_t bin = threadIdx.x; bin < select_bins; bin += blockDim.x)
    {
      thread_total += __ldcg(&state.histogram[bin]);
    }
    count = block_reduce(thread_total, cuda::std::plus<>{});
    if (count == 0)
    {
      if (threadIdx.x == 0)
      {
        out_lmad[i_stamp] = 0.F;
      }
      return; // the state stays zero: the later passes skip this stamp
    }
    if (threadIdx.x == 0)
    {
      state.count = count;
    }
  }
  finish_radix_pass(state.histogram, count, shift, mask, true, below, prefix, coverage, state.select, &state.lower_max,
                    &state.done, scale, &out_lmad[i_stamp]);
}

/**
 * \brief Min and max over every stamp, for gpu_stamp_abs_extreme.
 *
 * stamp_blocks consecutive blocks per stamp, striding over its pixels. Each block stores its min and max in its
 * stamp's state; the last block merges them in block order and writes `max(|min|, |max|)`.
 *
 * \param windows      the stamps, one per island
 * \param states       [in,out] partial min and max of every stamp
 * \param out_extreme  [out] `max(|min|, |max|)` of every stamp
 */
__global__ void stamp_abs_extreme_kernel(const StampWindows windows, StampExtremeState *states, float *out_extreme)
{
  const IslandLabel i_stamp = blockIdx.x / stamp_blocks;
  const unsigned int i_block = blockIdx.x % stamp_blocks;
  StampExtremeState &state = states[i_stamp];
  const Stamp stamp(windows, i_stamp);
  const size_t stamp_pixels = stamp.size();

  float min_value = FLT_MAX;
  float max_value = -FLT_MAX;
  const size_t stride = size_t{stamp_blocks} * blockDim.x;
  for (size_t i = size_t{i_block} * blockDim.x + threadIdx.x; i < stamp_pixels; i += stride)
  {
    const float value = stamp[i];
    min_value = fminf(min_value, value);
    max_value = fmaxf(max_value, value);
  }

  min_value = block_reduce(min_value, FloatMin{});
  max_value = block_reduce(max_value, FloatMax{});

  if (threadIdx.x == 0)
  {
    state.min[i_block] = min_value;
    state.max[i_block] = max_value;
  }
  __threadfence();

  __shared__ bool last_block;
  if (threadIdx.x == 0)
  {
    last_block = atomicAdd(&state.done, 1U) == stamp_blocks - 1;
  }
  __syncthreads();

  if (!last_block)
  {
    return;
  }

  if (threadIdx.x == 0)
  {
    min_value = FLT_MAX;
    max_value = -FLT_MAX;
    for (unsigned int i = 0; i < stamp_blocks; ++i)
    {
      min_value = fminf(min_value, __ldcg(&state.min[i]));
      max_value = fmaxf(max_value, __ldcg(&state.max[i]));
    }
    out_extreme[i_stamp] = fmaxf(fabsf(min_value), fabsf(max_value));
  }
}

__global__ void gather_at_peaks_kernel(const float *plane, const float *noise_map, const float *rms_map,
                                       const float *selfnoise_raw, std::int32_t n_x, const std::int64_t *peak_y,
                                       const std::int64_t *peak_x, IslandLabel n_islands, float *flux,
                                       float *noise_at_peak, float *rms_at_peak, float *selfnoise_at_peak)
{
  const auto island = global_index();
  if (island >= n_islands)
  {
    return;
  }
  const auto pixel =
      static_cast<size_t>(peak_y[island]) * static_cast<size_t>(n_x) + static_cast<size_t>(peak_x[island]);
  flux[island] = plane[pixel];
  noise_at_peak[island] = noise_map[pixel];
  rms_at_peak[island] = rms_map != nullptr ? rms_map[pixel] : 0.F;
  selfnoise_at_peak[island] = selfnoise_raw[pixel];
}

/**
 * \brief island_dipole of every island, one thread per island.
 *
 * \param plane            `[n_y, n_x]` plane
 * \param n_y              number of rows
 * \param n_x              row width
 * \param peak_y           `[n_islands]` peak rows
 * \param peak_x           `[n_islands]` peak columns
 * \param flux             `[n_islands]` plane value at each peak
 * \param n_islands        number of islands
 * \param sources          the reference sources
 * \param radius           largest distance to a source
 * \param out_source_flux  [out] `[n_islands]`
 * \param out_mirror_ratio [out] `[n_islands]`
 * \param out_separation   [out] `[n_islands]`
 */
__global__ void island_dipole_kernel(const float *plane, const std::int32_t n_y, const std::int32_t n_x,
                                     const std::int64_t *peak_y, const std::int64_t *peak_x, const float *flux,
                                     const IslandLabel n_islands, const GpuDipoleSources sources, const double radius,
                                     double *out_source_flux, double *out_mirror_ratio, double *out_separation)
{
  const auto island = global_index();
  if (island >= n_islands)
  {
    return;
  }
  const auto y = static_cast<std::int32_t>(peak_y[island]);
  const auto x = static_cast<std::int32_t>(peak_x[island]);
  const float peak_flux = flux[island];

  // the defaults of the CPU DipoleMeasure
  double source_flux = 0.;
  double mirror_ratio = CUDART_NAN;
  double separation = CUDART_NAN;

  double closest_source_distance = CUDART_INF;
  std::size_t closest_source_index = 0;
  for (std::size_t i_source = 0; i_source < sources.n; ++i_source)
  {
    const double dx = sources.x[i_source] - static_cast<double>(x);
    const double dy = sources.y[i_source] - static_cast<double>(y);
    const double distance = sqrt(dx * dx + dy * dy);
    if (distance < closest_source_distance)
    {
      closest_source_distance = distance;
      closest_source_index = i_source;
    }
  }

  if (isfinite(closest_source_distance) && closest_source_distance <= radius)
  {
    source_flux = sources.flux[closest_source_index];
    separation = closest_source_distance;

    // the peak mirrored through the source; nearbyint rounds half to even
    const auto mirror_x =
        static_cast<std::int32_t>(nearbyint(2. * sources.x[closest_source_index] - static_cast<double>(x)));
    const auto mirror_y =
        static_cast<std::int32_t>(nearbyint(2. * sources.y[closest_source_index] - static_cast<double>(y)));

    // strongest pixel of opposite sign around the mirror point, or the mirror pixel itself
    if (mirror_y >= 0 && mirror_y < n_y && mirror_x >= 0 && mirror_x < n_x && peak_flux != 0.F)
    {
      const std::int32_t half_width =
          min(max(static_cast<std::int32_t>(nearbyint(0.6 * closest_source_distance)), 1), 4);
      const bool want_negative = peak_flux > 0.F;
      float best = plane[static_cast<size_t>(mirror_y) * static_cast<size_t>(n_x) + static_cast<size_t>(mirror_x)];
      float best_abs = -1.F;
      for (std::int32_t i_y = max(mirror_y - half_width, 0); i_y < min(mirror_y + half_width + 1, n_y); ++i_y)
      {
        for (std::int32_t i_x = max(mirror_x - half_width, 0); i_x < min(mirror_x + half_width + 1, n_x); ++i_x)
        {
          const float value = plane[static_cast<size_t>(i_y) * static_cast<size_t>(n_x) + static_cast<size_t>(i_x)];
          const bool opposite = want_negative ? value < 0.F : value > 0.F; // NaN and 0 never match
          if (opposite && fabsf(value) > best_abs)
          {
            best_abs = fabsf(value);
            best = value;
          }
        }
      }
      mirror_ratio = static_cast<double>(best) / static_cast<double>(peak_flux);
    }
  }

  out_source_flux[island] = source_flux;
  out_mirror_ratio[island] = mirror_ratio;
  out_separation[island] = separation;
}

/**
 * \brief Sum, sum of squares and count of the nonzero pixels of a stamp.
 */
struct Moments
{
  double sum;
  double sum_squares;
  uint32_t count;
};

__host__ __device__ Moments operator+(const Moments &a, const Moments &b)
{
  return {a.sum + b.sum, a.sum_squares + b.sum_squares, a.count + b.count};
}

/**
 * \brief Moments of the nonzero pixels of every stamp, for gpu_donut_std.
 *
 * stamp_blocks consecutive blocks per stamp, striding over its pixels. Each block stores its sum, sum of squares and
 * count in its stamp's state; the last block merges them in block order and writes the population standard deviation,
 * or 0 when the stamp has no nonzero pixel.
 *
 * \param windows  the stamps, one per island
 * \param states   [in,out] partial moments of every stamp
 * \param out_std  [out] population standard deviation of the nonzero pixels of every stamp
 */
__global__ void donut_std_kernel(const StampWindows windows, DonutStandardDeviationState *states, float *out_std)
{
  const IslandLabel i_stamp = blockIdx.x / stamp_blocks;
  const unsigned int i_block = blockIdx.x % stamp_blocks;
  DonutStandardDeviationState &state = states[i_stamp];
  const Stamp stamp(windows, i_stamp);
  const size_t stamps_pixels = stamp.size();

  Moments moments{0.0, 0.0, 0U};
  const size_t stride = size_t{stamp_blocks} * blockDim.x;
  for (size_t i_pixel = size_t{i_block} * blockDim.x + threadIdx.x; i_pixel < stamps_pixels; i_pixel += stride)
  {
    const auto value = stamp[i_pixel];
    if (value != 0.F)
    {
      moments.sum += value;
      moments.sum_squares += static_cast<double>(value) * value;
      ++moments.count;
    }
  }

  const Moments total = block_reduce(moments, cuda::std::plus<>{});

  if (threadIdx.x == 0)
  {
    state.sum[i_block] = total.sum;
    state.sum_squares[i_block] = total.sum_squares;
    state.count[i_block] = total.count;
  }
  __threadfence();

  __shared__ bool last_block;
  if (threadIdx.x == 0)
  {
    last_block = atomicAdd(&state.done, 1U) == stamp_blocks - 1;
  }
  __syncthreads();

  if (!last_block)
  {
    return;
  }

  if (threadIdx.x == 0)
  {
    double sum = 0.0;
    double sum_square = 0.0;
    uint32_t count = 0U;
    for (unsigned int i = 0; i < stamp_blocks; ++i)
    {
      sum += __ldcg(&state.sum[i]);
      sum_square += __ldcg(&state.sum_squares[i]);
      count += __ldcg(&state.count[i]);
    }

    if (count == 0)
    {
      out_std[i_stamp] = 0.F;
      return;
    }

    const double mean = sum / static_cast<double>(count);
    const double mean_square = sum_square / static_cast<double>(count);
    const double var = mean_square - mean * mean;
    // a NaN pixel keeps the NaN, a rounding below zero gives zero
    out_std[i_stamp] = sqrtf(static_cast<float>(var < 0.0 ? 0.0 : var));
  }
}

__global__ void stamp_beam_chi2_kernel(const StampWindows windows, const float *kernel, const float kernel_sum,
                                       const float *stamp_extreme, float inv_max_to_std_ratio, float *out_chi2)
{
  const auto i_stamp = blockIdx.x;
  const float adjacent_noise = stamp_extreme[i_stamp] * inv_max_to_std_ratio;

  const Stamp stamp(windows, i_stamp);
  const size_t stamp_pixels = stamp.size();

  float stamp_sum = 0.F;
  for (size_t i = threadIdx.x; i < stamp_pixels; i += blockDim.x)
  {
    stamp_sum += stamp[i];
  }
  stamp_sum = block_reduce(stamp_sum, cuda::std::plus<>{});
  const auto scale = stamp_sum / kernel_sum;

  float resid2 = 0.F;
  uint32_t count = 0U;
  for (size_t i = threadIdx.x; i < stamp_pixels; i += blockDim.x)
  {
    const auto value = stamp[i];
    if (value != 0.F)
    {
      const auto delta = value - scale * kernel[i];
      resid2 += delta * delta;
      ++count;
    }
  }
  resid2 = block_reduce(resid2, cuda::std::plus<>{});
  count = block_reduce(count, cuda::std::plus<>{});
  if (threadIdx.x == 0)
  {
    out_chi2[i_stamp] = (count > 0 && adjacent_noise != 0) ? resid2 / (adjacent_noise * adjacent_noise * count) : 0.F;
  }
}

// PsfRegion values of the CPU geometry (cpu/island_stamps.hpp)
constexpr std::uint8_t psf_core = 1;
constexpr std::uint8_t psf_annulus = 2;

/**
 * \brief The sums of stamp_psf_shape's pass over a stamp, merged by block_reduce.
 */
struct PsfShapeSums
{
  float annulus_max;                ///< max |v| over the nonzero annulus pixels, NaN left out; -1 without any
  float annulus_max_without_others; ///< same, without the pixels near another island
  double core_sum;                  ///< sum of `sign * v` over the core
  double core_sum2;                 ///< sum of `(sign * v)^2`
  double core_cross;                ///< sum of `sign * v * core_template`
  float core_min;                   ///< min of v over the core, NaN left out
  float core_max;                   ///< max of v over the core, NaN left out
  bool core_has_nan;                ///< a core pixel is NaN
};

/**
 * \brief Merges two PsfShapeSums, for block_reduce.
 */
struct MergePsfShapeSums
{
  __device__ PsfShapeSums operator()(const PsfShapeSums &a, const PsfShapeSums &b) const
  {
    return PsfShapeSums{fmaxf(a.annulus_max, b.annulus_max),
                        fmaxf(a.annulus_max_without_others, b.annulus_max_without_others),
                        a.core_sum + b.core_sum,
                        a.core_sum2 + b.core_sum2,
                        a.core_cross + b.core_cross,
                        fminf(a.core_min, b.core_min),
                        fmaxf(a.core_max, b.core_max),
                        a.core_has_nan || b.core_has_nan};
  }
};

/**
 * \brief Whether a pixel of another island lies within `steps` L1 steps of stamp cell `k`, inside the stamp.
 *
 * The CPU computes the L1 distance to the other islands' pixels with two raster passes over the stamp and compares it
 * with `steps`. The pixels within `steps` L1 steps of `k` form a diamond; it is enough to look for a pixel of another
 * island in the part of that diamond inside the stamp and inside the plane.
 *
 * \param windows  the stamps
 * \param island   the island, of label `island + 1`
 * \param labels   `[n_y * n_x]` island labels
 * \param k        stamp cell, row major
 * \param steps    L1 radius of the diamond
 * \return whether another island has a pixel in the diamond
 */
__device__ bool near_other_island(const StampWindows &windows, const IslandLabel island, const IslandLabel *labels,
                                  const size_t k, const std::int32_t steps)
{
  const std::int32_t side = 2 * windows.radius + 1;
  const auto row = static_cast<std::int32_t>(k / static_cast<size_t>(side));
  const auto column = static_cast<std::int32_t>(k % static_cast<size_t>(side));
  const auto first_y = static_cast<std::int32_t>(windows.peak_y[island]) - windows.radius;
  const auto first_x = static_cast<std::int32_t>(windows.peak_x[island]) - windows.radius;

  for (std::int32_t di = -steps; di <= steps; ++di)
  {
    const std::int32_t reach = steps - abs(di);
    for (std::int32_t dj = -reach; dj <= reach; ++dj)
    {
      const std::int32_t r = row + di;
      const std::int32_t c = column + dj;
      if (r < 0 || r >= side || c < 0 || c >= side)
      {
        continue; // outside the stamp
      }
      const std::int32_t y = first_y + r;
      const std::int32_t x = first_x + c;
      if (y < 0 || y >= windows.n_y || x < 0 || x >= windows.n_x)
      {
        continue; // outside the plane
      }
      const IslandLabel label =
          labels[static_cast<size_t>(y) * static_cast<size_t>(windows.n_x) + static_cast<size_t>(x)];
      if (label > 0 && label != island + 1)
      {
        return true;
      }
    }
  }
  return false;
}

/**
 * \brief stamp_psf_shape of every island, one block per island.
 *
 * \param windows                       the PSF stamps
 * \param labels                        `[n_y * n_x]` island labels
 * \param flux                          `[n_islands]` plane value at each peak
 * \param geometry                      the slice's geometry
 * \param out_isolation                 [out] `[n_islands]`
 * \param out_isolation_without_others  [out] `[n_islands]`
 * \param out_core_correlation          [out] `[n_islands]`
 */
__global__ void stamp_psf_shape_kernel(const StampWindows windows, const IslandLabel *labels, const float *flux,
                                       const PsfGeometry geometry, double *out_isolation,
                                       double *out_isolation_without_others, double *out_core_correlation)
{
  const IslandLabel island = blockIdx.x;
  const Stamp stamp(windows, island);
  const float peak_flux = flux[island];
  const float sign = peak_flux >= 0.F ? 1.F : -1.F;

  PsfShapeSums sums{-1.F, -1.F, 0., 0., 0., INFINITY, -INFINITY, false};
  for (size_t k = threadIdx.x; k < stamp.size(); k += blockDim.x)
  {
    const float value = stamp[k];
    const auto region = geometry.region[k];
    if (region == psf_annulus && value != 0.F)
    {
      sums.annulus_max = fmaxf(sums.annulus_max, fabsf(value));
      if (!near_other_island(windows, island, labels, k, geometry.dilation_steps))
      {
        sums.annulus_max_without_others = fmaxf(sums.annulus_max_without_others, fabsf(value));
      }
    }
    else if (region == psf_core)
    {
      const double a = static_cast<double>(value * sign);
      sums.core_sum += a;
      sums.core_sum2 += a * a;
      sums.core_cross += a * geometry.core_template[k];
      sums.core_min = fminf(sums.core_min, value);
      sums.core_max = fmaxf(sums.core_max, value);
      sums.core_has_nan = sums.core_has_nan || std::isnan(value);
    }
  }
  sums = block_reduce(sums, MergePsfShapeSums{});

  if (threadIdx.x == 0)
  {
    const auto abs_peak = fabsf(peak_flux);
    out_isolation[island] = sums.annulus_max >= 0.F ? static_cast<double>(abs_peak / sums.annulus_max) : CUDART_NAN;
    out_isolation_without_others[island] = sums.annulus_max_without_others >= 0.F
                                               ? static_cast<double>(abs_peak / sums.annulus_max_without_others)
                                               : CUDART_NAN;

    if (sums.core_has_nan || !(sums.core_min < sums.core_max) || geometry.core_template_sum2 == 0.)
    {
      out_core_correlation[island] = CUDART_NAN;
      return;
    }
    const auto core_variance = sums.core_sum2 - sums.core_sum * sums.core_sum / static_cast<double>(geometry.n_core);
    const auto correlation = sums.core_cross / sqrt(core_variance * geometry.core_template_sum2);
    out_core_correlation[island] = isnan(correlation) ? correlation : fmin(fmax(correlation, -1.), 1.);
  }
}
} // namespace

void gpu_donut_median_abs(const StampWindows &stamps, IslandLabel n_islands, float scale, float *out_lmad,
                          IslandScratch &scratch, cudaStream_t stream)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  BREIFAST_CHECK(scratch.donut_median.size() >= n_islands, "the donut median scratch holds one state per island");
  // One memset per call: the passes clear each stamp's histogram and block counter behind them.
  CHECK_GPU(cudaMemsetAsync(scratch.donut_median.data(), 0, n_islands * sizeof(DonutMedianState), stream));
  for (std::int32_t pass = 0; pass < 3; ++pass)
  {
    launch(donut_median_abs_kernel, n_islands * stamp_blocks, block_size, stream, stamps, select_shifts[pass],
           select_masks[pass], scale, scratch.donut_median.data(), out_lmad);
  }
}

void gpu_donut_std(const StampWindows &stamps, IslandLabel n_islands, float *out_std, IslandScratch &scratch,
                   cudaStream_t stream)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  BREIFAST_CHECK(scratch.donut_standard_deviation.size() >= n_islands,
                 "the donut standard deviation scratch holds one state per island");
  // Clears the block counters; every block overwrites its own partials.
  CHECK_GPU(cudaMemsetAsync(scratch.donut_standard_deviation.data(), 0, n_islands * sizeof(DonutStandardDeviationState),
                            stream));
  launch(donut_std_kernel, n_islands * stamp_blocks, block_size, stream, stamps,
         scratch.donut_standard_deviation.data(), out_std);
}

void gpu_stamp_abs_extreme(const StampWindows &stamps, IslandLabel n_islands, float *out_extreme,
                           IslandScratch &scratch, cudaStream_t stream)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  BREIFAST_CHECK(scratch.stamp_extreme.size() >= n_islands, "the stamp extreme scratch holds one state per island");
  // Clears the block counters; every block overwrites its own partials.
  CHECK_GPU(cudaMemsetAsync(scratch.stamp_extreme.data(), 0, n_islands * sizeof(StampExtremeState), stream));
  launch(stamp_abs_extreme_kernel, n_islands * stamp_blocks, block_size, stream, stamps, scratch.stamp_extreme.data(),
         out_extreme);
}

void gpu_stamp_beam_chi2(const StampWindows &stamps, const float *kernel, const float kernel_sum, IslandLabel n_islands,
                         const float *stamp_extreme, float inv_max_to_std_ratio, float *out_chi2, cudaStream_t stream)
{
  launch_per_island(stamp_beam_chi2_kernel, n_islands, stream, stamps, kernel, kernel_sum, stamp_extreme,
                    inv_max_to_std_ratio, out_chi2);
}

void gpu_stamp_psf_shape(const StampWindows &stamps, const IslandLabel *labels, const float *flux,
                         IslandLabel n_islands, const PsfGeometry &geometry, double *out_isolation,
                         double *out_isolation_without_others, double *out_core_correlation, cudaStream_t stream)
{
  BREIFAST_CHECK(stamps.radius == geometry.radius && stamps.inner_half < 0,
                 "the stamps have the geometry's radius and no inner box");
  launch_per_island(stamp_psf_shape_kernel, n_islands, stream, stamps, labels, flux, geometry, out_isolation,
                    out_isolation_without_others, out_core_correlation);
}

void gpu_island_dipole(const float *plane, std::int32_t n_y, std::int32_t n_x, const std::int64_t *peak_y,
                       const std::int64_t *peak_x, const float *flux, IslandLabel n_islands,
                       const GpuDipoleSources &sources, double radius, double *out_source_flux,
                       double *out_mirror_ratio, double *out_separation, cudaStream_t stream)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  launch_per_element(island_dipole_kernel, n_islands, stream, plane, n_y, n_x, peak_y, peak_x, flux, n_islands, sources,
                     radius, out_source_flux, out_mirror_ratio, out_separation);
}

void gpu_gather_at_peaks(const float *plane, const float *noise_map, const float *rms_map, const float *selfnoise_raw,
                         std::int32_t n_x, const std::int64_t *peak_y, const std::int64_t *peak_x,
                         IslandLabel n_islands, float *flux, float *noise_at_peak, float *rms_at_peak,
                         float *selfnoise_at_peak, cudaStream_t stream)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  launch_per_element(gather_at_peaks_kernel, n_islands, stream, plane, noise_map, rms_map, selfnoise_raw, n_x, peak_y,
                     peak_x, n_islands, flux, noise_at_peak, rms_at_peak, selfnoise_at_peak);
}
} // namespace breifast::gpu
