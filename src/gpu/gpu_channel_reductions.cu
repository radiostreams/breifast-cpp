#include <cmath>
#include <cstdint>
#include <math_constants.h>

#include "common/check.hpp"
#include "gpu_runtime.hpp"
#include "gpu_kernels.hpp"
#include "gpu_device_utils.cuh"
#include "radix_select.cuh"

namespace breifast::gpu
{
namespace
{
__global__ void mask_or_kernel(const bool *accept_mask, size_t accept_mask_stride, size_t n_pixels,
                               std::int32_t band_start, std::int32_t band_stop, const bool *usable, bool *out_mask,
                               int *out_any)
{
  const auto i_pixel = global_index();
  bool accept = false;
  if (i_pixel < n_pixels)
  {
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      if (usable == nullptr || usable[i_channel])
      {
        accept |= accept_mask[i_channel * accept_mask_stride + i_pixel];
      }
    }
    out_mask[i_pixel] = accept;
  }
  const auto block_any = __syncthreads_or(accept);
  if (threadIdx.x == 0 && block_any)
  {
    atomicOr(out_any, 1);
  }
}

/**
 * \brief The weighted band image, stored as the first pass of its median reads it.
 */
struct WeightedBand
{
  const float *cube;
  const float *weights;
  const float *mean_image;
  float *out_plane;
  size_t n_pixels;
  std::int32_t band_start;
  std::int32_t band_stop;
  float inv_band_size;

  /**
   * \brief At least 4 blocks per SM (64 registers) for its radix pass.
   *
   * Left free, it took 98 registers and 2 blocks, too few warps to cover its loads.
   */
  static constexpr unsigned int min_blocks_per_sm = 4;

  /**
   * \brief Inverse of the sum of the weights of the band.
   *
   * Summed here rather than passed in, so that a captured CUDA graph replays for another plane's weights. Same
   * sequential order as the host std::accumulate, so the same float.
   *
   * \return 1 / (sum of `weights[band_start, band_stop)`)
   */
  __device__ float inv_weights_sum() const
  {
    float weights_sum = 0.F;
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      weights_sum += weights[i_channel];
    }
    return 1.F / weights_sum;
  }
  __device__ float operator()(const size_t i_pixel) const
  {
    const float inv_sum = inv_weights_sum();
    float result = 0.F;
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      result += weights[i_channel] * cube[i_channel * n_pixels + i_pixel] * inv_sum;
      if (mean_image != nullptr)
      {
        result -= mean_image[i_channel * n_pixels + i_pixel] * inv_band_size;
      }
    }
    out_plane[i_pixel] = result;
    return result;
  }
  __device__ float4 load4(const size_t i4) const
  {
    if (n_pixels % 4 != 0) // the channel slices are not 16-byte aligned
    {
      return {(*this)(4 * i4), (*this)(4 * i4 + 1), (*this)(4 * i4 + 2), (*this)(4 * i4 + 3)};
    }
    const float inv_sum = inv_weights_sum();
    float4 result = {0.F, 0.F, 0.F, 0.F};
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      const float weight = weights[i_channel];
      const float4 value = reinterpret_cast<const float4 *>(cube + i_channel * n_pixels)[i4];
      result.x += weight * value.x * inv_sum;
      result.y += weight * value.y * inv_sum;
      result.z += weight * value.z * inv_sum;
      result.w += weight * value.w * inv_sum;
      if (mean_image != nullptr)
      {
        const float4 mean = reinterpret_cast<const float4 *>(mean_image + i_channel * n_pixels)[i4];
        result.x -= mean.x * inv_band_size;
        result.y -= mean.y * inv_band_size;
        result.z -= mean.z * inv_band_size;
        result.w -= mean.w * inv_band_size;
      }
    }
    reinterpret_cast<float4 *>(out_plane)[i4] = result;
    return result;
  }
};

__global__ void spectral_variance_moments_kernel(const float *cube, const bool *nonzero_channels, float *out_sum2,
                                                 float *out_sum3, float *out_sum4, size_t n_pixels,
                                                 std::int32_t n_channels, float *out_band_squares,
                                                 const GpuVarianceAccumulators accumulators)
{
  const auto i_pixel = global_index();
  if (i_pixel < n_pixels)
  {
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    float sum4 = 0.0f;
    const bool adding = accumulators.sum2 != nullptr && accumulators.n_usable > 0;
    for (std::int32_t i_channel = 0; i_channel < n_channels; ++i_channel)
    {
      const size_t index = static_cast<size_t>(i_channel) * n_pixels + i_pixel;
      const bool usable = nonzero_channels[i_channel];
      if (!usable && out_band_squares == nullptr)
      {
        continue;
      }

      const float value = cube[index];
      const auto value2 = value * value;
      if (out_band_squares != nullptr)
      {
        out_band_squares[index] = value2;
      }
      if (usable)
      {
        const auto value3 = value2 * value;
        const auto value4 = value3 * value;
        sum2 += value2;
        sum3 += value3;
        sum4 += value4;
        if (adding)
        {
          accumulators.band_squares[index] += value2;
        }
      }
    }
    if (out_sum2 != nullptr)
    {
      out_sum2[i_pixel] = sum2;
    }
    if (out_sum3 != nullptr)
    {
      out_sum3[i_pixel] = sum3;
    }
    if (out_sum4 != nullptr)
    {
      out_sum4[i_pixel] = sum4;
    }

    if (adding)
    {
      accumulators.sum2[i_pixel] += sum2;
      accumulators.sum3[i_pixel] += sum3;
      accumulators.sum4[i_pixel] += sum4;
      accumulators.counts[i_pixel] += accumulators.n_usable;
      for (size_t i_slot = 0; i_slot < accumulators.n_slots; ++i_slot)
      {
        double &max2 = accumulators.max2[i_slot * n_pixels + i_pixel];
        double &max4 = accumulators.max4[i_slot * n_pixels + i_pixel];
        // numpy's maximum: NaN if either is NaN
        max2 = std::isnan(max2) || std::isnan(sum2) ? CUDART_NAN : fmax(max2, static_cast<double>(sum2));
        max4 = std::isnan(max4) || std::isnan(sum4) ? CUDART_NAN : fmax(max4, static_cast<double>(sum4));
      }
    }
    if (accumulators.inv_var != nullptr)
    {
      accumulators.inv_var_sum[i_pixel] += accumulators.inv_var[i_pixel];
      accumulators.model_excess_sum[i_pixel] += accumulators.model_excess[i_pixel];
    }
  }
}

__global__ void slice_image_kernel(const float *cube, size_t cube_stride, const float *weights, const bool *usable,
                                   size_t n_pixels, std::int32_t band_start, std::int32_t band_stop,
                                   float inv_weights_sum, float *out_plane, int *out_any_nonzero)
{
  const auto i_pixel = global_index();
  bool nonzero = false;
  if (i_pixel < n_pixels)
  {
    float value = 0.F;
    if (band_stop - band_start == 1)
    {
      value = cube[band_start * cube_stride + i_pixel];
    }
    else
    {
      // the CPU's rounding: the first usable channel assigns (cube * weight) * inv_weights_sum, and g++ contracts the
      // others' out += (cube * weight) * inv_weights_sum into fma(cube * weight, inv_weights_sum, out)
      bool first = true;
      for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
      {
        if (!usable[i_channel])
        {
          continue;
        }
        const float weighted = __fmul_rn(cube[i_channel * cube_stride + i_pixel], weights[i_channel]);
        value = first ? __fmul_rn(weighted, inv_weights_sum) : __fmaf_rn(weighted, inv_weights_sum, value);
        first = false;
      }
    }
    out_plane[i_pixel] = value;
    nonzero = value != 0.F;
  }
  if (__syncthreads_or(nonzero) && threadIdx.x == 0)
  {
    atomicOr(out_any_nonzero, 1);
  }
}

__global__ void subtract_band_mean_kernel(const float *mean_image, size_t mean_image_stride, const bool *usable,
                                          size_t n_pixels, std::int32_t band_start, std::int32_t band_stop,
                                          float *plane)
{
  const auto i_pixel = global_index();
  if (i_pixel < n_pixels)
  {
    // the CPU's band_mean: 0 plus the usable channels in order, in double, times 1 / their number, rounded to float
    double sum = 0.;
    std::int32_t n_used = 0;
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      if (usable[i_channel])
      {
        sum = __dadd_rn(sum, static_cast<double>(mean_image[i_channel * mean_image_stride + i_pixel]));
        ++n_used;
      }
    }
    const double inv_n_used = 1. / static_cast<double>(n_used);
    plane[i_pixel] = __fsub_rn(plane[i_pixel], __double2float_rn(__dmul_rn(sum, inv_n_used)));
  }
}

__global__ void any_finite_per_channel_kernel(const float *cube, size_t channel_stride, size_t n_pixels,
                                              std::int32_t n_channels, int *out_flags)
{
  const auto i_pixel = global_index();
  for (std::int32_t i_channel = 0; i_channel < n_channels; ++i_channel)
  {
    const bool finite = i_pixel < n_pixels && isfinite(cube[i_channel * channel_stride + i_pixel]);
    if (__syncthreads_or(finite) && threadIdx.x == 0)
    {
      atomicOr(&out_flags[i_channel], 1);
    }
  }
}

__global__ void linear_polarized_intensity_kernel(const float *q, const float *u, float *out, size_t n_values)
{
  const auto i = global_index();
  if (i < n_values)
  {
    out[i] = sqrtf(__fmaf_rn(q[i], q[i], __fmul_rn(u[i], u[i])));
  }
}
} // namespace

void gpu_mask_or(const bool *accept_mask, size_t accept_mask_stride, size_t n_pixels, std::int32_t band_start,
                 std::int32_t band_stop, bool *out_mask, int *out_any, const bool *usable, cudaStream_t stream)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");

  CHECK_GPU(cudaMemsetAsync(out_any, 0, sizeof(int), stream));
  launch_per_element(mask_or_kernel, n_pixels, stream, accept_mask, accept_mask_stride, n_pixels, band_start, band_stop,
                     usable, out_mask, out_any);
}

void gpu_weighted_band_image(const float *cube, const float *weights, const float *mean_image, float *out_plane,
                             size_t n_pixels, std::int32_t band_start, std::int32_t band_stop, float inv_band_size,
                             float *out_median_abs, float scale, MedianScratch &scratch, cudaStream_t stream)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");
  radix_median(WeightedBand{cube, weights, mean_image, out_plane, n_pixels, band_start, band_stop, inv_band_size},
               out_plane, n_pixels, true, scale, out_median_abs, scratch, stream);
}

void gpu_spectral_variance_moments(const float *cube, const bool *nonzero_channels, float *out_sum2, float *out_sum3,
                                   float *out_sum4, size_t n_pixels, std::int32_t n_channels, float *out_band_squares,
                                   const GpuVarianceAccumulators *accumulators, cudaStream_t stream)
{
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");
  launch_per_element(spectral_variance_moments_kernel, n_pixels, stream, cube, nonzero_channels, out_sum2, out_sum3,
                     out_sum4, n_pixels, n_channels, out_band_squares,
                     accumulators != nullptr ? *accumulators : GpuVarianceAccumulators{});
}

void gpu_slice_image(const float *cube, size_t cube_stride, const float *weights, const bool *usable, size_t n_pixels,
                     std::int32_t band_start, std::int32_t band_stop, float inv_weights_sum, float *out_plane,
                     int *out_any_nonzero, cudaStream_t stream)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  CHECK_GPU(cudaMemsetAsync(out_any_nonzero, 0, sizeof(int), stream));
  launch_per_element(slice_image_kernel, n_pixels, stream, cube, cube_stride, weights, usable, n_pixels, band_start,
                     band_stop, inv_weights_sum, out_plane, out_any_nonzero);
}

void gpu_subtract_band_mean(const float *mean_image, size_t mean_image_stride, const bool *usable, size_t n_pixels,
                            std::int32_t band_start, std::int32_t band_stop, float *plane, cudaStream_t stream)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  launch_per_element(subtract_band_mean_kernel, n_pixels, stream, mean_image, mean_image_stride, usable, n_pixels,
                     band_start, band_stop, plane);
}

void gpu_any_finite_per_channel(const float *cube, size_t channel_stride, size_t n_pixels, std::int32_t n_channels,
                                int *out_flags, cudaStream_t stream)
{
  CHECK_GPU(cudaMemsetAsync(out_flags, 0, static_cast<size_t>(n_channels) * sizeof(int), stream));
  launch_per_element(any_finite_per_channel_kernel, n_pixels, stream, cube, channel_stride, n_pixels, n_channels,
                     out_flags);
}

void gpu_linear_polarized_intensity(const float *q, const float *u, float *out, size_t n_values, cudaStream_t stream)
{
  launch_per_element(linear_polarized_intensity_kernel, n_values, stream, q, u, out, n_values);
}
} // namespace breifast::gpu
