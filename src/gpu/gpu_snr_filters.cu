#include <algorithm>
#include <cuda/std/limits>

#include "common/check.hpp"
#include "gpu_kernels.hpp"

#include "gpu_device_utils.cuh"
#include "common/snr_filter_params.hpp"

namespace breifast::gpu
{
namespace
{
__global__ void min_max_init(float *out_min_sigma, float *out_max_sigma)
{
  *out_min_sigma = __int_as_float(0x7f800000);  // +inf
  *out_max_sigma = -__int_as_float(0x7f7fffff); // -FLT_MAX (lowest)
}

/**
 * \brief Upper bound on the grid of snr_and_filters.
 *
 * Each block pays a fixed cost (zeroing and flushing its shared histograms, two block reductions, two global
 * compare-and-swaps), so the threads loop over the pixels instead.
 */
constexpr unsigned int snr_max_blocks = 1024;

/**
 * \brief SNR and mask cascade of one band, fused, for gpu_snr_and_filters.
 *
 * At least 4 blocks per SM (at most 64 registers): latency bound, it needs the warps to keep its loads in flight.
 *
 * \param plane            the band image, `[n_pixels]` floats
 * \param noise_map        the noise of every pixel, `[n_pixels]` floats
 * \param snr_cutoff         `[c * snr_cutoff_stride + p]` SNR cutoff of every channel of the band, or null for no
 *                           cutoff
 * \param flux_cutoff        `[c * flux_cutoff_stride + p]` flux cutoff of every channel of the band, or null for no
 *                           cutoff
 * \param snr_cutoff_stride  elements between two channels of the SNR cutoff map, a multiple of 4 or 0
 * \param flux_cutoff_stride elements between two channels of the flux cutoff map, a multiple of 4 or 0
 * \param usable           flags of the channels the cutoff means take, or null for every channel of the band
 * \param median_noise     one float, the noise-map median that scales `reject_noise_threshold`
 * \param n_pixels         number of pixels of the plane
 * \param params           scalars of the filters
 * \param out_snr          [out] `[n_pixels]` floats
 * \param accept_mask      `[n_pixels]` bools, the pixels accepted before the filters
 * \param image_mask       [out] `[n_pixels]` bools, the pixels that pass all the filters
 * \param histogram0       [in,out] `2 * max_sigma_bin` counts under the first mask (when `histogram_detail > 1`)
 * \param histogram1       [in,out] `2 * max_sigma_bin` counts under the second mask (when `histogram_detail > 1`)
 * \param histogram2       [in,out] `2 * max_sigma_bin` counts under the third mask (when `histogram_detail > 0`)
 * \param out_min_sigma    [in,out] smallest SNR among the pixels that pass the third mask
 * \param out_max_sigma    [in,out] largest SNR among the pixels that pass the third mask
 * \param labels           [out] `[n_pixels]` initial labels of gpu_label_islands for `image_mask`
 */
__global__ void __launch_bounds__(block_size, 4)
    snr_and_filters(const float *plane, const float *noise_map, const float *snr_cutoff, const float *flux_cutoff,
                    const size_t snr_cutoff_stride, const size_t flux_cutoff_stride, const bool *usable,
                    const float *median_noise, const size_t n_pixels, const common::SnrFilterParams params,
                    float *out_snr, const bool *const accept_mask, bool *image_mask, unsigned long long *histogram0,
                    unsigned long long *histogram1, unsigned long long *histogram2, float *out_min_sigma,
                    float *out_max_sigma, IslandLabel *labels)
{
  constexpr float inf = cuda::std::numeric_limits<float>::infinity();
  const bool snr_cutoff_enabled = snr_cutoff != nullptr;
  const bool flux_cutoff_enabled = flux_cutoff != nullptr;
  const bool noise_rejection_disabled = params.reject_noise_threshold == 0.F;
  // the factor of the cutoff means: 1 / the usable channels of the band, the same for every pixel
  float inv_band_size = params.inv_band_size;
  if (usable != nullptr)
  {
    std::int32_t n_used = 0;
    for (auto i_channel = params.band_start; i_channel < params.band_stop; ++i_channel)
    {
      n_used += usable[i_channel] ? 1 : 0;
    }
    inv_band_size = 1.F / static_cast<float>(n_used);
  }
  const auto counted = [&](const std::int32_t i_channel) { return usable == nullptr || usable[i_channel]; };
  const float noise_rejection_threshold = median_noise[0] * params.reject_noise_threshold;

  const auto n_bins = static_cast<unsigned int>(2 * params.max_sigma_bin);
  const auto sigma_offset = static_cast<float>(params.max_sigma_bin);
  const bool fill_histograms01 = params.histogram_detail > 1;
  const bool fill_histogram2 = params.histogram_detail > 0;
  // 32-bit: native shared atomics (64-bit ones are compare-and-swap loops); widened when flushed. A block's count per
  // bin is at most its share of the pixels.
  extern __shared__ unsigned int shared_histograms[];
  auto *const shared_histogram0 = shared_histograms;
  auto *const shared_histogram1 = shared_histograms + n_bins;
  auto *const shared_histogram2 = shared_histograms + 2 * n_bins;
  for (unsigned int i_bin = threadIdx.x; i_bin < 3 * n_bins; i_bin += blockDim.x)
  {
    shared_histograms[i_bin] = 0;
  }
  __syncthreads();

  float local_min = inf;
  float local_max = -inf;
  const auto process = [&](const float plane_val, const float noise, const bool mask_in, const float snr_threshold,
                           const float flux_threshold, float &snr) -> bool
  {
    const bool valid = noise != 0.F && isfinite(noise);
    snr = valid ? plane_val / noise : 0.F;

    const bool mask0 = mask_in && valid && isfinite(snr);
    const bool mask1 = mask0 && (!snr_cutoff_enabled || fabsf(snr) >= snr_threshold);
    const bool mask2 = mask1 && (!flux_cutoff_enabled || fabsf(plane_val) >= flux_threshold);
    const bool mask3 = mask2 && (noise_rejection_disabled || noise <= noise_rejection_threshold);

    float bin_index = floorf(snr) + sigma_offset;
    bin_index -= (bin_index == 2.F * sigma_offset ? 1.F : 0.F);
    if (0 <= bin_index && bin_index < n_bins)
    {
      const auto bin = static_cast<unsigned int>(bin_index);
      if (mask0 && fill_histograms01)
      {
        atomicAdd(&shared_histogram0[bin], 1U);
      }
      if (mask1 && fill_histograms01)
      {
        atomicAdd(&shared_histogram1[bin], 1U);
      }
      if (mask2 && fill_histogram2)
      {
        atomicAdd(&shared_histogram2[bin], 1U);
      }
    }

    if (mask3)
    {
      local_min = fminf(local_min, snr);
      local_max = fmaxf(local_max, snr);
    }
    return (mask3 ? fabsf(snr) : 0.F) >= params.threshold;
  };

  const auto band_mean = [&](const float *cutoff, const size_t cutoff_stride, const unsigned int i_pixel)
  {
    float sum = 0.F;
    for (auto i_channel = params.band_start; i_channel < params.band_stop; ++i_channel)
    {
      sum += counted(i_channel) ? cutoff[i_channel * cutoff_stride + i_pixel] : 0.F;
    }
    return sum * inv_band_size;
  };

  // 32-bit pixel indices: the labels already are (gpu_snr_and_filters asserts the size).
  const auto n32 = static_cast<unsigned int>(n_pixels);
  const unsigned int first = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int stride = gridDim.x * blockDim.x;

  const unsigned int n4 =
      n32 % 4 == 0 && snr_cutoff_stride % 4 == 0 && flux_cutoff_stride % 4 == 0 ? n32 / 4 : 0;
  for (unsigned int i4 = first; i4 < n4; i4 += stride)
  {
    const float4 value4 = reinterpret_cast<const float4 *>(plane)[i4];
    const float4 noise4 = reinterpret_cast<const float4 *>(noise_map)[i4];
    const uchar4 mask4 = reinterpret_cast<const uchar4 *>(accept_mask)[i4];

    float4 snr_cutoff_sum = {0.F, 0.F, 0.F, 0.F};
    float4 flx_cutoff_sum = {0.F, 0.F, 0.F, 0.F};

    if (snr_cutoff_enabled)
    {
      const float4 *snr_cutoff_at =
          reinterpret_cast<const float4 *>(snr_cutoff + params.band_start * snr_cutoff_stride) + i4;
      for (auto i_channel = params.band_start; i_channel < params.band_stop;
           ++i_channel, snr_cutoff_at += snr_cutoff_stride / 4)
      {
        if (!counted(i_channel))
        {
          continue;
        }
        const float4 snr_cutoff_value = *snr_cutoff_at;
        snr_cutoff_sum.x += snr_cutoff_value.x;
        snr_cutoff_sum.y += snr_cutoff_value.y;
        snr_cutoff_sum.z += snr_cutoff_value.z;
        snr_cutoff_sum.w += snr_cutoff_value.w;
      }
    }

    if (flux_cutoff_enabled)
    {
      const float4 *flux_cutoff_at =
          reinterpret_cast<const float4 *>(flux_cutoff + params.band_start * flux_cutoff_stride) + i4;
      for (auto i_channel = params.band_start; i_channel < params.band_stop;
           ++i_channel, flux_cutoff_at += flux_cutoff_stride / 4)
      {
        if (!counted(i_channel))
        {
          continue;
        }
        const float4 flx_cutoff_value = *flux_cutoff_at;
        flx_cutoff_sum.x += flx_cutoff_value.x;
        flx_cutoff_sum.y += flx_cutoff_value.y;
        flx_cutoff_sum.z += flx_cutoff_value.z;
        flx_cutoff_sum.w += flx_cutoff_value.w;
      }
    }

    float4 snr4;
    uchar4 out4;
    out4.x = process(value4.x, noise4.x, mask4.x != 0, snr_cutoff_sum.x * inv_band_size,
                     flx_cutoff_sum.x * inv_band_size, snr4.x);
    out4.y = process(value4.y, noise4.y, mask4.y != 0, snr_cutoff_sum.y * inv_band_size,
                     flx_cutoff_sum.y * inv_band_size, snr4.y);
    out4.z = process(value4.z, noise4.z, mask4.z != 0, snr_cutoff_sum.z * inv_band_size,
                     flx_cutoff_sum.z * inv_band_size, snr4.z);
    out4.w = process(value4.w, noise4.w, mask4.w != 0, snr_cutoff_sum.w * inv_band_size,
                     flx_cutoff_sum.w * inv_band_size, snr4.w);

    const unsigned int i = 4 * i4;
    const uint4 labels4 = {out4.x ? i : background_label, out4.y ? i + 1 : background_label,
                           out4.z ? i + 2 : background_label, out4.w ? i + 3 : background_label};

    reinterpret_cast<uchar4 *>(image_mask)[i4] = out4;
    reinterpret_cast<float4 *>(out_snr)[i4] = snr4;
    reinterpret_cast<uint4 *>(labels)[i4] = labels4;
  }

  for (unsigned int i_pixel = 4 * n4 + first; i_pixel < n32; i_pixel += stride)
  {
    float snr;
    const auto mask = process(plane[i_pixel], noise_map[i_pixel], accept_mask[i_pixel],
                              snr_cutoff_enabled ? band_mean(snr_cutoff, snr_cutoff_stride, i_pixel) : 0.0f,
                              flux_cutoff_enabled ? band_mean(flux_cutoff, flux_cutoff_stride, i_pixel) : 0.0f, snr);
    image_mask[i_pixel] = mask;
    labels[i_pixel] = mask ? i_pixel : background_label;
    out_snr[i_pixel] = snr;
  }

  __syncthreads();
  for (unsigned int i_bin = threadIdx.x; i_bin < n_bins; i_bin += blockDim.x)
  {
    if (params.histogram_detail > 1 && shared_histogram0[i_bin] != 0)
    {
      atomicAdd(histogram0 + i_bin, static_cast<unsigned long long>(shared_histogram0[i_bin]));
    }
    if (params.histogram_detail > 1 && shared_histogram1[i_bin] != 0)
    {
      atomicAdd(histogram1 + i_bin, static_cast<unsigned long long>(shared_histogram1[i_bin]));
    }
    if (params.histogram_detail > 0 && shared_histogram2[i_bin] != 0)
    {
      atomicAdd(histogram2 + i_bin, static_cast<unsigned long long>(shared_histogram2[i_bin]));
    }
  }

  const float block_min = block_reduce(local_min, FloatMin{});
  const float block_max = block_reduce(local_max, FloatMax{});
  if (threadIdx.x == 0 && block_min <= block_max)
  {
    atomic_update(out_min_sigma, block_min, FloatMin{});
    atomic_update(out_max_sigma, block_max, FloatMax{});
  }
}
} // namespace

void gpu_snr_and_filters(const float *plane, const float *noise_map, const float *snr_cutoff, const float *flux_cutoff,
                         const size_t snr_cutoff_stride, const size_t flux_cutoff_stride, const bool *usable,
                         const float *median_noise, size_t n_pixels, const common::SnrFilterParams &params,
                         float *out_snr, const bool *const accept_mask, bool *image_mask,
                         unsigned long long *histogram0, unsigned long long *histogram1, unsigned long long *histogram2,
                         float *out_min_sigma, float *out_max_sigma, IslandLabel *labels, cudaStream_t stream)
{
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");
  // 32-bit pixel indices in the kernel, with room for the grid stride past the end.
  BREIFAST_CHECK(n_pixels < (std::size_t{1} << 31), "the plane has fewer than 2^31 pixels");
  BREIFAST_CHECK(params.max_sigma_bin > 0, "max_sigma_bin is positive");
  BREIFAST_CHECK(median_noise != nullptr, "the median noise is given");
  BREIFAST_CHECK(snr_cutoff_stride == 0 || snr_cutoff_stride == n_pixels,
                 "the SNR cutoff maps are n_pixels apart, or shared");
  BREIFAST_CHECK(flux_cutoff_stride == 0 || flux_cutoff_stride == n_pixels,
                 "the flux cutoff maps are n_pixels apart, or shared");
  BREIFAST_CHECK(params.histogram_detail <= 1 || (histogram0 != nullptr && histogram1 != nullptr),
                 "histograms 0 and 1 are given when histogram_detail is above 1");
  BREIFAST_CHECK(params.histogram_detail <= 0 || histogram2 != nullptr,
                 "histogram 2 is given when histogram_detail is above 0");

  if (histogram0 != nullptr)
  {
    CHECK_GPU(cudaMemsetAsync(histogram0, 0, sizeof(unsigned long long) * 2 * params.max_sigma_bin, stream));
  }
  if (histogram1 != nullptr)
  {
    CHECK_GPU(cudaMemsetAsync(histogram1, 0, sizeof(unsigned long long) * 2 * params.max_sigma_bin, stream));
  }
  if (histogram2 != nullptr)
  {
    CHECK_GPU(cudaMemsetAsync(histogram2, 0, sizeof(unsigned long long) * 2 * params.max_sigma_bin, stream));
  }
  launch(min_max_init, 1, 1, stream, out_min_sigma, out_max_sigma);
  // Dynamic shared memory: the block's three histograms, 2 * max_sigma_bin 32-bit bins each.
  const auto shared_bytes = 3 * 2 * static_cast<std::size_t>(params.max_sigma_bin) * sizeof(unsigned int);
  const auto grid =
      static_cast<unsigned int>(std::min<std::size_t>((n_pixels + block_size - 1) / block_size, snr_max_blocks));
  snr_and_filters<<<grid, block_size, shared_bytes, stream>>>(
      plane, noise_map, snr_cutoff, flux_cutoff, snr_cutoff_stride, flux_cutoff_stride, usable, median_noise, n_pixels,
      params, out_snr, accept_mask, image_mask, histogram0, histogram1, histogram2, out_min_sigma, out_max_sigma,
      labels);
  CHECK_GPU(cudaGetLastError());
}

} // namespace breifast::gpu