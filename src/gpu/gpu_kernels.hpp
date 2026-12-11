#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/island_label.hpp"
#include "common/snr_filter_params.hpp"
#include "gpu_runtime.hpp"

/**
 * \file gpu_kernels.hpp
 * \brief Host-side interface of the GPU kernels: the launch wrappers and the scratch they reuse.
 */
namespace breifast::gpu
{
using common::IslandLabel;

/**
 * \brief Initial label of a pixel outside the mask, before gpu_label_islands.
 *
 * A pixel inside the mask starts at its flat index.
 */
constexpr IslandLabel background_label = ~0U;

/**
 * \brief Device scratch of gpu_median and gpu_median_abs.
 *
 * The digit histogram, then the radix-select state (count below the prefix, prefix, coverage), the largest key below
 * the prefix, the count of blocks done with the current pass and the count of NaNs (gpu_nanmedian).
 */
struct MedianScratch
{
  static constexpr std::size_t histogram_bins = 2048;
  DeviceVector<std::uint32_t> words{histogram_bins + 6};
};

/**
 * \brief Device scratch of gpu_label_islands.
 *
 * The per-pixel root ranks and the temporary storage of the rank scan (cub::DeviceScan).
 */
struct LabelScratch
{
  /**
   * \brief Grows every array for a plane of `n_pixels`; the contents are unspecified after growing.
   *
   * Defined in gpu_islands.cu, where CUB is available.
   *
   * \param n_pixels  number of pixels of the plane
   */
  void ensure(std::size_t n_pixels);

  DeviceVector<IslandLabel> root_ranks;
  DeviceVector<std::byte> scan_storage;
};

/**
 * \brief Blocks per stamp of the multi-block stamp kernels (donut median, abs extreme, donut std).
 */
inline constexpr unsigned int stamp_blocks = 64;

/**
 * \brief Device scratch of gpu_stamp_abs_extreme for one island.
 */
struct StampExtremeState
{
  float min[stamp_blocks]; ///< min over each block's pixels
  float max[stamp_blocks]; ///< max over each block's pixels
  std::uint32_t done;      ///< blocks done
};

/**
 * \brief Device scratch of gpu_donut_std for one island.
 */
struct DonutStandardDeviationState
{
  double sum[stamp_blocks];          ///< sum of the nonzero pixels of each block
  double sum_squares[stamp_blocks];  ///< sum of their squares
  std::uint32_t count[stamp_blocks]; ///< their count
  std::uint32_t done;                ///< blocks done
};

/**
 * \brief Device scratch of gpu_donut_median_abs for one island.
 */
struct DonutMedianState
{
  std::uint32_t histogram[MedianScratch::histogram_bins]; ///< digit histogram of the current pass
  std::uint32_t select[3]; ///< below, prefix, coverage: the radix-select state, in finish_radix_pass's order
  std::uint32_t lower_max; ///< largest key below the prefix
  std::uint32_t done;      ///< blocks done with the current pass
  std::uint32_t count;     ///< nonzero pixels of the stamp, the median's n
};

/**
 * \brief Device scratch of gpu_label_stats, gpu_island_boost, gpu_donut_median_abs, gpu_stamp_abs_extreme and
 * gpu_donut_std.
 *
 * The per-island reduction keys and partial results.
 */
struct IslandScratch
{
  /**
   * \brief Grows every array to hold `n_islands` islands; the contents are unspecified after growing.
   *
   * \param n_islands  number of islands the arrays must hold
   */
  void ensure(std::size_t n_islands)
  {
    value_keys.ensure(n_islands);
    local_noise_max.ensure(n_islands);
    sizes.ensure(n_islands);
    boost_keys.ensure(n_islands + 1); // indexed by label, 1..n_islands
    donut_median.ensure(n_islands);
    stamp_extreme.ensure(n_islands);
    donut_standard_deviation.ensure(n_islands);
  }

  DeviceVector<unsigned long long> value_keys;
  DeviceVector<float> local_noise_max;
  DeviceVector<unsigned int> sizes;
  DeviceVector<unsigned long long> boost_keys;
  DeviceVector<DonutMedianState> donut_median;
  DeviceVector<StampExtremeState> stamp_extreme;
  DeviceVector<DonutStandardDeviationState> donut_standard_deviation;
};

/**
 * \brief OR of the accept masks of the usable channels of `[band_start, band_stop)`, and whether any pixel ends up
 *        true: the GPU or_accept_masks.
 *
 * All pointers are device pointers. The work is enqueued on `stream` and the call returns before it finishes.
 *
 * \param accept_mask         `[n_channels, n_pixels]` bools, channel major.
 * \param accept_mask_stride  Elements between two channels of `accept_mask` (0 for one mask shared by all channels).
 * \param n_pixels            `Y * X` of one channel.
 * \param band_start          First channel of the band.
 * \param band_stop           One past the last channel of the band, `band_start < band_stop`.
 * \param out_mask            [out] `[n_pixels]` bools, true where any usable channel of the band is true (all false
 *                            when the band has no usable channel).
 * \param out_any             [out] One int, nonzero when any pixel of `out_mask` is true. Written by this call, no
 *                            host read-back.
 * \param usable              One flag per channel, indexed by the absolute channel, or `nullptr` to use every channel.
 * \param stream              Stream the work is enqueued on.
 */
void gpu_mask_or(const bool *accept_mask, size_t accept_mask_stride, size_t n_pixels, std::int32_t band_start,
                 std::int32_t band_stop, bool *out_mask, int *out_any, const bool *usable = nullptr,
                 cudaStream_t stream = nullptr);

/**
 * \brief Weighted band image: `out[p] = Σ_c cube[c,p]*weights[c]*inv_weights_sum - Σ_c mean[c,p]*inv_band_size`.
 *
 * `inv_weights_sum = 1 / Σ_c weights[c]` over the band, summed by the kernel in channel order like the host
 * std::accumulate. Also gpu_median_abs() of the band image, times `scale`: the band image's kernel is its first pass.
 * Device pointers. `mean_image` may be `nullptr`, then the second sum is skipped. Work is enqueued on `stream`.
 *
 * \param cube            `[n_channels, n_pixels]` floats, channel major.
 * \param weights         One weight per channel, indexed by the absolute channel.
 * \param mean_image      `[n_channels, n_pixels]` floats, or `nullptr`.
 * \param out_plane       [out] `[n_pixels]` floats, written completely.
 * \param n_pixels        `Y * X` of one channel.
 * \param band_start      First channel of the band.
 * \param band_stop       One past the last channel of the band.
 * \param inv_band_size   Factor of the mean image sum, `1 / (band_stop - band_start)`.
 * \param out_median_abs  [out] One device float.
 * \param scale           Multiplier applied to the median of the band image before writing it.
 * \param scratch         [in,out] Scratch of the median.
 * \param stream          Stream the work is enqueued on.
 */
void gpu_weighted_band_image(const float *cube, const float *weights, const float *mean_image, float *out_plane,
                             size_t n_pixels, std::int32_t band_start, std::int32_t band_stop, float inv_band_size,
                             float *out_median_abs, float scale, MedianScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief The run's spectral-variance accumulators, which gpu_spectral_variance_moments adds a plane into: the device
 *        copy of the CPU VarianceAccumulators, with the run's pb_var sums.
 */
struct GpuVarianceAccumulators
{
  double *sum2 = nullptr;               ///< [n_pixels] += the plane's sum of v^2
  double *sum3 = nullptr;               ///< [n_pixels] += the plane's sum of v^3
  double *sum4 = nullptr;               ///< [n_pixels] += the plane's sum of v^4
  std::int64_t *counts = nullptr;       ///< [n_pixels] += n_usable
  double *max2 = nullptr;               ///< [n_slots, n_pixels] nanmax with the plane's sum of v^2
  double *max4 = nullptr;               ///< [n_slots, n_pixels] nanmax with the plane's sum of v^4
  std::size_t n_slots = 0;              ///< number of slots of max2 and max4
  double *band_squares = nullptr;       ///< [n_channels, n_pixels] += v^2 of each usable channel (the pb_var_sum)
  std::int64_t n_usable = 0;            ///< usable channels of the plane; when 0, the fields above are left as they are
  const double *inv_var = nullptr;      ///< [n_pixels] the plane's inverse variance, or nullptr not to add it
  const double *model_excess = nullptr; ///< [n_pixels] the plane's model excess, given with inv_var
  double *inv_var_sum = nullptr;        ///< [n_pixels] += inv_var (the run's spinvvar_sum)
  double *model_excess_sum = nullptr;   ///< [n_pixels] += model_excess (the run's spmodel_sum)
};

/**
 * \brief Per-pixel sums of the second, third and fourth powers over the valid channels.
 *
 * `out_sum_k[p] = Σ over channels c with nonzero_channels[c] of cube[c, p]^k`, k = 2, 3, 4. Device pointers. Channels
 * flagged false are skipped without being read, unless `out_band_squares` is given. With `accumulators`, the sums are
 * also added into the run's accumulators, as the CPU add_variance_moments_into and add_squares_into; planes added into
 * the same accumulators must not run at the same time. The work is enqueued on `stream`.
 *
 * \param cube              `[n_channels, n_pixels]` floats, channel major.
 * \param nonzero_channels  One flag per channel, indexed by the absolute channel.
 * \param out_sum2          [out] `[n_pixels]` floats, written completely, or `nullptr` to skip.
 * \param out_sum3          [out] `[n_pixels]` floats, written completely, or `nullptr` to skip.
 * \param out_sum4          [out] `[n_pixels]` floats, written completely, or `nullptr` to skip.
 * \param n_pixels          `Y * X` of one channel.
 * \param n_channels        Number of channels of `cube`.
 * \param out_band_squares  [out] `[n_channels, n_pixels]` v^2 of every channel, the skipped ones included, or `nullptr`
 *                          to skip (the CPU's out_band_squares).
 * \param accumulators      [in,out] The run's accumulators, or `nullptr` not to add.
 * \param stream            Stream the work is enqueued on.
 */
void gpu_spectral_variance_moments(const float *cube, const bool *nonzero_channels, float *out_sum2, float *out_sum3,
                                   float *out_sum4, size_t n_pixels, std::int32_t n_channels,
                                   float *out_band_squares = nullptr,
                                   const GpuVarianceAccumulators *accumulators = nullptr,
                                   cudaStream_t stream = nullptr);

/**
 * \brief The image of a spectron band slice, and whether any of its pixels is nonzero.
 *
 * A single-channel band is its channel. A wider band is the weighted mean of its usable channels:
 * `out[p] = sum_c cube[c, p] * weights[c] * inv_weights_sum`, c over the usable channels in order, with the rounding of
 * the CPU's weighted_band_image without a mean image. Device pointers. The work is enqueued on `stream`.
 *
 * \param cube             `[n_channels]` channels of `n_pixels` floats, `cube_stride` floats apart.
 * \param cube_stride      Floats between the starts of two channels.
 * \param weights          One weight per channel, indexed by the absolute channel (unused for a single channel).
 * \param usable           One flag per channel, indexed by the absolute channel (unused for a single channel); a wider
 *                         band needs at least one usable channel.
 * \param n_pixels         Pixels of one channel, positive.
 * \param band_start       First channel of the band.
 * \param band_stop        One past the last channel of the band, `band_start < band_stop`.
 * \param inv_weights_sum  1 / the sum of the weights of the band's usable channels.
 * \param out_plane        [out] `[n_pixels]` floats, written completely.
 * \param out_any_nonzero  [out] One int, nonzero when a pixel of `out_plane` is not 0 (NaN counts as nonzero).
 * \param stream           Stream the work is enqueued on.
 */
void gpu_slice_image(const float *cube, size_t cube_stride, const float *weights, const bool *usable, size_t n_pixels,
                     std::int32_t band_start, std::int32_t band_stop, float inv_weights_sum, float *out_plane,
                     int *out_any_nonzero, cudaStream_t stream = nullptr);

/**
 * \brief Subtracts from a spectron slice image the mean of its band's usable mean images.
 *
 * `plane[p] -= mean`, with `mean` the CPU's band_mean: the usable channels of `mean_image` added in order in double,
 * times 1 / their number, rounded to float. For a single-channel band this is the channel's own mean image. Device
 * pointers. The work is enqueued on `stream`.
 *
 * \param mean_image         `[n_channels]` mean images of `n_pixels` floats, `mean_image_stride` floats apart.
 * \param mean_image_stride  Floats between two channels of `mean_image` (0 for one image shared by all channels).
 * \param usable             One flag per channel, indexed by the absolute channel; the band needs a usable channel.
 * \param n_pixels           Pixels of one channel, positive.
 * \param band_start         First channel of the band.
 * \param band_stop          One past the last channel of the band, `band_start < band_stop`.
 * \param plane              [in,out] `[n_pixels]` floats, the slice image.
 * \param stream             Stream the work is enqueued on.
 */
void gpu_subtract_band_mean(const float *mean_image, size_t mean_image_stride, const bool *usable, size_t n_pixels,
                            std::int32_t band_start, std::int32_t band_stop, float *plane,
                            cudaStream_t stream = nullptr);

/**
 * \brief Whether each channel holds a finite value: the GPU any_finite, once per channel.
 *
 * Device pointers. The flags are zeroed, then set on the stream; the call returns before the work finishes.
 *
 * \param cube            `[n_channels]` channels of `n_pixels` floats, `channel_stride` floats apart.
 * \param channel_stride  Floats between the starts of two channels, at least `n_pixels`.
 * \param n_pixels        Pixels of one channel, positive.
 * \param n_channels      Number of channels, positive.
 * \param out_flags       [out] `[n_channels]` ints, nonzero for a channel with a finite value.
 * \param stream          Stream the work is enqueued on.
 */
void gpu_any_finite_per_channel(const float *cube, size_t channel_stride, size_t n_pixels, std::int32_t n_channels,
                                int *out_flags, cudaStream_t stream = nullptr);

/**
 * \brief Linearly polarized intensity (Stokes P): `out[i] = sqrt(q[i]^2 + u[i]^2)`, the GPU linear_polarized_intensity.
 *
 * Computed as `sqrt(fma(q, q, u * u))`, the FMA g++ makes of the CPU expression, so that both give the same float.
 * Device pointers. `out` may be `q`, to form P in place of Q. The work is enqueued on `stream`.
 *
 * \param q         `[n_values]` Stokes Q values.
 * \param u         `[n_values]` Stokes U values.
 * \param out       [out] `[n_values]` floats, written completely.
 * \param n_values  Number of values, positive: a whole channel cube or one plane.
 * \param stream    Stream the work is enqueued on.
 */
void gpu_linear_polarized_intensity(const float *q, const float *u, float *out, size_t n_values,
                                    cudaStream_t stream = nullptr);

/**
 * \brief Noise map: `out[p] = sqrt(base[p]^2 + selfnoise_scale * selfnoise_offset[p] + dde_scale * dde_noise[p])`.
 *
 * `base[p] = max(rms[p], *base_noise)` with an RMS map, where `base_noise` is the RMS floor; `rms == nullptr` gives
 * `base[p] = *base_noise` for every pixel. Also the median of the noise map, as gpu_median() computes it: the noise
 * map's kernel is its first pass. Device pointers; the work is enqueued on `stream`.
 *
 * \param rms               `[n_pixels]` floats, or `nullptr`.
 * \param base_noise        One device float.
 * \param selfnoise_offset  `[n_pixels]` floats, the self-noise term scaled by `selfnoise_scale`.
 * \param dde_noise         `[n_pixels]` floats, the DDE noise term scaled by `dde_scale`.
 * \param selfnoise_scale   Factor of `selfnoise_offset`.
 * \param dde_scale         Factor of `dde_noise`.
 * \param out_noise_map     [out] `[n_pixels]` floats, written completely.
 * \param n_pixels          Number of pixels of the plane.
 * \param out_median        [out] One device float.
 * \param scratch           [in,out] Scratch of the median.
 * \param stream            Stream the work is enqueued on.
 */
void gpu_combine_noise_map(const float *rms, const float *base_noise, const float *selfnoise_offset,
                           const float *dde_noise, float selfnoise_scale, float dde_scale, float *out_noise_map,
                           size_t n_pixels, float *out_median, MedianScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief The terms of a spectron noise map besides the base noise: the CPU NoiseTerms, with device pointers.
 *
 * `noise = sqrt((1 + noise_floor_excess) * base^2 + selfnoise_scale * selfnoise_offset + dde_scale * dde_noise +
 * model_term) * scale`, where `model_term` is `sum_k band_coefficients[k] * band_models[k]` when `n_bands > 0`, else
 * `model`, or 0 when `model` is nullptr. The first three terms are added in float, the model term is summed in double,
 * and the square root is taken in double.
 */
struct GpuNoiseTerms
{
  const float *selfnoise_offset = nullptr;   ///< [n_pixels] self-noise offset map
  float selfnoise_scale = 0;                 ///< factor of `selfnoise_offset`
  const float *dde_noise = nullptr;          ///< [n_pixels] direction-dependent-effects noise map
  float dde_scale = 0;                       ///< factor of `dde_noise`
  const float *model = nullptr;              ///< [n_pixels] noise-model image, or nullptr
  const float *band_models = nullptr;        ///< [n_bands, n_pixels] per-band noise models of the slice
  size_t band_models_stride = 0;             ///< elements between two bands of `band_models`
  std::int32_t n_bands = 0;                  ///< bands of `band_models`, 0 to use `model`
  const double *band_coefficients = nullptr; ///< [n_bands] w_k^2 / (sum w)^2; 0 for a band that is not usable
  const float *scale = nullptr;              ///< [n_pixels] final factor of the noise map, or nullptr for 1
  double noise_floor_excess = 0.;            ///< the base noise squared is multiplied by 1 + noise_floor_excess
};

/**
 * \brief Per-pixel sums of the inverse variance of single-band slices: the CPU InverseVarianceSums, with device
 *        pointers.
 *
 * iv = 1 / base^2 (float) where the noise map is non-zero and finite and base > 0, else 0.
 */
struct GpuInverseVarianceSums
{
  double *inverse_variance = nullptr; ///< [n_pixels] += iv
  double *model_excess = nullptr;     ///< [n_pixels] += iv * (selfnoise term + dde term + noise-model term)
  double *channel_ivar = nullptr;     ///< [n_pixels] += iv, atomically: the slice's pb_ivar channel; or nullptr
};

/**
 * \brief Noise map of a spectron slice, as the CPU combine_noise_map_rms / combine_noise_map_constant, and its median
 *        over the pixels that are not NaN.
 *
 * `base[p] = max(rms[p], *base_noise)` with an RMS map, where `base_noise` is the RMS floor; `rms == nullptr` gives
 * `base[p] = *base_noise` (the global MAD) for every pixel. With `sums`, also adds each pixel's inverse variance to
 * them. The noise map's kernel is the first pass of the median, as gpu_nanmedian() computes it. Device pointers; the
 * work is enqueued on `stream`.
 *
 * \param rms            `[n_pixels]` floats, or `nullptr`.
 * \param base_noise     One device float.
 * \param terms          The other terms of the noise map.
 * \param sums           [in,out] The inverse-variance sums to add to (single-band slices), or `nullptr`.
 * \param out_noise_map  [out] `[n_pixels]` floats, written completely.
 * \param n_pixels       Number of pixels of the plane.
 * \param out_median     [out] One device float: NaN when every pixel of the noise map is NaN.
 * \param scratch        [in,out] Scratch of the median.
 * \param stream         Stream the work is enqueued on.
 */
void gpu_spectron_noise_map(const float *rms, const float *base_noise, const GpuNoiseTerms &terms,
                            const GpuInverseVarianceSums *sums, float *out_noise_map, size_t n_pixels,
                            float *out_median, MedianScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief SNR and mask cascade of one band, fused.
 *
 * `snr`, the four cumulative masks, the histogram counts and the SNR min/max over the accepted pixels, in one pass over
 * the plane.
 *
 * `out_snr[p] = plane[p] / noise_map[p]` where the noise is nonzero and finite, else 0. `image_mask` is refined in
 * place through four cumulative stages per pixel: valid noise, `|snr| >= mean of snr_cutoff over the band` (when
 * given), `|plane| >= mean of flux_cutoff over the band` (when given),
 * `noise_map <= median_noise * reject_noise_threshold` (when the threshold is nonzero); the final value is
 * `|snr| >= threshold` of the pixels that passed. Device pointers; `snr_cutoff` and `flux_cutoff` may be `nullptr` for
 * no cutoff, and are indexed `[c * cutoff_stride + p]` for `c` in `[band_start, band_stop)`. With `usable`, the cutoff
 * means are over the usable channels of the band only, which must hold one. The work is enqueued on `stream`; the
 * summary lands in `out_min_sigma`/`out_max_sigma`.
 *
 * \param plane         `[n_pixels]` floats, the band image.
 * \param noise_map     `[n_pixels]` floats, the band's noise map.
 * \param snr_cutoff    `[n_channels, cutoff_stride]` floats, or `nullptr` for no SNR cutoff.
 * \param flux_cutoff   `[n_channels, cutoff_stride]` floats, or `nullptr` for no flux cutoff.
 * \param cutoff_stride Elements between two channels of the cutoff maps: `n_pixels`, or 0 for one map shared by every
 *                      channel.
 * \param usable        `[n_channels]` flags of the channels the cutoff means take, or `nullptr` for every channel of
 *                      the band (then `params.inv_band_size` is the factor of the means).
 * \param median_noise  One device float, the noise-map median that scales `reject_noise_threshold`.
 * \param n_pixels      Number of pixels of the plane.
 * \param params        scalars, see `SnrFilterParams`; `max_sigma_bin` sets the histogram length
 *                      `2 * max_sigma_bin`. The GPU path takes `median_noise` from the device pointer, not from
 *                      `params.median_noise`.
 * \param out_snr       [out] `[n_pixels]` floats, written completely.
 * \param accept_mask   `[n_pixels]` bools, the mask the cascade starts from.
 * \param image_mask    [in,out] `[n_pixels]` bools, AND-ed in place, written completely.
 * \param histogram0    [out] `2 * max_sigma_bin` counts under the first mask (only when `histogram_detail > 1`).
 *                      Every non-null histogram is zeroed on every call, including the ones this band does not
 *                      fill, matching the CPU.
 * \param histogram1    [out] `2 * max_sigma_bin` counts under the second mask (only when `histogram_detail > 1`).
 * \param histogram2    [out] `2 * max_sigma_bin` counts under the third mask when `histogram_detail > 0`.
 * \param out_min_sigma  [out] One float; `+inf` when no pixel passes the third mask.
 * \param out_max_sigma  [out] One float; `lowest` when no pixel passes the third mask.
 * \param labels        [out] `[n_pixels]`, written completely: the initial labels of gpu_label_islands for
 *                      `image_mask`.
 * \param stream        Stream the work is enqueued on.
 */
void gpu_snr_and_filters(const float *plane, const float *noise_map, const float *snr_cutoff, const float *flux_cutoff,
                         size_t cutoff_stride, const bool *usable, const float *median_noise, size_t n_pixels,
                         const common::SnrFilterParams &params, float *out_snr, const bool *accept_mask,
                         bool *image_mask, unsigned long long *histogram0, unsigned long long *histogram1,
                         unsigned long long *histogram2, float *out_min_sigma, float *out_max_sigma,
                         IslandLabel *labels, cudaStream_t stream = nullptr);

/**
 * \brief Local RMS noise map: a sliding `boxsize x boxsize` window over `plane`, edge-corrected, square root of the
 * mean of `plane^2` over the window's finite pixels; 0 for a window without a finite pixel, as the CPU rms_noise_map.
 *
 * Box sums from the 2D prefixes of `plane^2` and of the count of finite pixels, computed by parts of the image (each
 * part's outputs plus the box's reach) so that a part's prefix stays in L2. Also gpu_median() of the RMS map. Device
 * pointers; the work is enqueued on `stream`. `boxsize <= 0` is treated as 1. Throws std::invalid_argument for a box
 * check_gpu_rms_box() rejects.
 *
 * \param plane          `[n_y, n_x]` floats, row major.
 * \param n_y            Number of rows.
 * \param n_x            Row width.
 * \param boxsize        Side of the window.
 * \param scratch        [in,out] Caller scratch of gpu_rms_noise_map_scratch_size() doubles, overwritten.
 * \param out_rms        [out] `[n_y, n_x]` floats, written completely.
 * \param out_median     [out] One device float.
 * \param median_scratch [in,out] Scratch of the median.
 * \param stream         Stream the work is enqueued on.
 */
void gpu_rms_noise_map(const float *plane, std::int32_t n_y, std::int32_t n_x, std::int32_t boxsize, double *scratch,
                       float *out_rms, float *out_median, MedianScratch &median_scratch, cudaStream_t stream = nullptr);

/**
 * \brief Doubles of scratch gpu_rms_noise_map() needs for a `[n_y, n_x]` plane and a box of `boxsize`.
 *
 * \param n_y      Number of rows.
 * \param n_x      Row width.
 * \param boxsize  Side of the window.
 * \return the number of doubles
 */
std::size_t gpu_rms_noise_map_scratch_size(std::int32_t n_y, std::int32_t n_x, std::int32_t boxsize);

/**
 * \brief Throws std::invalid_argument unless gpu_rms_noise_map() takes a box of `boxsize` on a `[n_y, n_x]` plane.
 *
 * On a plane with a side over 2048, boxes of at most 513: a part of the map spans its 1536 outputs plus the reach of
 * their boxes, and at most 64 tiles of 32 per side.
 *
 * \param n_y      Number of rows.
 * \param n_x      Row width.
 * \param boxsize  Side of the window.
 */
void check_gpu_rms_box(std::int32_t n_y, std::int32_t n_x, std::int32_t boxsize);

/**
 * \brief Exact median of `values`, numpy semantics: odd `n` picks rank `n/2`, even `n` averages ranks `n/2 - 1` and
 * `n/2`.
 *
 * Order-preserving key, four MSB-first byte passes with a device-wide 256-bin digit histogram, then a scan of the bins
 * per pass. Device pointers; the work is enqueued on `stream`. `n` must be greater than 0.
 *
 * \param values      `[n]` floats, read only.
 * \param n           Number of values.
 * \param out_median  [out] One float, written by this call.
 * \param scratch     [in,out] Reused by every call on the same stream; each call resets the parts it reads.
 * \param stream      Stream the work is enqueued on.
 */
void gpu_median(const float *values, size_t n, float *out_median, MedianScratch &scratch,
                cudaStream_t stream = nullptr);

/**
 * \brief Exact median of `|values|`, the global MAD input.
 *
 * Same as gpu_median() on the absolute values.
 *
 * \param values      `[n]` floats, read only.
 * \param n           Number of values.
 * \param out_median  [out] One float, written by this call.
 * \param scale       Multiplier applied to the median before writing it.
 * \param scratch     [in,out] Scratch of the median, as for gpu_median().
 * \param stream      Stream the work is enqueued on.
 */
void gpu_median_abs(const float *values, size_t n, float *out_median, float scale, MedianScratch &scratch,
                    cudaStream_t stream = nullptr);

/**
 * \brief Exact median of the values that are not NaN, as np.nanmedian: the GPU radix_nanmedian_of.
 *
 * Same as gpu_median() on the values left after the NaNs; NaN when every value is NaN.
 *
 * \param values      `[n]` floats, read only.
 * \param n           Number of values.
 * \param out_median  [out] One float, written by this call.
 * \param scratch     [in,out] Scratch of the median, as for gpu_median().
 * \param stream      Stream the work is enqueued on.
 */
void gpu_nanmedian(const float *values, size_t n, float *out_median, MedianScratch &scratch,
                   cudaStream_t stream = nullptr);

/**
 * \brief Exact median of `|values|` over the values that are not NaN, as np.nanmedian(np.abs(values)): the GPU
 *        radix_nanmedian_of_abs.
 *
 * \param values      `[n]` floats, read only.
 * \param n           Number of values.
 * \param out_median  [out] One float, written by this call: NaN when every value is NaN.
 * \param scale       Multiplier applied to the median before writing it.
 * \param scratch     [in,out] Scratch of the median, as for gpu_median().
 * \param stream      Stream the work is enqueued on.
 */
void gpu_nanmedian_abs(const float *values, size_t n, float *out_median, float scale, MedianScratch &scratch,
                       cudaStream_t stream = nullptr);

/**
 * \brief Where each island's stamp is read from.
 *
 * The (2 * radius + 1)^2 window of `plane` centred on the island's peak, read in place (device Stamp,
 * gpu_device_utils.cuh). A cell outside the plane reads 0, and so does a cell of the central (2 * inner_half + 1)^2 box
 * when inner_half >= 0 (clipped to radius); inner_half < 0 keeps the centre.
 */
struct StampWindows
{
  const float *plane = nullptr; ///< [n_y, n_x], row major
  std::int32_t n_y = 0;
  std::int32_t n_x = 0;
  const std::int64_t *peak_y = nullptr; ///< [n_islands]
  const std::int64_t *peak_x = nullptr; ///< [n_islands]
  std::int32_t radius = 0;
  std::int32_t inner_half = -1;
};

/**
 * \brief Scaled median absolute value of the nonzero pixels of each stamp: the `lmad` of stamp_donut_stats.
 *
 * Each stamp is spread over stamp_blocks consecutive blocks. Three radix select passes over the stamp's nonzero pixels
 * find the median of `abs(value)` (the even-count average of the two middle ranks), and the call writes
 * `scale * median`, or 0 when the stamp has no nonzero pixel. Device pointers; the work is enqueued on `stream`.
 *
 * \param stamps     The stamp of each island.
 * \param n_islands  Number of islands, at least 1.
 * \param scale      Multiplier applied to the median, `1.4826` for the donut.
 * \param out_lmad   [out] `[n_islands]` floats, written.
 * \param scratch    [in,out] Grown to `n_islands` islands by IslandScratch::ensure.
 * \param stream     Stream the work is enqueued on.
 */
void gpu_donut_median_abs(const StampWindows &stamps, IslandLabel n_islands, float scale, float *out_lmad,
                          IslandScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief Population standard deviation of the nonzero pixels of each stamp: the `stddev` of stamp_donut_stats.
 *
 * stamp_blocks blocks per stamp each reduce `sum` and `sumsq` in double over the nonzero pixels of their share; the
 * last block of a stamp merges the partials in block order and, over the `m` nonzero pixels, writes
 * `sqrt(sumsq/m - (sum/m)^2)`, or 0 when the stamp has no nonzero pixel. Population (divide by `m`), matching
 * `xt::stddev`. Device pointers; the work is enqueued on `stream`.
 *
 * \param stamps     The stamp of each island.
 * \param n_islands  Number of islands, at least 1.
 * \param out_std    [out] `[n_islands]` floats, written.
 * \param scratch    [in,out] Per-island partials, grown to at least `n_islands` (IslandScratch::ensure).
 * \param stream     Stream the work is enqueued on.
 */
void gpu_donut_std(const StampWindows &stamps, IslandLabel n_islands, float *out_std, IslandScratch &scratch,
                   cudaStream_t stream = nullptr);

/**
 * \brief `max(|min|, |max|)` over each stamp, the local-noise extreme of stamp_abs_extreme.
 *
 * stamp_blocks blocks per stamp each reduce min and max over their share of the pixels; the last block of a stamp
 * merges the partials in block order and combines them into one number per stamp. NaN pixels are ignored, and a stamp
 * with no other value gives `FLT_MAX`. Device pointers; the work is enqueued on `stream`.
 *
 * \param stamps       The stamp of each island.
 * \param n_islands    Number of islands, at least 1.
 * \param out_extreme  [out] `[n_islands]` floats, written.
 * \param scratch      [in,out] Per-island partials, grown to at least `n_islands` (IslandScratch::ensure).
 * \param stream       Stream the work is enqueued on.
 */
void gpu_stamp_abs_extreme(const StampWindows &stamps, IslandLabel n_islands, float *out_extreme,
                           IslandScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief Reduced chi2 of each stamp against the beam kernel, over the nonzero stamp pixels.
 *
 * One block per stamp. `scale = sum(stamp) / kernel_sum` over the whole stamp, then
 * `sum((stamp[i] - scale * kernel[i])^2) / (adjacent_noise^2 * count)` over the nonzero pixels, and 0 when there is no
 * nonzero pixel or `adjacent_noise` is 0. `adjacent_noise` is computed on the fly as
 * `stamp_extreme[i] * inv_max_to_std_ratio`. Device pointers; the work is enqueued on `stream`.
 *
 * \param stamps               The beam stamp of each island, `radius` the beam halfsize.
 * \param kernel               `[(2 * radius + 1)^2]` floats, the band's beam kernel, shared by every stamp.
 * \param kernel_sum           Sum of `kernel`, computed on the host (beam_kernel_sum).
 * \param n_islands            Number of islands, at least 1.
 * \param stamp_extreme        `[n_islands]` floats, the per-island `stamp_abs_extreme` values.
 * \param inv_max_to_std_ratio `1 / max_to_std_ratio_value`.
 * \param out_chi2             [out] `[n_islands]` floats, written.
 * \param stream               Stream the work is enqueued on.
 */
void gpu_stamp_beam_chi2(const StampWindows &stamps, const float *kernel, float kernel_sum, IslandLabel n_islands,
                         const float *stamp_extreme, float inv_max_to_std_ratio, float *out_chi2,
                         cudaStream_t stream = nullptr);

/**
 * \brief What gpu_stamp_psf_shape needs of a slice's beam: the device copy of the CPU PsfStampGeometry.
 */
struct PsfGeometry
{
  const std::uint8_t *region = nullptr;  ///< [w * w] PsfRegion of each stamp pixel, w = 2 * radius + 1
  const double *core_template = nullptr; ///< [w * w] beam Gaussian minus its mean over the core, 0 outside the core
  std::int32_t radius = 0;               ///< stamp half-width
  std::int32_t dilation_steps = 0;       ///< L1 steps within which an annulus pixel is near another island
  double core_template_sum2 = 0.;        ///< sum of `core_template^2`
  std::uint32_t n_core = 0;              ///< number of core pixels
};

/**
 * \brief Isolation and core correlation of each island: the CPU stamp_psf_shape.
 *
 * One block per island, island `i` carrying label `i + 1`. Its stamp is read from `stamps` and its neighbours from
 * `labels`. Device pointers; the work is enqueued on `stream`.
 *
 * \param stamps                        The PSF stamp of each island: `radius` the geometry's, no inner box.
 * \param labels                        `[n_y * n_x]` island labels from gpu_number_islands, `1..count`, 0 elsewhere.
 * \param flux                          `[n_islands]` floats, the plane value at each peak.
 * \param n_islands                     Number of islands, at least 1.
 * \param geometry                      The slice's geometry.
 * \param out_isolation                 [out] `[n_islands]` doubles, written.
 * \param out_isolation_without_others  [out] `[n_islands]` doubles, written.
 * \param out_core_correlation          [out] `[n_islands]` doubles, written.
 * \param stream                        Stream the work is enqueued on.
 */
void gpu_stamp_psf_shape(const StampWindows &stamps, const IslandLabel *labels, const float *flux,
                         IslandLabel n_islands, const PsfGeometry &geometry, double *out_isolation,
                         double *out_isolation_without_others, double *out_core_correlation,
                         cudaStream_t stream = nullptr);

/**
 * \brief The values of four maps at each island's peak: the `radius = 0` reads of the detection record.
 *
 * One thread per island. Device pointers; the work is enqueued on `stream`.
 *
 * \param plane              `[n_y, n_x]` floats, row major.
 * \param noise_map          `[n_y, n_x]` floats, row major.
 * \param rms_map            `[n_y, n_x]` floats, or null in the global MAD mode, which writes 0.
 * \param selfnoise_raw      `[n_y, n_x]` floats, row major.
 * \param n_x                Row width.
 * \param peak_y             `[n_islands]` peak row per island, inside the maps.
 * \param peak_x             `[n_islands]` peak column per island, inside the maps.
 * \param n_islands          Number of islands, at least 1.
 * \param flux               [out] `[n_islands]` floats, written.
 * \param noise_at_peak      [out] `[n_islands]` floats, written.
 * \param rms_at_peak        [out] `[n_islands]` floats, written.
 * \param selfnoise_at_peak  [out] `[n_islands]` floats, written.
 * \param stream             Stream the work is enqueued on.
 */
void gpu_gather_at_peaks(const float *plane, const float *noise_map, const float *rms_map, const float *selfnoise_raw,
                         std::int32_t n_x, const std::int64_t *peak_y, const std::int64_t *peak_x,
                         IslandLabel n_islands, float *flux, float *noise_at_peak, float *rms_at_peak,
                         float *selfnoise_at_peak, cudaStream_t stream = nullptr);

/**
 * \brief The reference sources of gpu_island_dipole, in pixel coordinates: the device copy of the CPU DipoleSources.
 */
struct GpuDipoleSources
{
  const double *x = nullptr;    ///< [n] column of each source
  const double *y = nullptr;    ///< [n] row of each source
  const double *flux = nullptr; ///< [n] flux of each source
  std::size_t n = 0;            ///< number of sources
};

/**
 * \brief Dipole measurement of each island: the CPU island_dipole.
 *
 * One thread per island. Islands without a source within `radius` get the CPU defaults: source flux 0, NaN mirror
 * ratio and separation. Device pointers; the work is enqueued on `stream`.
 *
 * \param plane            `[n_y, n_x]` floats, row major.
 * \param n_y              Number of rows.
 * \param n_x              Row width.
 * \param peak_y           `[n_islands]` peak row per island.
 * \param peak_x           `[n_islands]` peak column per island.
 * \param flux             `[n_islands]` floats, the plane value at each peak.
 * \param n_islands        Number of islands, at least 1.
 * \param sources          The reference sources.
 * \param radius           Largest distance to a source, in pixels.
 * \param out_source_flux  [out] `[n_islands]` doubles, written.
 * \param out_mirror_ratio [out] `[n_islands]` doubles, written.
 * \param out_separation   [out] `[n_islands]` doubles, written.
 * \param stream           Stream the work is enqueued on.
 */
void gpu_island_dipole(const float *plane, std::int32_t n_y, std::int32_t n_x, const std::int64_t *peak_y,
                       const std::int64_t *peak_x, const float *flux, IslandLabel n_islands,
                       const GpuDipoleSources &sources, double radius, double *out_source_flux,
                       double *out_mirror_ratio, double *out_separation, cudaStream_t stream = nullptr);

/**
 * \brief 4-connected components of `mask`: each island's root and rank, and the number of islands.
 *
 * A union-find: each true pixel joins its left and upper true neighbours by hooking the larger of their trees' roots
 * under the smaller, then every true pixel takes its root, its component's smallest flat index. The roots are then
 * ranked in raster order, `1..count`, into `scratch`. gpu_number_islands turns the roots into those ranks; it is a
 * separate call so that a plane without islands skips it. Device pointers; the work is enqueued on `stream`, so this
 * call does not synchronise it. `n_y * n_x` must be positive.
 *
 * \param mask       `[n_y * n_x]` bools, row major.
 * \param n_y        Number of rows.
 * \param n_x        Row width.
 * \param labels     [in,out] `[n_y * n_x]`: on entry the initial labels of `mask` (from gpu_snr_and_filters or
 *                   gpu_init_labels), on exit each true pixel's island root, background_label elsewhere.
 * \param out_count  [out] One IslandLabel, the number of islands.
 * \param scratch    [in,out] Grown to at least `n_y * n_x` pixels; on exit holds the rank of each root.
 * \param stream     Stream the work is enqueued on.
 */
void gpu_label_islands(const bool *mask, std::int32_t n_y, std::int32_t n_x, IslandLabel *labels,
                       IslandLabel *out_count, LabelScratch &scratch, cudaStream_t stream = nullptr);

/**
 * \brief Island labels from gpu_label_islands' roots.
 *
 * Each true pixel of `mask` gets its island's rank, `1..count` in raster order of each island's first pixel, and every
 * other pixel `0`. Device pointers; enqueued on `stream`.
 *
 * \param mask     `[n]` bools, the mask gpu_label_islands labelled.
 * \param n        Pixels, positive.
 * \param labels   [in,out] `[n]`: on entry the roots gpu_label_islands left, on exit the island labels.
 * \param scratch  The scratch gpu_label_islands filled.
 * \param stream   Stream the work is enqueued on.
 */
void gpu_number_islands(const bool *mask, size_t n, IslandLabel *labels, const LabelScratch &scratch,
                        cudaStream_t stream = nullptr);

/**
 * \brief Initial labels of gpu_label_islands for `mask`, cut at `|values| >= threshold` when `values` is given.
 *
 * The flat index where the (cut) mask is set, background_label elsewhere. With `values`, the cut mask
 * `mask && |values| >= threshold` (the CPU threshold_mask) is also written to `out_mask`, which may be `mask`.
 *
 * \param mask       `[n]` bools.
 * \param n          Number of pixels.
 * \param labels     [out] `[n]` labels, written completely.
 * \param values     `[n]` floats the mask is cut on, or `nullptr` for no cut.
 * \param threshold  The lowest `|value|` kept.
 * \param out_mask   [out] `[n]` bools, the cut mask, written completely when `values` is given; may be `mask`.
 * \param stream     Stream the work is enqueued on.
 */
void gpu_init_labels(const bool *mask, size_t n, IslandLabel *labels, const float *values = nullptr,
                     float threshold = 0.F, bool *out_mask = nullptr, cudaStream_t stream = nullptr);

/**
 * \brief Writes each kept island's value over its pixels: the CPU fill_island for every kept label.
 *
 * Pixels of a dropped island and background pixels are left as they are. Device pointers; enqueued on `stream`.
 *
 * \param labels           `[n]` island labels from gpu_number_islands, `1..count`, 0 elsewhere.
 * \param n                Number of pixels.
 * \param value_per_label  `[count]` floats, the value of label `l` at `l - 1`.
 * \param kept_per_label   `[count]` bools, whether label `l` (at `l - 1`) is written.
 * \param out              [in,out] `[n]` floats.
 * \param stream           Stream the work is enqueued on.
 */
void gpu_fill_islands(const IslandLabel *labels, size_t n, const float *value_per_label, const bool *kept_per_label,
                      float *out, cudaStream_t stream = nullptr);

/**
 * \brief Bounding boxes of the islands, an optional output of gpu_label_stats: the box of the CPU PeakInfo, ends
 *        exclusive.
 */
struct IslandBoxes
{
  std::int32_t *y_begin = nullptr; ///< [n_labels] first row
  std::int32_t *y_end = nullptr;   ///< [n_labels] one past the last row
  std::int32_t *x_begin = nullptr; ///< [n_labels] first column
  std::int32_t *x_end = nullptr;   ///< [n_labels] one past the last column
};

/**
 * \brief Per-label statistics of a labeled image: the `peak_per_label` outputs of the CPU label_islands() pass.
 *
 * For every label `1..n_labels`, over the pixels carrying that label:
 * - `island_size`: pixel count.
 * - `value`: largest `|image[p]|`, with the first pixel in raster order winning a tie.
 * - `peak_y`, `peak_x`: coordinates of that winning pixel.
 * - `out_local_noise`: largest `local_noise[p]`.
 * - `boxes`, when given: the rows and columns the label's pixels span.
 *
 * Device pointers. `labels` is compact, `0` for background, `1..n_labels` for islands. The work is enqueued on
 * `stream`. Every output is written for every label. A label with no pixel gets `value = -FLT_MAX`,
 * `out_local_noise = -FLT_MAX`, `peak_y = peak_x = 0`, `island_size = 0` and a box of zeros.
 *
 * \param labels           `[n_pixels]` compact labels, row major.
 * \param image            `[n_pixels]` floats whose absolute maximum defines the peak.
 * \param local_noise      `[n_pixels]` floats.
 * \param n_pixels         Number of pixels.
 * \param n_x              Row width, used to turn the peak flat index into `(peak_y, peak_x)`.
 * \param n_labels         Number of labels, at least 1.
 * \param value            [out] `[n_labels]` floats, written.
 * \param out_local_noise  [out] `[n_labels]` floats, written.
 * \param peak_y           [out] `[n_labels]` peak rows, written.
 * \param peak_x           [out] `[n_labels]` peak columns, written.
 * \param island_size      [out] `[n_labels]` pixel counts, written.
 * \param scratch          [in,out] Grown to at least `n_labels` islands.
 * \param boxes            [out] The bounding box of every label, written, or `nullptr` to skip.
 * \param stream           Stream the work is enqueued on.
 */
void gpu_label_stats(const IslandLabel *labels, const float *image, const float *local_noise, size_t n_pixels,
                     std::int32_t n_x, IslandLabel n_labels, float *value, float *out_local_noise, std::int64_t *peak_y,
                     std::int64_t *peak_x, unsigned int *island_size, IslandScratch &scratch,
                     const IslandBoxes *boxes = nullptr, cudaStream_t stream = nullptr);

/**
 * \brief Batched island boost.
 *
 * For every compact label `1..n_labels`, the largest-magnitude `flux_per_label[label - 1] / baseline_flux[p]` over the
 * pixels carrying that label, with the first pixel in raster order winning a tie and NaN ratios left out. Device
 * pointers. The work is enqueued on `stream`.
 *
 * \param labels_per_pixel  `[n_pixels]` labels, row major.
 * \param baseline_flux     `[n_pixels]` floats, row major.
 * \param n_pixels          Number of pixels.
 * \param n_labels          Number of labels, at least 1.
 * \param flux_per_label    `[n_labels]` floats, one numerator per label.
 * \param boost             [out] `[n_labels]` floats, written; NaN when a label has no pixel or only NaN ratios.
 * \param scratch           [in,out] Grown to at least `n_labels` islands.
 * \param stream            Stream the work is enqueued on.
 */
void gpu_island_boost(const IslandLabel *labels_per_pixel, const float *baseline_flux, size_t n_pixels,
                      IslandLabel n_labels, const float *flux_per_label, float *boost, IslandScratch &scratch,
                      cudaStream_t stream = nullptr);
} // namespace breifast::gpu
