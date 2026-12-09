#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace breifast::plane_lot::detail
{

/**
 * \brief ORs the accept masks of the usable channels of `[band_start, band_stop)`, and tells whether any pixel ends up
 * true.
 *
 * Copies the first usable channel into `out_mask` and ORs the others, so it writes `out_mask` completely (all false
 * when the band has no usable channel).
 *
 * \param accept_mask         `[n_channels, n_pixels]` bools, channel major
 * \param accept_mask_stride  elements between two channels of `accept_mask` (0 for one mask shared by all channels)
 * \param n_pixels     number of pixels per channel
 * \param band_start   first channel of the band
 * \param band_stop    one past the last channel of the band
 * \param out_mask     [out] `[n_pixels]` bools
 * \param usable       one flag per channel, indexed by the absolute channel, or empty to use every channel
 * \return true when any pixel of `out_mask` is true
 */
bool or_accept_masks(std::span<const bool> accept_mask, const size_t accept_mask_stride, const size_t n_pixels,
                     const std::int32_t band_start, const std::int32_t band_stop, std::span<bool> out_mask,
                     std::span<const bool> usable = {});

/**
 * \brief Weighted mean of the band's usable channels, minus their mean image when one is given.
 *
 * `out[p] = sum_c cube[c, p] * weights[c] * inv_weights_sum - sum_c mean_image[c, p] * inv_band_size`, c over the
 * usable channels of `[band_start, band_stop)`. The first usable channel assigns and the others add, and the mean term
 * follows each channel's value, so the rounding is the same as a per-pixel loop over the channels. Writes `out_plane`
 * completely.
 *
 * \param cube              `[n_channels, n_pixels]` values, channel major
 * \param cube_stride       elements between two channels of `cube`
 * \param weights           one weight per channel, indexed by the absolute channel
 * \param mean_image        `[n_channels, n_pixels]` values, or empty for no subtraction
 * \param mean_image_stride elements between two channels of `mean_image` (0 for one image shared by all channels)
 * \param n_pixels          number of pixels per channel
 * \param band_start        first channel of the band
 * \param band_stop         one past the last channel of the band
 * \param inv_weights_sum   1 / sum of the weights of the band's usable channels
 * \param inv_band_size     1 / number of usable channels of the band
 * \param out_plane         [out] `[n_pixels]` weighted band image
 * \param usable            one flag per channel, indexed by the absolute channel, or empty to use every channel; the
 *                          band needs at least one usable channel
 */
void weighted_band_image(std::span<const float> cube, const size_t cube_stride, std::span<const float> weights,
                         std::span<const float> mean_image, const size_t mean_image_stride, const size_t n_pixels,
                         const std::int32_t band_start, const std::int32_t band_stop, const float inv_weights_sum,
                         const float inv_band_size, std::span<float> out_plane, std::span<const bool> usable = {});

/**
 * \brief Mean over the usable channels of `[band_start, band_stop)` of a `[n_channels, n_pixels]` array.
 *
 * Adds the channels in order, in double, multiplies by 1 / number of usable channels, then rounds to float. Writes
 * `out` completely. Instantiated for float and double.
 *
 * \param band_array  `[n_channels, n_pixels]` values, channel major
 * \param band_stride elements between two channels of `band_array` (0 for one plane shared by all channels)
 * \param usable      one flag per channel, indexed by the absolute channel; the band needs at least one usable channel
 * \param n_pixels    number of pixels per channel
 * \param band_start  first channel of the band
 * \param band_stop   one past the last channel of the band
 * \param out         [out] `[n_pixels]` means
 */
template <typename T>
void band_mean(std::span<const T> band_array, const size_t band_stride, std::span<const bool> usable,
               const size_t n_pixels, const std::int32_t band_start, const std::int32_t band_stop,
               std::span<float> out);

/**
 * \brief Mean of the channels `[band_start, band_stop)` of a `[n_channels, n_pixels]` array, in float.
 *
 * `out[p] = (0 + a[band_start, p] + ... + a[band_stop - 1, p]) * inv_band_size`, added in channel order: the rounding
 * snr_and_filters had when it averaged the cutoff cubes itself. Writes `out` completely.
 *
 * \param band_array     `[n_channels, n_pixels]` values, channel major
 * \param n_pixels       number of pixels per channel
 * \param band_start     first channel of the band
 * \param band_stop      one past the last channel of the band
 * \param inv_band_size  1 / number of channels of the band
 * \param out            [out] `[n_pixels]` means
 */
void band_average(std::span<const float> band_array, const size_t n_pixels, const std::int32_t band_start,
                  const std::int32_t band_stop, const float inv_band_size, std::span<float> out);

/**
 * \brief Sum of `values[b]` over the usable bands of [band_start, band_stop), accumulated in float.
 *
 * \param values      one value per channel
 * \param usable      one flag per channel
 * \param band_start  first band of the slice
 * \param band_stop   one past the last band of the slice
 * \return the sum, 0 when no band is usable
 */
float usable_band_sum(std::span<const float> values, std::span<const bool> usable, std::int32_t band_start,
                      std::int32_t band_stop);

/**
 * \brief Sum of `values[b] * weights[b]` over the usable bands of [band_start, band_stop), accumulated in float.
 *
 * \param values      one value per channel
 * \param weights     one weight per channel
 * \param usable      one flag per channel
 * \param band_start  first band of the slice
 * \param band_stop   one past the last band of the slice
 * \return the sum, 0 when no band is usable
 */
float usable_band_weighted_sum(std::span<const float> values, std::span<const float> weights,
                               std::span<const bool> usable, std::int32_t band_start, std::int32_t band_stop);

/**
 * \brief Coefficients of the per-band noise models of a slice: `w_b^2 / (sum w)^2` over its usable bands.
 *
 * Sums in double. A band that is not usable gets 0, and every band gets 0 when the usable weights sum to 0.
 *
 * \param weights     one weight per channel
 * \param usable      one flag per channel
 * \param band_start  first band of the slice
 * \param band_stop   one past the last band of the slice
 * \param out         [out] `[band_stop - band_start]` the coefficients
 */
void band_model_coefficients(std::span<const float> weights, std::span<const bool> usable, std::int32_t band_start,
                             std::int32_t band_stop, std::span<double> out);

/**
 * \brief The run's spectral-variance accumulators, which add_variance_moments_into adds a plane into.
 */
struct VarianceAccumulators
{
  std::span<double> sum2, sum3, sum4;  ///< [in,out] [n_pixels] += the plane's sums of the powers
  std::span<std::int64_t> counts;      ///< [in,out] [n_pixels] += number of usable channels
  std::span<double> max2, max4;        ///< [in,out] [n_slots, n_pixels] max with the plane's sums of v^2 and v^4
  size_t n_slots = 0;                  ///< number of slots of max2 and max4
};

/**
 * \brief Per-pixel sums of the second, third and fourth powers over the valid channels.
 *
 * `out_sum_k[p] = sum over channels c with nonzero_channels[c] of cube[c, p]^k`, k = 2, 3, 4.
 * Channels flagged false are skipped without being read. The powers are built as `x * x`, `x^2 * x`, `x^3 * x` in float
 * and added in channel order. Writes the three sums completely.
 *
 * \param cube              `[n_channels, n_pixels]` values, channel major, `n_channels = nonzero_channels.size()`
 * \param cube_stride       elements between two channels of `cube`
 * \param nonzero_channels  one flag per channel, false for the channels to skip
 * \param n_pixels          number of pixels per channel
 * \param out_sum2          [out] `[n_pixels]` sums of the squares
 * \param out_sum3          [out] `[n_pixels]` sums of the cubes
 * \param out_sum4          [out] `[n_pixels]` sums of the fourth powers
 * \param out_band_squares  [out] `[n_channels, n_pixels]` v^2 of every channel, the skipped ones included (they are
 *                          then read for it), or empty to skip
 */
void spectral_variance_moments(std::span<const float> cube, const size_t cube_stride,
                               std::span<const bool> nonzero_channels, size_t n_pixels, std::span<float> out_sum2,
                               std::span<float> out_sum3, std::span<float> out_sum4,
                               std::span<float> out_band_squares = {});

/**
 * \brief Adds a plane's moment sums into the run's sums, counts and maxima.
 *
 * `sum_k += plane_sum_k`, `counts += n_usable`, and in every slot `max2 = nanmax(max2, plane_sum2)`,
 * `max4 = nanmax(max4, plane_sum4)`. Only pixels `[begin, end)` are added. Does nothing when `n_usable` is 0.
 *
 * \param sum2          `[n_pixels]` the plane's sums of the squares, from spectral_variance_moments()
 * \param sum3          `[n_pixels]` the plane's sums of the cubes
 * \param sum4          `[n_pixels]` the plane's sums of the fourth powers
 * \param n_usable      number of usable channels of the plane
 * \param accumulators  [in,out] the run's accumulators
 * \param begin         first pixel to add
 * \param end           one past the last pixel to add, at most `n_pixels`
 */
void add_variance_moments_into(std::span<const float> sum2, std::span<const float> sum3, std::span<const float> sum4,
                               std::int64_t n_usable, const VarianceAccumulators &accumulators, size_t begin,
                               size_t end);
} // namespace breifast::plane_lot::detail
