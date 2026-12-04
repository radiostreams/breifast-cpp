#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <span>

#include "common/snr_filter_params.hpp"

namespace breifast::plane_lot::detail
{

using common::SnrFilterParams;
using common::SnrFilterSummary;

/**
 * \brief SNR and mask cascade of one band (breifast.py:741-804).
 *
 * `out_snr = plane / noise_map` where the noise is nonzero and finite, else 0. `image_mask` is refined in place through
 * four cumulative stages per pixel: valid noise and finite SNR, `abs(snr) >= snr_cutoff_plane` (when given),
 * `abs(plane) >= flux_cutoff_plane` (when given), `noise_map <= median_noise * reject_noise_threshold` (when the
 * threshold is nonzero); the final value is `abs(snr) >= threshold` of the pixels that passed. The histograms count
 * `snr` under the masks of stages 0, 1 and 2, added to what they hold. Writes `out_snr` completely.
 * `params.inv_band_size`, `params.band_start` and `params.band_stop` are not read: the cutoffs come averaged over the
 * band.
 *
 * \param plane              `[n_pixels]` band image
 * \param noise_map          `[n_pixels]` noise map
 * \param snr_cutoff_plane   `[n_pixels]` SNR cutoff of each pixel, or empty for no cutoff
 * \param flux_cutoff_plane  `[n_pixels]` flux cutoff of each pixel, or empty for no cutoff
 * \param params             scalars of the cascade
 * \param out_snr            [out] `[n_pixels]` SNR of the band image
 * \param image_mask         [in,out] `[n_pixels]` mask, refined by the cascade
 * \param histograms         [in,out] three spans of `2 * max_sigma_bin` counts, added to
 * \return min and max of the SNR over the pixels that pass the third mask
 */
SnrFilterSummary snr_and_filters(std::span<const float> plane, std::span<const float> noise_map,
                                 std::span<const float> snr_cutoff_plane, std::span<const float> flux_cutoff_plane,
                                 const SnrFilterParams &params, std::span<float> out_snr, std::span<bool> image_mask,
                                 std::array<std::span<std::int64_t>, 3> histograms);

} // namespace breifast::plane_lot::detail
