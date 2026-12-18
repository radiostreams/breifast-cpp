#pragma once
#include <cstddef>
#include <optional>
#include <span>

namespace breifast::plane_lot::detail
{
/**
 * \brief The terms of the noise map besides the base noise.
 *
 * `noise = sqrt((1 + noise_floor_excess) * base^2 + selfnoise_scale * selfnoise_offset + dde_scale * dde_noise +
 * model_term) * scale`, where `model_term` is `model`, or `sum_k band_coefficients[k] * band_models[k]` when
 * `band_models` is set, or 0 when neither is. The first three terms are added in float, the model term is summed in
 * double, and the square root is taken in double.
 */
struct NoiseTerms
{
  std::span<const float> selfnoise_offset;   ///< [n_pixels] self-noise offset map
  float selfnoise_scale = 0;                 ///< factor of `selfnoise_offset`
  std::span<const float> dde_noise;          ///< [n_pixels] direction-dependent-effects noise map
  float dde_scale = 0;                       ///< factor of `dde_noise`
  std::span<const float> model;              ///< [n_pixels] noise-model image, or empty
  std::span<const float> band_models;        ///< [n_bands, n_pixels] per-band noise models of the slice, or empty
  size_t band_models_stride = 0;             ///< elements between two bands of `band_models`
  std::span<const double> band_coefficients; ///< [n_bands] w_k^2 / (sum w)^2; 0 for a band that is not usable
  std::span<const float> scale;              ///< [n_pixels] final factor of the noise map, or empty for 1
  double noise_floor_excess = 0.;            ///< the base noise squared is multiplied by 1 + noise_floor_excess
};

/**
 * \brief Per-pixel sums of the inverse variance, filled by the noise-map combination for single-band slices.
 *
 * iv = 1 / base^2 (float) where the noise map is non-zero and finite and base > 0, else 0. `inverse_variance` and
 * `model_excess` hold one value per pixel; `band_iv` too, or is empty.
 */
struct InverseVarianceSums
{
  std::span<double> inverse_variance; ///< [in,out] += iv
  std::span<double> model_excess;     ///< [in,out] += iv * (selfnoise term + dde term + noise-model term)
  std::span<double> band_iv;          ///< [out] iv itself, for the caller's per-band accumulator, or empty
};

/**
 * \brief Noise map from a local RMS map.
 *
 * The formula of NoiseTerms with `base = max(rms, rms_floor)`: pixels of `rms` below `rms_floor` are raised to it.
 * Writes `out_noise_map` completely; every span holds one value per pixel.
 *
 * \param rms            local RMS map
 * \param rms_floor      lower bound of the RMS
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 * \param sums           [in,out] the inverse-variance sums to add to (single-band slices), or nullopt
 */
void combine_noise_map_rms(std::span<const float> rms, float rms_floor, const NoiseTerms &noise_terms,
                           std::span<float> out_noise_map,
                           const std::optional<InverseVarianceSums> &sums = std::nullopt);

/**
 * \brief Noise map from one base noise for every pixel (the global MAD).
 *
 * The formula of NoiseTerms with `base = base_noise`. Writes `out_noise_map` completely.
 *
 * \param base_noise     the noise shared by all the pixels
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 * \param sums           [in,out] the inverse-variance sums to add to (single-band slices), or nullopt
 */
void combine_noise_map_constant(float base_noise, const NoiseTerms &noise_terms, std::span<float> out_noise_map,
                                const std::optional<InverseVarianceSums> &sums = std::nullopt);

/**
 * \brief Linearly polarized intensity (Stokes P): `out = sqrt(q^2 + u^2)`, value by value.
 *
 * The length of the (Q, U) vector, independent of the polarization angle. Every span holds the same number of values
 * (a whole channel cube or a single plane). `out` may be `q`, to form P in place of Q as procres does.
 *
 * \param q    Stokes Q values
 * \param u    Stokes U values
 * \param out  [out] the polarized intensity
 */
void linear_polarized_intensity(std::span<const float> q, std::span<const float> u, std::span<float> out);

/**
 * \brief `accumulator += values`, value by value.
 *
 * \param values       the values to add
 * \param accumulator  [in,out] the sums, as many as `values`
 */
void add_into(std::span<const double> values, std::span<double> accumulator);

/**
 * \brief `accumulator += values * values`, value by value; the square is a float, added in double.
 *
 * \param values       the values to square
 * \param accumulator  [in,out] the sums, as many as `values`
 */
void add_squares_into(std::span<const float> values, std::span<double> accumulator);

/**
 * \brief `out -= values`, value by value.
 *
 * \param values  the values to subtract
 * \param out     [in,out] as many values as `values`
 */
void subtract_into(std::span<const float> values, std::span<float> out);

/**
 * \brief `out = mask && |values| >= threshold`, value by value. `out` may be `mask`.
 *
 * \param values     the values, e.g. an SNR image
 * \param mask       the pixels to consider
 * \param threshold  the lowest |value| kept
 * \param out        [out] as many flags as `values`
 */
void threshold_mask(std::span<const float> values, std::span<const bool> mask, float threshold, std::span<bool> out);

} // namespace breifast::plane_lot::detail
