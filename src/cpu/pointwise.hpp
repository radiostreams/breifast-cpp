#pragma once
#include <cstddef>
#include <span>

namespace breifast::plane_lot::detail
{
/**
 * \brief The terms of the noise map besides the base noise.
 *
 * `noise = sqrt((1 + noise_floor_excess) * base^2 + selfnoise_scale * selfnoise_offset + dde_scale * dde_noise +
 * model_term) * scale`, where `model_term` is `model`, or `sum_k band_coefficients[k] * band_models[k]` when
 * `band_models` is set, or 0 when neither is.
 */
struct NoiseTerms
{
  std::span<const float> selfnoise_offset;   ///< [n_pixels] self-noise offset map
  float selfnoise_scale = 0.F;               ///< factor of `selfnoise_offset`
  std::span<const float> dde_noise;          ///< [n_pixels] direction-dependent-effects noise map
  float dde_scale = 0.F;                     ///< factor of `dde_noise`
  std::span<const double> model;             ///< [n_pixels] noise-model image, or empty
  std::span<const double> band_models;       ///< [n_bands, n_pixels] per-band noise models of the slice, or empty
  std::span<const double> band_coefficients; ///< [n_bands] w_k^2 / (sum w)^2; 0 for a band that is not usable
  std::span<const double> scale;             ///< [n_pixels] final factor of the noise map, or empty for 1
  double noise_floor_excess = 0.;            ///< the base noise squared is multiplied by 1 + noise_floor_excess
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
 */
void combine_noise_map_rms(std::span<const float> rms, const float rms_floor, const NoiseTerms &noise_terms,
                           std::span<float> out_noise_map);

/**
 * \brief Noise map from one base noise for every pixel (the global MAD).
 *
 * The formula of NoiseTerms with `base = base_noise`. Writes `out_noise_map` completely.
 *
 * \param base_noise     the noise shared by all the pixels
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 */
void combine_noise_map_constant(const float base_noise, const NoiseTerms &noise_terms, std::span<float> out_noise_map);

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

} // namespace breifast::plane_lot::detail
