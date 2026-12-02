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
 * `band_models` is set, or 0 when neither is. The first three terms are added in `T`, the rest in double.
 *
 * \tparam T  float or double: the type of `selfnoise_offset` and `dde_noise`
 */
template <typename T> struct NoiseTerms
{
  std::span<const T> selfnoise_offset;       ///< [n_pixels] self-noise offset map
  T selfnoise_scale = 0;                     ///< factor of `selfnoise_offset`
  std::span<const T> dde_noise;              ///< [n_pixels] direction-dependent-effects noise map
  T dde_scale = 0;                           ///< factor of `dde_noise`
  std::span<const double> model;             ///< [n_pixels] noise-model image, or empty
  std::span<const double> band_models;       ///< [n_bands, n_pixels] per-band noise models of the slice, or empty
  size_t band_models_stride = 0;             ///< elements between two bands of `band_models`
  std::span<const double> band_coefficients; ///< [n_bands] w_k^2 / (sum w)^2; 0 for a band that is not usable
  std::span<const double> scale;             ///< [n_pixels] final factor of the noise map, or empty for 1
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
 * Writes `out_noise_map` completely; every span holds one value per pixel. Instantiated for (T, OutT) = (float,
 * float), (float, double) and (double, double).
 *
 * \param rms            local RMS map
 * \param rms_floor      lower bound of the RMS
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 * \param sums           [in,out] the inverse-variance sums to add to (single-band slices), or nullopt
 * \tparam T              float or double: the type of the self-noise and DDE maps
 * \tparam OutT           float or double: the type of the noise map
 */
template <typename T, typename OutT>
void combine_noise_map_rms(std::span<const float> rms, float rms_floor, const NoiseTerms<T> &noise_terms,
                           std::span<OutT> out_noise_map,
                           const std::optional<InverseVarianceSums> &sums = std::nullopt);

/**
 * \brief Noise map from one base noise for every pixel (the global MAD).
 *
 * The formula of NoiseTerms with `base = base_noise`. Writes `out_noise_map` completely. Instantiated as
 * combine_noise_map_rms().
 *
 * \param base_noise     the noise shared by all the pixels
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 * \param sums           [in,out] the inverse-variance sums to add to (single-band slices), or nullopt
 * \tparam T              float or double: the type of the self-noise and DDE maps
 * \tparam OutT           float or double: the type of the noise map
 */
template <typename T, typename OutT>
void combine_noise_map_constant(const float base_noise, const NoiseTerms<T> &noise_terms, std::span<OutT> out_noise_map,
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

} // namespace breifast::plane_lot::detail
