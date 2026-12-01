#include "pointwise.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace breifast::plane_lot::detail
{
namespace
{
/**
 * \brief Shared loop of the two combine_noise_map variants.
 *
 * \param base_at        `base_at(i)` is the base noise of pixel i
 * \param noise_terms    the other terms of the noise map
 * \param out_noise_map  [out] the noise map
 */
template <typename BaseAt>
inline void combine_noise_map_loop(BaseAt base_at, const NoiseTerms &noise_terms, std::span<float> out_noise_map)
{
  const size_t n_pixels = out_noise_map.size();
  const size_t n_bands = noise_terms.band_coefficients.size();
  assert(noise_terms.selfnoise_offset.size() == n_pixels && noise_terms.dde_noise.size() == n_pixels);
  assert(noise_terms.model.empty() || noise_terms.model.size() == n_pixels);
  assert(noise_terms.band_models.size() == n_bands * n_pixels);
  assert(noise_terms.scale.empty() || noise_terms.scale.size() == n_pixels);

  float *const __restrict out = out_noise_map.data();
  const float *const __restrict selfnoise = noise_terms.selfnoise_offset.data();
  const float *const __restrict dde = noise_terms.dde_noise.data();
  const double *const model = noise_terms.model.empty() ? nullptr : noise_terms.model.data();
  const double *const band_models = noise_terms.band_models.data();
  const double *const scale = noise_terms.scale.empty() ? nullptr : noise_terms.scale.data();
  const float base_factor = static_cast<float>(1.0 + noise_terms.noise_floor_excess);

  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    const float base = base_at(i_pixel);
    const float sum = base * base * base_factor + noise_terms.selfnoise_scale * selfnoise[i_pixel] +
                      noise_terms.dde_scale * dde[i_pixel];

    double model_term = 0.;
    if (n_bands)
    {
      for (size_t i_band = 0; i_band < n_bands; ++i_band)
      {
        model_term += noise_terms.band_coefficients[i_band] * band_models[i_band * n_pixels + i_pixel];
      }
    }
    else if (model != nullptr)
    {
      model_term = model[i_pixel];
    }

    double noise = std::sqrt(static_cast<double>(sum) + model_term);
    if (scale != nullptr)
    {
      noise *= scale[i_pixel];
    }

    out[i_pixel] = static_cast<float>(noise);
  }
}
} // namespace

void combine_noise_map_rms(std::span<const float> rms, const float rms_floor, const NoiseTerms &noise_terms,
                           std::span<float> out_noise_map)
{
  assert(rms.size() == out_noise_map.size());
  const float *const __restrict rms_ptr = rms.data();
  combine_noise_map_loop([&](size_t i_pixel) { return std::max(rms_ptr[i_pixel], rms_floor); }, noise_terms,
                         out_noise_map);
}

void combine_noise_map_constant(const float base_noise, const NoiseTerms &noise_terms, std::span<float> out_noise_map)
{
  combine_noise_map_loop([&](size_t) { return base_noise; }, noise_terms, out_noise_map);
}

void linear_polarized_intensity(std::span<const float> q, std::span<const float> u, std::span<float> out)
{
  const size_t size = q.size();
  assert(size == u.size());
  assert(size == out.size());
  for (size_t i = 0; i < size; ++i)
  {
    out[i] = std::sqrt(q[i] * q[i] + u[i] * u[i]);
  }
}

} // namespace breifast::plane_lot::detail
