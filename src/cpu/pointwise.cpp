#include "pointwise.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <optional>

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
 * \param sums           [in,out] the inverse-variance sums to add to, or nullopt
 */
template <typename T, typename OutT, typename BaseAt>
inline void combine_noise_map_loop(BaseAt base_at, const NoiseTerms<T> &noise_terms, std::span<OutT> out_noise_map,
                                   const std::optional<InverseVarianceSums> &sums)
{
  const size_t n_pixels = out_noise_map.size();
  const size_t n_bands = noise_terms.band_coefficients.size();
  assert(noise_terms.selfnoise_offset.size() == n_pixels && noise_terms.dde_noise.size() == n_pixels);
  assert(noise_terms.model.empty() || noise_terms.model.size() == n_pixels);
  assert(n_bands == 0 || noise_terms.band_models.size() >= (n_bands - 1) * noise_terms.band_models_stride + n_pixels);
  assert(noise_terms.scale.empty() || noise_terms.scale.size() == n_pixels);
  assert(!sums || (sums->inverse_variance.size() == n_pixels && sums->model_excess.size() == n_pixels));
  assert(!sums || sums->band_iv.empty() || sums->band_iv.size() == n_pixels);

  OutT *const __restrict out = out_noise_map.data();
  const T *const __restrict selfnoise = noise_terms.selfnoise_offset.data();
  const T *const __restrict dde = noise_terms.dde_noise.data();
  const double *const model = noise_terms.model.empty() ? nullptr : noise_terms.model.data();
  const double *const band_models = noise_terms.band_models.data();
  const double *const scale = noise_terms.scale.empty() ? nullptr : noise_terms.scale.data();
  const T base_factor = static_cast<T>(1.0 + noise_terms.noise_floor_excess);

  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    const float base = base_at(i_pixel);
    const T base_t = static_cast<T>(base);
    const T dde_term = noise_terms.dde_scale * dde[i_pixel];
    const T selfnoise_term = noise_terms.selfnoise_scale * selfnoise[i_pixel];
    const T sum = base_t * base_t * base_factor + selfnoise_term + dde_term;

    double model_term = 0.;
    if (n_bands)
    {
      for (size_t i_band = 0; i_band < n_bands; ++i_band)
      {
        model_term +=
            noise_terms.band_coefficients[i_band] * band_models[i_band * noise_terms.band_models_stride + i_pixel];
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

    const auto result = static_cast<OutT>(noise);
    out[i_pixel] = result;

    if (sums.has_value())
    {
      const double inverse_variance =
          (result != 0 && std::isfinite(result) && base > 0.F) ? static_cast<double>(1.F / (base * base)) : 0.;

      if (!sums->band_iv.empty())
      {
        sums->band_iv[i_pixel] = inverse_variance;
      }
      if (inverse_variance != 0.)
      {
        sums->inverse_variance[i_pixel] += inverse_variance;
        sums->model_excess[i_pixel] +=
            inverse_variance * (static_cast<double>(selfnoise_term) + static_cast<double>(dde_term) + model_term);
      }
    }
  }
}
} // namespace

template <typename T, typename OutT>
void combine_noise_map_rms(std::span<const float> rms, const float rms_floor, const NoiseTerms<T> &noise_terms,
                           std::span<OutT> out_noise_map, const std::optional<InverseVarianceSums> &sums)
{
  assert(rms.size() == out_noise_map.size());
  const float *const __restrict rms_ptr = rms.data();
  combine_noise_map_loop([&](size_t i_pixel) { return std::max(rms_ptr[i_pixel], rms_floor); }, noise_terms,
                         out_noise_map, sums);
}

template <typename T, typename OutT>
void combine_noise_map_constant(const float base_noise, const NoiseTerms<T> &noise_terms, std::span<OutT> out_noise_map,
                                const std::optional<InverseVarianceSums> &sums)
{
  combine_noise_map_loop([&](size_t) { return base_noise; }, noise_terms, out_noise_map, sums);
}

#define BREIFAST_COMBINE_NOISE_MAP(T, OutT)                                                                            \
  template void combine_noise_map_rms<T, OutT>(std::span<const float>, float, const NoiseTerms<T> &, std::span<OutT>,  \
                                               const std::optional<InverseVarianceSums> &);                            \
  template void combine_noise_map_constant<T, OutT>(float, const NoiseTerms<T> &, std::span<OutT>,                     \
                                                    const std::optional<InverseVarianceSums> &);
BREIFAST_COMBINE_NOISE_MAP(float, float)
BREIFAST_COMBINE_NOISE_MAP(float, double)
BREIFAST_COMBINE_NOISE_MAP(double, double)
#undef BREIFAST_COMBINE_NOISE_MAP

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
