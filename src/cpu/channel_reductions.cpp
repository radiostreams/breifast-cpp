#include "channel_reductions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

#include "common/check.hpp"
#include "scalar_reductions.hpp"

namespace breifast::plane_lot::detail
{
namespace
{
/**
 * \brief Whether `size` elements hold channels `[0, n_channels)` of `n_pixels` values each, `stride` apart.
 */
bool holds_channels(size_t size, size_t stride, size_t n_channels, size_t n_pixels)
{
  return n_channels == 0 || size >= (n_channels - 1) * stride + n_pixels;
}
} // namespace

bool or_accept_masks(std::span<const bool> accept_mask, const size_t accept_mask_stride, const size_t n_pixels,
                     const std::int32_t band_start, const std::int32_t band_stop, std::span<bool> out_mask,
                     std::span<const bool> usable)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  BREIFAST_CHECK(holds_channels(accept_mask.size(), accept_mask_stride, static_cast<size_t>(band_stop), n_pixels),
                 "the accept mask holds every channel of the band");
  BREIFAST_CHECK(out_mask.size() == n_pixels, "the output mask holds one value per pixel");
  BREIFAST_CHECK(usable.empty() || usable.size() >= static_cast<size_t>(band_stop),
                 "the usable flags are empty or cover every channel of the band");

  const auto is_used = [&](std::int32_t i_channel) { return usable.empty() || usable[static_cast<size_t>(i_channel)]; };
  std::int32_t first_channel = band_start;
  while (first_channel < band_stop && !is_used(first_channel))
  {
    ++first_channel;
  }
  bool *const __restrict out = out_mask.data();
  if (first_channel == band_stop)
  {
    std::fill_n(out, n_pixels, false);
    return false;
  }

  std::copy_n(accept_mask.data() + static_cast<size_t>(first_channel) * accept_mask_stride, n_pixels, out);
  for (std::int32_t i_channel = first_channel + 1; i_channel < band_stop; ++i_channel)
  {
    if (!is_used(i_channel))
    {
      continue;
    }
    const bool *const __restrict channel = accept_mask.data() + static_cast<size_t>(i_channel) * accept_mask_stride;
    for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
    {
      out[i_pixel] = out[i_pixel] | channel[i_pixel];
    }
  }
  return any_true(out, n_pixels);
}

void weighted_band_image(std::span<const float> cube, const size_t cube_stride, std::span<const float> weights,
                         std::span<const float> mean_image, const size_t mean_image_stride, const size_t n_pixels,
                         const std::int32_t band_start, const std::int32_t band_stop, const float inv_weights_sum,
                         const float inv_band_size, std::span<float> out_plane, std::span<const bool> usable)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  const size_t n_channels_needed = static_cast<size_t>(band_stop);
  BREIFAST_CHECK(holds_channels(cube.size(), cube_stride, n_channels_needed, n_pixels),
                 "the cube holds every channel of the band");
  BREIFAST_CHECK(weights.size() >= n_channels_needed, "the weights cover every channel of the band");
  const bool subtract_mean = !mean_image.empty();
  BREIFAST_CHECK(!subtract_mean || holds_channels(mean_image.size(), mean_image_stride, n_channels_needed, n_pixels),
                 "the mean image is empty or holds every channel of the band");
  BREIFAST_CHECK(out_plane.size() == n_pixels, "the output plane holds one value per pixel");
  BREIFAST_CHECK(usable.empty() || usable.size() >= n_channels_needed,
                 "the usable flags are empty or cover every channel of the band");

  float *const __restrict out = out_plane.data();
  const auto accumulate = [&](size_t i_channel, auto first, auto subtract)
  {
    const float *const __restrict cube_c = cube.data() + i_channel * cube_stride;
    const float *const mean_c = subtract ? mean_image.data() + i_channel * mean_image_stride : nullptr;
    const float weight = weights[i_channel];
    for (size_t i = 0; i < n_pixels; ++i)
    {
      const float value = cube_c[i] * weight * inv_weights_sum;
      if constexpr (first)
      {
        out[i] = value;
      }
      else
      {
        out[i] += value;
      }
      if constexpr (subtract)
      {
        out[i] -= mean_c[i] * inv_band_size;
      }
    }
  };

  const auto accumulate_channel = [&](size_t i_channel, auto first)
  {
    if (subtract_mean)
    {
      accumulate(i_channel, first, std::true_type{});
    }
    else
    {
      accumulate(i_channel, first, std::false_type{});
    }
  };

  const auto is_used = [&](std::int32_t i_channel) { return usable.empty() || usable[static_cast<size_t>(i_channel)]; };
  std::int32_t first_channel = band_start;
  while (first_channel < band_stop && !is_used(first_channel))
  {
    ++first_channel;
  }
  BREIFAST_CHECK(first_channel < band_stop, "the band has a usable channel");

  accumulate_channel(static_cast<size_t>(first_channel), std::true_type{});
  for (std::int32_t i_channel = first_channel + 1; i_channel < band_stop; ++i_channel)
  {
    if (is_used(i_channel))
    {
      accumulate_channel(static_cast<size_t>(i_channel), std::false_type{});
    }
  }
}

template <typename T>
void band_mean(std::span<const T> band_array, const size_t band_stride, std::span<const bool> usable,
               const size_t n_pixels, const std::int32_t band_start, const std::int32_t band_stop, std::span<float> out)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  BREIFAST_CHECK(holds_channels(band_array.size(), band_stride, static_cast<size_t>(band_stop), n_pixels),
                 "the band array holds every channel of the band");
  BREIFAST_CHECK(usable.size() >= static_cast<size_t>(band_stop), "the usable flags cover every channel of the band");
  BREIFAST_CHECK(out.size() == n_pixels, "the output holds one value per pixel");
  const auto n_used = static_cast<size_t>(std::count(usable.begin() + band_start, usable.begin() + band_stop, true));
  BREIFAST_CHECK(n_used > 0, "the band has a usable channel");
  const double inv_n_used = 1. / static_cast<double>(n_used);

  // The double sums of a block of pixels stay in L1 while the channels are added, so no double plane goes through
  // memory. Each pixel still adds 0 and then its usable channels in channel order.
  constexpr size_t block = 1024;
  std::array<double, block> sums;
  float *const __restrict out_ptr = out.data();
  for (size_t begin = 0; begin < n_pixels; begin += block)
  {
    const size_t n_block = std::min(block, n_pixels - begin);
    double *const __restrict sums_ptr = sums.data();
    std::fill_n(sums_ptr, n_block, 0.);
    for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
    {
      if (!usable[static_cast<size_t>(i_channel)])
      {
        continue;
      }
      const T *const __restrict channel = band_array.data() + static_cast<size_t>(i_channel) * band_stride + begin;
      for (size_t i = 0; i < n_block; ++i)
      {
        sums_ptr[i] += static_cast<double>(channel[i]);
      }
    }
    for (size_t i = 0; i < n_block; ++i)
    {
      out_ptr[begin + i] = static_cast<float>(sums_ptr[i] * inv_n_used);
    }
  }
}

template void band_mean<float>(std::span<const float>, size_t, std::span<const bool>, size_t, std::int32_t,
                               std::int32_t, std::span<float>);
template void band_mean<double>(std::span<const double>, size_t, std::span<const bool>, size_t, std::int32_t,
                                std::int32_t, std::span<float>);

void band_average(std::span<const float> band_array, const size_t n_pixels, const std::int32_t band_start,
                  const std::int32_t band_stop, const float inv_band_size, std::span<float> out)
{
  BREIFAST_CHECK(band_start >= 0 && band_start < band_stop, "the band starts at a channel >= 0 and is not empty");
  BREIFAST_CHECK(band_array.size() >= static_cast<size_t>(band_stop) * n_pixels,
                 "the band array holds every channel of the band");
  BREIFAST_CHECK(out.size() == n_pixels, "the output holds one value per pixel");

  float *const __restrict out_ptr = out.data();
  std::fill_n(out_ptr, n_pixels, 0.F);
  for (std::int32_t i_channel = band_start; i_channel < band_stop; ++i_channel)
  {
    const float *const __restrict channel = band_array.data() + static_cast<size_t>(i_channel) * n_pixels;
    for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
    {
      out_ptr[i_pixel] += channel[i_pixel];
    }
  }
  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    out_ptr[i_pixel] *= inv_band_size;
  }
}

float usable_band_sum(std::span<const float> values, std::span<const bool> usable, std::int32_t band_start,
                      std::int32_t band_stop)
{
  BREIFAST_CHECK(band_stop <= static_cast<std::int32_t>(values.size()) &&
                     band_stop <= static_cast<std::int32_t>(usable.size()),
                 "the values and the usable flags cover every channel of the band");
  float sum = 0.F;
  for (std::int32_t b = band_start; b < band_stop; ++b)
  {
    sum += usable[static_cast<size_t>(b)] ? values[static_cast<size_t>(b)] : 0.F;
  }
  return sum;
}

float usable_band_weighted_sum(std::span<const float> values, std::span<const float> weights,
                               std::span<const bool> usable, std::int32_t band_start, std::int32_t band_stop)
{
  BREIFAST_CHECK(band_stop <= static_cast<std::int32_t>(values.size()) &&
                     band_stop <= static_cast<std::int32_t>(weights.size()) &&
                     band_stop <= static_cast<std::int32_t>(usable.size()),
                 "the values, the weights and the usable flags cover every channel of the band");
  float sum = 0.F;
  for (std::int32_t b = band_start; b < band_stop; ++b)
  {
    const auto i = static_cast<size_t>(b);
    sum += usable[i] ? values[i] * weights[i] : 0.F;
  }
  return sum;
}

void band_model_coefficients(std::span<const float> weights, std::span<const bool> usable, std::int32_t band_start,
                             std::int32_t band_stop, std::span<double> out)
{
  BREIFAST_CHECK(out.size() == static_cast<size_t>(band_stop - band_start),
                 "the output holds one coefficient per channel of the band");
  double weights_sum = 0.;
  for (std::int32_t b = band_start; b < band_stop; ++b)
  {
    weights_sum += usable[static_cast<size_t>(b)] ? static_cast<double>(weights[static_cast<size_t>(b)]) : 0.;
  }
  for (std::int32_t b = band_start; b < band_stop; ++b)
  {
    const double w = weights[static_cast<size_t>(b)];
    out[static_cast<size_t>(b - band_start)] =
        (usable[static_cast<size_t>(b)] && weights_sum > 0.) ? w * w / (weights_sum * weights_sum) : 0.;
  }
}

void spectral_variance_moments(std::span<const float> cube, const size_t cube_stride,
                               std::span<const bool> nonzero_channels, size_t n_pixels, std::span<float> out_sum2,
                               std::span<float> out_sum3, std::span<float> out_sum4,
                               const std::optional<VarianceAccumulators> &accumulators,
                               std::span<float> out_band_squares)
{
  const size_t n_channels = nonzero_channels.size();
  BREIFAST_CHECK(holds_channels(cube.size(), cube_stride, n_channels, n_pixels), "the cube holds every channel");
  BREIFAST_CHECK(out_sum2.size() == n_pixels && out_sum3.size() == n_pixels && out_sum4.size() == n_pixels,
                 "the moment sums hold one value per pixel");
  BREIFAST_CHECK(out_band_squares.empty() || out_band_squares.size() == n_channels * n_pixels,
                 "the band squares are empty or hold the map of every channel");
  const bool write_band_squares = !out_band_squares.empty();

  std::fill(out_sum2.begin(), out_sum2.end(), 0.F);
  std::fill(out_sum3.begin(), out_sum3.end(), 0.F);
  std::fill(out_sum4.begin(), out_sum4.end(), 0.F);

  // the folding into the accumulators happens in the pass of the last usable channel, when the sums are complete
  size_t n_usable = 0;
  size_t last_usable = n_channels;
  for (size_t i_channel = 0; i_channel < n_channels; ++i_channel)
  {
    if (nonzero_channels[i_channel])
    {
      ++n_usable;
      last_usable = i_channel;
    }
  }
  if (accumulators.has_value())
  {
    BREIFAST_CHECK(accumulators->sum2.size() == n_pixels && accumulators->sum3.size() == n_pixels &&
                       accumulators->sum4.size() == n_pixels && accumulators->counts.size() == n_pixels,
                   "the accumulated sums and counts hold one value per pixel");
    BREIFAST_CHECK(accumulators->max2.size() == accumulators->n_slots * n_pixels &&
                       accumulators->max4.size() == accumulators->n_slots * n_pixels,
                   "the maxima hold one map per slot");
    BREIFAST_CHECK(accumulators->band_sum2.size() == n_channels * n_pixels &&
                       accumulators->band_counts.size() == n_channels,
                   "the band sums hold the map of every channel and the band counts one value per channel");
  }
  // numpy's maximum: NaN if either is NaN
  const auto nan_max = [](const double a, const double b)
  { return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b); };

  const float *__restrict cube_ptr = cube.data();
  float *__restrict sum_pow2_ptr = out_sum2.data();
  float *__restrict sum_pow3_ptr = out_sum3.data();
  float *__restrict sum_pow4_ptr = out_sum4.data();

  for (size_t i_channel = 0; i_channel < n_channels; ++i_channel)
  {
    const float *__restrict local_cube_ptr = cube_ptr + i_channel * cube_stride;
    float *const band_squares_ptr = write_band_squares ? out_band_squares.data() + i_channel * n_pixels : nullptr;
    if (!nonzero_channels[i_channel])
    {
      // a skipped channel is read only for its squares
      if (write_band_squares)
      {
        for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
        {
          band_squares_ptr[i_pixel] = local_cube_ptr[i_pixel] * local_cube_ptr[i_pixel];
        }
      }
      continue;
    }
#pragma GCC ivdep
    for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
    {
      const auto value = local_cube_ptr[i_pixel];
      const auto value2 = value * value;
      const auto value3 = value2 * value;
      const auto value4 = value3 * value;
      sum_pow2_ptr[i_pixel] += value2;
      sum_pow3_ptr[i_pixel] += value3;
      sum_pow4_ptr[i_pixel] += value4;
      if (write_band_squares)
      {
        band_squares_ptr[i_pixel] = value2;
      }

      if (accumulators.has_value())
      {
        accumulators->band_sum2[i_channel * n_pixels + i_pixel] += value2;
        if (i_channel == last_usable)
        {
          accumulators->sum2[i_pixel] += sum_pow2_ptr[i_pixel];
          accumulators->sum3[i_pixel] += sum_pow3_ptr[i_pixel];
          accumulators->sum4[i_pixel] += sum_pow4_ptr[i_pixel];
          accumulators->counts[i_pixel] += static_cast<std::int64_t>(n_usable);
          for (size_t i_slot = 0; i_slot < accumulators->n_slots; ++i_slot)
          {
            double &max2 = accumulators->max2[i_slot * n_pixels + i_pixel];
            double &max4 = accumulators->max4[i_slot * n_pixels + i_pixel];
            max2 = nan_max(max2, sum_pow2_ptr[i_pixel]);
            max4 = nan_max(max4, sum_pow4_ptr[i_pixel]);
          }
        }
      }
    }
    if (accumulators.has_value())
    {
      accumulators->band_counts[i_channel] += 1;
    }
  }
}

} // namespace breifast::plane_lot::detail
