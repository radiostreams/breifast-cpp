#include "island_stamps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/views/xview.hpp>

#include "common/check.hpp"
#include "order_statistics.hpp"

namespace breifast::plane_lot::detail
{

void stamp_extract(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t centre_y, std::int32_t centre_x,
                   std::int32_t radius, std::span<float> out_stamp)
{
  BREIFAST_CHECK(plane.size() == n_y * n_x, "the plane holds n_y * n_x pixels");
  BREIFAST_CHECK(radius >= 0, "the radius is not negative");
  const std::int32_t size = 2 * radius + 1;
  BREIFAST_CHECK(out_stamp.size() == static_cast<size_t>(size) * static_cast<size_t>(size),
                 "the stamp holds (2 radius + 1)^2 values");

  std::fill(out_stamp.begin(), out_stamp.end(), 0.F);

  // Stamp row r and column c hold plane(first_y + r, first_x + c) when that pixel exists.
  const std::int32_t first_y = centre_y - radius;
  const std::int32_t first_x = centre_x - radius;
  const std::int32_t row_begin = std::max(0, -first_y);
  const std::int32_t row_end = std::min(size, static_cast<std::int32_t>(n_y) - first_y);
  const std::int32_t column_begin = std::max(0, -first_x);
  const std::int32_t column_end = std::min(size, static_cast<std::int32_t>(n_x) - first_x);
  if (column_begin >= column_end)
  {
    return;
  }
  for (std::int32_t row = row_begin; row < row_end; ++row)
  {
    const float *const source =
        plane.data() + (first_y + row) * static_cast<std::int32_t>(n_x) + first_x + column_begin;
    std::copy_n(source, column_end - column_begin, out_stamp.data() + row * size + column_begin);
  }
}

void stamp_zero_inner_box(std::span<float> stamp, std::int32_t radius, std::int32_t inner_boxsize)
{
  BREIFAST_CHECK(radius >= 0, "the radius is not negative");
  BREIFAST_CHECK(inner_boxsize >= 0, "the inner box size is not negative");
  const std::int32_t size = 2 * radius + 1;
  BREIFAST_CHECK(stamp.size() == static_cast<size_t>(size) * static_cast<size_t>(size),
                 "the stamp holds (2 radius + 1)^2 values");

  const std::int32_t half = std::min(inner_boxsize, radius);
  for (std::int32_t row = radius - half; row <= radius + half; ++row)
  {
    float *const first = stamp.data() + row * size + (radius - half);
    std::fill(first, first + (2 * half + 1), 0.F);
  }
}

float stamp_abs_extreme(std::span<const float> stamp)
{
  float lowest = std::numeric_limits<float>::max();
  float highest = std::numeric_limits<float>::lowest();
  for (const float value : stamp)
  {
    lowest = std::min(lowest, value);
    highest = std::max(highest, value);
  }
  return std::max(std::abs(lowest), std::abs(highest));
}

namespace
{
/**
 * \brief The donut's pixels gathered so far: the nonzero ones, their float sum in raster order (as xt::sum adds them:
 *        adding a zero leaves a float sum unchanged), the largest absolute value and whether one is NaN.
 */
struct DonutGather
{
  float *data;
  size_t n = 0;
  float sum = 0.F;
  float extreme = 0.F;
  bool has_nan = false;

  /**
   * \brief Adds pixels, in order.
   *
   * \param pixels  the next pixels of the donut in raster order
   */
  void add(std::span<const float> pixels)
  {
    for (const float value : pixels)
    {
      data[n] = value;
      n += value != 0.F ? 1 : 0;
      sum += value;
      extreme = std::max(extreme, std::abs(value)); // a NaN leaves the maximum as it is
      has_nan = has_nan || std::isnan(value);
    }
  }
};

/**
 * \brief The stats of a gathered donut.
 *
 * \param gather     the donut's pixels
 * \param histogram  [out] workspace of the radix median
 * \return the stats
 */
DonutStats donut_stats(const DonutGather &gather, std::vector<std::uint32_t> &histogram)
{
  if (gather.n == 0)
  {
    return {.stddev = 0., .lmad = 0.F, .extreme = gather.extreme, .has_nan = gather.has_nan};
  }
  const std::span<const float> nonzero(gather.data, gather.n);

  // xt::stddev: the float sum divided by the count in double, then the double mean of the squared deviations
  const auto count = static_cast<double>(gather.n);
  const double mean = static_cast<double>(gather.sum) / count;
  double sum_squares = 0.;
  for (const float value : nonzero)
  {
    const double deviation = static_cast<double>(value) - mean;
    sum_squares += deviation * deviation;
  }
  return {.stddev = std::sqrt(sum_squares / count),
          .lmad = breifast::detail::median::radix_median_of_abs(nonzero, histogram) * 1.4826F,
          .extreme = gather.extreme,
          .has_nan = gather.has_nan};
}
} // namespace

DonutStats stamp_donut_stats(std::span<const float> stamp, std::int32_t radius, std::vector<float> &donut,
                             std::vector<std::uint32_t> &histogram)
{
  BREIFAST_CHECK(radius >= 0, "the radius is not negative");
  const size_t size = static_cast<size_t>(2 * radius + 1);
  BREIFAST_CHECK(stamp.size() == size * size, "the stamp holds (2 radius + 1)^2 values");

  donut.resize(stamp.size());
  DonutGather gather{.data = donut.data()};
  gather.add(stamp);
  return donut_stats(gather, histogram);
}

DonutStats window_donut_stats(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t centre_y,
                              std::int32_t centre_x, std::int32_t radius, std::int32_t inner_boxsize,
                              std::vector<float> &donut, std::vector<std::uint32_t> &histogram)
{
  BREIFAST_CHECK(plane.size() == n_y * n_x, "the plane holds n_y * n_x pixels");
  BREIFAST_CHECK(radius >= 0, "the radius is not negative");
  BREIFAST_CHECK(inner_boxsize >= 0, "the inner box size is not negative");
  const size_t size = static_cast<size_t>(2 * radius + 1);
  donut.resize(size * size);
  DonutGather gather{.data = donut.data()};

  // the window clipped to the plane, and the inner box clipped to the window
  const std::int32_t y_begin = std::max(0, centre_y - radius);
  const std::int32_t y_end = std::min(static_cast<std::int32_t>(n_y), centre_y + radius + 1);
  const std::int32_t x_begin = std::max(0, centre_x - radius);
  const std::int32_t x_end = std::min(static_cast<std::int32_t>(n_x), centre_x + radius + 1);
  const std::int32_t half = std::min(inner_boxsize, radius);
  const std::int32_t box_begin = std::clamp(centre_x - half, x_begin, x_end);
  const std::int32_t box_end = std::clamp(centre_x + half + 1, x_begin, x_end);
  for (std::int32_t y = y_begin; y < y_end; ++y)
  {
    const float *const row = plane.data() + static_cast<size_t>(y) * n_x;
    if (std::abs(y - centre_y) <= half)
    {
      // the row crosses the inner box: the pixels left and right of it
      gather.add({row + x_begin, row + box_begin});
      gather.add({row + box_end, row + x_end});
    }
    else
    {
      gather.add({row + x_begin, row + x_end});
    }
  }
  return donut_stats(gather, histogram);
}

float stamp_beam_chi2(std::span<const float> beam_stamp, std::span<const float> beam_kernel, std::int32_t halfsize,
                      float adjacent_noise)
{
  BREIFAST_CHECK(halfsize >= 0, "the half size is not negative");
  const size_t size = static_cast<size_t>(2 * halfsize + 1);
  BREIFAST_CHECK(beam_stamp.size() == size * size, "the beam stamp holds (2 halfsize + 1)^2 values");
  BREIFAST_CHECK(beam_kernel.size() == size * size, "the beam kernel holds (2 halfsize + 1)^2 values");

  const auto beam_sub_image =
      xt::adapt(beam_stamp.data(), beam_stamp.size(), xt::no_ownership(), std::array<size_t, 2>{size, size});
  const auto kernel =
      xt::adapt(beam_kernel.data(), beam_kernel.size(), xt::no_ownership(), std::array<size_t, 2>{size, size});

  float beam_chi2_value = 0.F;
  const auto fit = kernel * (xt::sum(beam_sub_image)() / xt::sum(kernel)());
  const auto mask = xt::not_equal(beam_sub_image, 0.F);
  const auto diff = xt::filter(beam_sub_image, mask) - xt::filter(fit, mask);
  const auto mask_count = xt::sum(mask)();

  if (mask_count > 0 && adjacent_noise != 0.F)
  {
    beam_chi2_value = xt::sum(diff * diff)() / (adjacent_noise * adjacent_noise * static_cast<float>(mask_count));
  }
  return beam_chi2_value;
}

PsfStampGeometry build_psf_stamp_geometry(double sigma_major, double sigma_minor, double rotation, std::int32_t pad)
{
  PsfStampGeometry geometry;
  const double fwhm = std::max(2.355 * std::sqrt(std::max(sigma_major, 1e-3) * std::max(sigma_minor, 1e-3)), 1.0);
  geometry.fwhm = fwhm;
  geometry.radius = std::min(static_cast<std::int32_t>(std::ceil(6 * fwhm)), pad - 1);
  geometry.dilation_steps = std::max(static_cast<std::int32_t>(std::nearbyint(fwhm)), 1);

  const std::int32_t radius = geometry.radius;
  const std::int32_t width = 2 * radius + 1;
  const size_t n_stamp = static_cast<size_t>(width * width);
  geometry.region.assign(n_stamp, PsfRegion::none);
  geometry.core_template.assign(n_stamp, 0.);

  const double cos_r = std::cos(rotation);
  const double sin_r = std::sin(rotation);
  const double denominator_major = 2 * (sigma_major * sigma_major);
  const double denominator_minor = 2 * (sigma_minor * sigma_minor);
  double core_sum = 0.;
  for (std::int32_t i = 0; i < width; ++i)
  {
    for (std::int32_t j = 0; j < width; ++j)
    {
      const size_t k = static_cast<size_t>(i * width + j);
      const double r = std::hypot(static_cast<double>(i - radius), static_cast<double>(j - radius));
      if (r <= 1.5 * fwhm)
      {
        geometry.region[k] = PsfRegion::core;
        const double x0 = cos_r * static_cast<double>(i - radius) - sin_r * static_cast<double>(j - radius);
        const double x1 = sin_r * static_cast<double>(i - radius) + cos_r * static_cast<double>(j - radius);
        const double e0 = sigma_major != 0. ? x0 * x0 / denominator_major : 0.;
        const double e1 = sigma_minor != 0. ? x1 * x1 / denominator_minor : 0.;
        geometry.core_template[k] = std::exp(-(e0 + e1));
        core_sum += geometry.core_template[k];
        ++geometry.n_core;
      }
      else if (r >= 2 * fwhm && r <= 6 * fwhm)
      {
        geometry.region[k] = PsfRegion::annulus;
      }
    }
  }

  const double core_mean = core_sum / static_cast<double>(geometry.n_core);
  for (size_t k = 0; k < n_stamp; ++k)
  {
    if (geometry.region[k] == PsfRegion::core)
    {
      geometry.core_template[k] -= core_mean;
      geometry.core_template_sum2 += geometry.core_template[k] * geometry.core_template[k];
    }
  }
  return geometry;
}

PsfShape stamp_psf_shape(std::span<const float> stamp, std::span<const common::IslandLabel> labels, size_t n_y,
                         size_t n_x, std::int32_t peak_y, std::int32_t peak_x, common::IslandLabel own_label,
                         float peak_flux, const PsfStampGeometry &geometry, std::span<std::int32_t> distance)
{
  const std::int32_t radius = geometry.radius;
  const std::int32_t width = 2 * radius + 1;
  const size_t n_stamp = static_cast<size_t>(width * width);
  BREIFAST_CHECK(stamp.size() == n_stamp && distance.size() == n_stamp,
                 "the stamp and the distances hold (2 radius + 1)^2 values");
  BREIFAST_CHECK(geometry.region.size() == n_stamp && geometry.core_template.size() == n_stamp,
                 "the region and the core template hold (2 radius + 1)^2 values");
  BREIFAST_CHECK(labels.size() == n_y * n_x, "the labels hold n_y * n_x pixels");

  // 1. pixels of the other islands in the stamp, then the L1 distance to them (two raster passes)
  const std::int32_t rows = static_cast<std::int32_t>(n_y);
  const std::int32_t columns = static_cast<std::int32_t>(n_x);
  constexpr std::int32_t far = std::numeric_limits<std::int32_t>::max() / 2;
  bool any_other = false;
  for (std::int32_t i = 0; i < width; ++i)
  {
    const std::int32_t y = peak_y - radius + i;
    for (std::int32_t j = 0; j < width; ++j)
    {
      const std::int32_t x = peak_x - radius + j;
      const bool inside = y >= 0 && y < rows && x >= 0 && x < columns;
      const common::IslandLabel label = inside ? labels[static_cast<size_t>(y * columns + x)] : 0;
      const bool other = label > 0 && label != own_label;
      distance[static_cast<size_t>(i * width + j)] = other ? 0 : far;
      any_other = any_other || other;
    }
  }
  if (any_other)
  {
    for (std::int32_t i = 0; i < width; ++i)
    {
      for (std::int32_t j = 0; j < width; ++j)
      {
        std::int32_t &d = distance[static_cast<size_t>(i * width + j)];
        if (i > 0)
        {
          d = std::min(d, distance[static_cast<size_t>((i - 1) * width + j)] + 1);
        }
        if (j > 0)
        {
          d = std::min(d, distance[static_cast<size_t>(i * width + j - 1)] + 1);
        }
      }
    }
    for (std::int32_t i = width - 1; i >= 0; --i)
    {
      for (std::int32_t j = width - 1; j >= 0; --j)
      {
        std::int32_t &d = distance[static_cast<size_t>(i * width + j)];
        if (i < width - 1)
        {
          d = std::min(d, distance[static_cast<size_t>((i + 1) * width + j)] + 1);
        }
        if (j < width - 1)
        {
          d = std::min(d, distance[static_cast<size_t>(i * width + j + 1)] + 1);
        }
      }
    }
  }

  // 2. one pass over the stamp
  const float sign = peak_flux >= 0.F ? 1.F : -1.F;
  double annulus_max = -1.;
  double annulus_max_without_others = -1.;
  double core_sum = 0.;
  double core_sum2 = 0.;
  double core_cross = 0.;
  float core_min = std::numeric_limits<float>::infinity();
  float core_max = -std::numeric_limits<float>::infinity();
  bool core_has_nan = false;
  for (size_t k = 0; k < n_stamp; ++k)
  {
    const float value = stamp[k];
    if (geometry.region[k] == PsfRegion::annulus && value != 0.F)
    {
      // std::max keeps its first argument against NaN, so NaN pixels are skipped
      annulus_max = std::max(annulus_max, static_cast<double>(std::abs(value)));
      if (!any_other || distance[k] > geometry.dilation_steps)
      {
        annulus_max_without_others = std::max(annulus_max_without_others, static_cast<double>(std::abs(value)));
      }
    }
    else if (geometry.region[k] == PsfRegion::core)
    {
      const double a = static_cast<double>(value * sign);
      core_sum += a;
      core_sum2 += a * a;
      core_cross += a * geometry.core_template[k];
      core_min = std::min(core_min, value);
      core_max = std::max(core_max, value);
      core_has_nan = core_has_nan || std::isnan(value);
    }
  }

  // 3. ratios and correlation
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  const float abs_peak = std::abs(peak_flux);
  PsfShape shape{};
  shape.isolation = annulus_max >= 0. ? static_cast<double>(abs_peak / static_cast<float>(annulus_max)) : nan;
  shape.isolation_without_others = annulus_max_without_others >= 0.
                                       ? static_cast<double>(abs_peak / static_cast<float>(annulus_max_without_others))
                                       : nan;
  if (core_has_nan || !(core_min < core_max) || geometry.core_template_sum2 == 0.)
  {
    shape.core_correlation = nan;
  }
  else
  {
    const double core_variance = core_sum2 - core_sum * core_sum / static_cast<double>(geometry.n_core);
    const double r = core_cross / std::sqrt(core_variance * geometry.core_template_sum2);
    shape.core_correlation = std::isnan(r) ? r : std::clamp(r, -1., 1.);
  }
  return shape;
}

} // namespace breifast::plane_lot::detail
