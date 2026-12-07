#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <tuple>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "cpu/island_stamps.hpp"

using breifast::common::IslandLabel;
using breifast::plane_lot::detail::build_psf_stamp_geometry;
using breifast::plane_lot::detail::PsfRegion;
using breifast::plane_lot::detail::PsfShape;
using breifast::plane_lot::detail::PsfStampGeometry;
using breifast::plane_lot::detail::stamp_extract;
using breifast::plane_lot::detail::stamp_psf_shape;
using Catch::Approx;

namespace
{
constexpr size_t plane_n = 41; // the plane tests use a 41 x 41 plane

/**
 * \brief A 41 x 41 plane of `T` zeros with the given (y, x, value) pixels set.
 */
template <typename T> std::vector<T> plane_with(std::initializer_list<std::tuple<size_t, size_t, T>> pixels)
{
  std::vector<T> plane(plane_n * plane_n, T{});
  for (const auto &[y, x, value] : pixels)
  {
    plane[y * plane_n + x] = value;
  }
  return plane;
}

/**
 * \brief Extracts the stamp of `geometry` around the peak and runs stamp_psf_shape on it.
 */
PsfShape run_psf_shape(const std::vector<float> &plane, const std::vector<IslandLabel> &labels, std::int32_t peak_y,
                       std::int32_t peak_x, IslandLabel own_label, float peak_flux, const PsfStampGeometry &geometry)
{
  const size_t width = static_cast<size_t>(2 * geometry.radius + 1);
  std::vector<float> stamp(width * width);
  stamp_extract(plane, plane_n, plane_n, peak_y, peak_x, geometry.radius, stamp);
  std::vector<std::int32_t> distance(width * width);
  return stamp_psf_shape(stamp, labels, plane_n, plane_n, peak_y, peak_x, own_label, peak_flux, geometry, distance);
}

/**
 * \brief Runs stamp_psf_shape on a stamp given directly, centred in a 41 x 41 plane without islands.
 */
PsfShape run_psf_shape_on_stamp(const std::vector<float> &stamp, float peak_flux, const PsfStampGeometry &geometry)
{
  const std::vector<IslandLabel> labels(plane_n * plane_n, 0);
  std::vector<std::int32_t> distance(stamp.size());
  return stamp_psf_shape(stamp, labels, plane_n, plane_n, 20, 20, 1, peak_flux, geometry, distance);
}

/**
 * \brief A stamp of `geometry` whose pixel at offset (dy, dx) from the centre is `value_at(dy, dx)`.
 */
template <typename F> std::vector<float> stamp_from(const PsfStampGeometry &geometry, F value_at)
{
  const std::int32_t radius = geometry.radius;
  const std::int32_t width = 2 * radius + 1;
  std::vector<float> stamp(static_cast<size_t>(width * width));
  for (std::int32_t i = 0; i < width; ++i)
  {
    for (std::int32_t j = 0; j < width; ++j)
    {
      stamp[static_cast<size_t>(i * width + j)] = value_at(i - radius, j - radius);
    }
  }
  return stamp;
}

/**
 * \brief The unnormalised beam Gaussian of sigma 1, without rotation.
 */
double unit_gaussian(std::int32_t dy, std::int32_t dx)
{
  return std::exp(-static_cast<double>(dy * dy + dx * dx) / 2.);
}
} // namespace

TEST_CASE("build_psf_stamp_geometry sizes the stamp and its regions from the beam FWHM", "[stamp_psf_shape]")
{
  // sigma 1: fw = 2.355, core r <= 3.5325, annulus 4.71 <= r <= 14.13, radius ceil(14.13) = 15.
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);

  CHECK(geometry.fwhm == Approx(2.355));
  CHECK(geometry.radius == 15);
  CHECK(geometry.dilation_steps == 2);
  const size_t width = 31;
  REQUIRE(geometry.region.size() == width * width);
  const auto region_at = [&](size_t i, size_t j) { return geometry.region[i * width + j]; };
  CHECK(region_at(15, 15) == PsfRegion::core);
  CHECK(region_at(15, 18) == PsfRegion::core);    // r = 3
  CHECK(region_at(15, 19) == PsfRegion::none);    // r = 4, between the core and the annulus
  CHECK(region_at(15, 20) == PsfRegion::annulus); // r = 5
  CHECK(region_at(0, 0) == PsfRegion::none);      // r = 21.2, beyond 6 fw
  // lattice points with i^2 + j^2 <= 12: 1 + 4 + 4 + 4 + 8 + 4 + 4 + 8 for i^2 + j^2 = 0, 1, 2, 4, 5, 8, 9, 10
  CHECK(geometry.n_core == 37);
  double template_sum = 0.;
  for (const double value : geometry.core_template)
  {
    template_sum += value;
  }
  CHECK(template_sum == Approx(0.).margin(1e-12));

  // pad - 1 = 9 caps the radius
  CHECK(build_psf_stamp_geometry(1., 1., 0., 10).radius == 9);
}

TEST_CASE("build_psf_stamp_geometry keeps the FWHM at 1 pixel or more", "[stamp_psf_shape]")
{
  const auto geometry = build_psf_stamp_geometry(1e-6, 1e-6, 0., 100);

  CHECK(geometry.fwhm == 1.);
  CHECK(geometry.dilation_steps == 1);
  CHECK(geometry.radius == 6);
}

TEST_CASE("stamp_psf_shape divides the peak by the largest annulus pixel", "[stamp_psf_shape]")
{
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);
  const auto labels = plane_with<IslandLabel>({{20, 20, 1}});

  // The -4 is at r = 5, in the annulus. The NaN at r = 6 comes first in raster order and is skipped.
  const auto with_annulus =
      plane_with<float>({{20, 20, 8.F}, {20, 25, -4.F}, {20, 14, std::numeric_limits<float>::quiet_NaN()}});
  const auto without_annulus = plane_with<float>({{20, 20, 8.F}, {20, 22, 5.F}}); // r = 2: core

  const auto shape = run_psf_shape(with_annulus, labels, 20, 20, 1, 8.F, geometry);
  const auto empty = run_psf_shape(without_annulus, labels, 20, 20, 1, 8.F, geometry);

  CHECK(shape.isolation == 2.);
  CHECK(shape.isolation_without_others == 2.);
  CHECK(std::isnan(empty.isolation));
  CHECK(std::isnan(empty.isolation_without_others));
}

TEST_CASE("stamp_psf_shape leaves out the annulus pixels near another island", "[stamp_psf_shape]")
{
  // The other island (label 2) is the 6 at (20, 28); the 4 at (20, 26) is 2 steps from it, within dilation_steps = 2.
  // The 2 at (10, 20) is 2 steps from a pixel of the detection's own island (label 1), which does not exclude it.
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);
  const auto plane = plane_with<float>({{20, 20, 8.F}, {20, 28, 6.F}, {20, 26, 4.F}, {10, 20, 2.F}});
  const auto labels = plane_with<IslandLabel>({{20, 20, 1}, {12, 20, 1}, {20, 28, 2}});

  const auto shape = run_psf_shape(plane, labels, 20, 20, 1, 8.F, geometry);

  CHECK(shape.isolation == static_cast<double>(8.F / 6.F));
  CHECK(shape.isolation_without_others == 4.);
}

TEST_CASE("stamp_psf_shape correlates the sign-corrected core with the beam template", "[stamp_psf_shape]")
{
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);

  const auto scaled = stamp_from(geometry, [](std::int32_t dy, std::int32_t dx)
                                 { return static_cast<float>(3. * unit_gaussian(dy, dx)); });
  const auto negated = stamp_from(geometry, [](std::int32_t dy, std::int32_t dx)
                                  { return static_cast<float>(-3. * unit_gaussian(dy, dx)); });

  CHECK(run_psf_shape_on_stamp(scaled, 3.F, geometry).core_correlation == Approx(1.).margin(1e-6));
  CHECK(run_psf_shape_on_stamp(negated, -3.F, geometry).core_correlation == Approx(1.).margin(1e-6));
}

TEST_CASE("stamp_psf_shape matches a two-pass Pearson correlation of the core", "[stamp_psf_shape]")
{
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);
  const auto perturbed = [](std::int32_t dy, std::int32_t dx)
  { return static_cast<float>(unit_gaussian(dy, dx) + 0.1 * static_cast<double>((dy * 7 + dx * 3 + 100) % 11 - 5)); };
  const auto stamp = stamp_from(geometry, perturbed);

  // two-pass reference over the core, r <= 1.5 fw
  std::vector<double> data, model;
  for (std::int32_t dy = -geometry.radius; dy <= geometry.radius; ++dy)
  {
    for (std::int32_t dx = -geometry.radius; dx <= geometry.radius; ++dx)
    {
      if (std::hypot(static_cast<double>(dy), static_cast<double>(dx)) <= 1.5 * geometry.fwhm)
      {
        data.push_back(perturbed(dy, dx));
        model.push_back(unit_gaussian(dy, dx));
      }
    }
  }
  double data_mean = 0., model_mean = 0.;
  for (size_t k = 0; k < data.size(); ++k)
  {
    data_mean += data[k];
    model_mean += model[k];
  }
  data_mean /= static_cast<double>(data.size());
  model_mean /= static_cast<double>(model.size());
  double cross = 0., data_sum2 = 0., model_sum2 = 0.;
  for (size_t k = 0; k < data.size(); ++k)
  {
    cross += (data[k] - data_mean) * (model[k] - model_mean);
    data_sum2 += (data[k] - data_mean) * (data[k] - data_mean);
    model_sum2 += (model[k] - model_mean) * (model[k] - model_mean);
  }
  const double expected = cross / std::sqrt(data_sum2 * model_sum2);
  REQUIRE(expected > -0.9);
  REQUIRE(expected < 0.9); // the perturbation keeps the reference away from the clamp

  CHECK(run_psf_shape_on_stamp(stamp, 1.F, geometry).core_correlation == Approx(expected).epsilon(1e-9));
}

TEST_CASE("stamp_psf_shape gives a NaN correlation for a constant core or a NaN in it", "[stamp_psf_shape]")
{
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);
  const auto constant = stamp_from(geometry, [](std::int32_t, std::int32_t) { return 1.F; });
  const auto with_nan = stamp_from(geometry,
                                   [](std::int32_t dy, std::int32_t dx)
                                   {
                                     return dy == 0 && dx == 1 ? std::numeric_limits<float>::quiet_NaN()
                                                               : static_cast<float>(unit_gaussian(dy, dx));
                                   });

  CHECK(std::isnan(run_psf_shape_on_stamp(constant, 1.F, geometry).core_correlation));
  CHECK(std::isnan(run_psf_shape_on_stamp(with_nan, 1.F, geometry).core_correlation));
}

TEST_CASE("stamp_psf_shape does not count the pixels off the plane as another island", "[stamp_psf_shape]")
{
  // Peak (2, 2): the stamp reaches 13 rows and columns past the plane edges. The 4 at (0, 7) is in the annulus (r
  // = 5.4) and 1 step from the row above the plane, so counting the off-plane pixels as an island would leave it out.
  const auto geometry = build_psf_stamp_geometry(1., 1., 0., 100);
  const auto plane = plane_with<float>({{2, 2, 8.F}, {0, 7, 4.F}});
  const auto labels = plane_with<IslandLabel>({{2, 2, 1}});

  const auto shape = run_psf_shape(plane, labels, 2, 2, 1, 8.F, geometry);

  CHECK(shape.isolation == 2.);
  CHECK(shape.isolation_without_others == 2.);
}
