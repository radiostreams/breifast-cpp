#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/views/xview.hpp>

#include "cpu/island_stamps.hpp"

using breifast::plane_lot::detail::DonutStats;
using breifast::plane_lot::detail::stamp_extract;
using breifast::plane_lot::detail::window_donut_stats;

namespace
{
/**
 * \brief window_donut_stats() of the window that covers a whole square stamp, read as a plane.
 *
 * \param stamp          `[2 * radius + 1, 2 * radius + 1]` values, row major
 * \param radius         stamp half-width
 * \param inner_boxsize  half-width of the inner box
 * \param donut          [out] workspace of window_donut_stats()
 * \param histogram      [out] workspace of window_donut_stats()
 * \return the spread of the nonzero pixels outside the inner box
 */
DonutStats whole_stamp_stats(const std::vector<float> &stamp, std::int32_t radius, std::int32_t inner_boxsize,
                             std::vector<float> &donut, std::vector<std::uint32_t> &histogram)
{
  const auto size = static_cast<size_t>(2 * radius + 1);
  return window_donut_stats(stamp, size, size, radius, radius, radius, inner_boxsize, donut, histogram);
}

/**
 * \brief Zeros the `(2 * inner_boxsize + 1)^2` block at the centre of a square stamp, clipped to the stamp.
 *
 * \param stamp          [in,out] `[2 * radius + 1, 2 * radius + 1]` values, row major
 * \param radius         stamp half-width
 * \param inner_boxsize  half-width of the block
 */
void zero_inner_box(std::vector<float> &stamp, std::int32_t radius, std::int32_t inner_boxsize)
{
  const auto size = static_cast<size_t>(2 * radius + 1);
  const std::int32_t half = std::min(inner_boxsize, radius);
  for (std::int32_t y = radius - half; y <= radius + half; ++y)
  {
    for (std::int32_t x = radius - half; x <= radius + half; ++x)
    {
      stamp[static_cast<size_t>(y) * size + static_cast<size_t>(x)] = 0.F;
    }
  }
}

/**
 * \brief The donut stats as the detection loop wrote them with xtensor expressions, over the nonzero stamp pixels.
 */
DonutStats xtensor_donut_stats(const std::vector<float> &stamp, std::int32_t radius)
{
  const auto size = static_cast<size_t>(2 * radius + 1);
  const auto sub_image = xt::adapt(stamp.data(), stamp.size(), xt::no_ownership(), std::array<size_t, 2>{size, size});
  const auto donut = xt::filter(sub_image, xt::not_equal(sub_image, 0.F));
  const auto rms = donut.size() == 0 ? 0.F : xt::stddev(donut)();
  const auto lmad = donut.size() == 0 ? 0.F : xt::median(xt::abs(donut)) * 1.4826F;
  return {rms, lmad};
}
} // namespace

TEST_CASE("window_donut_stats matches numpy on a seeded-random 9x9 stamp with a zeroed centre", "[window_donut_stats]")
{
  // numpy (default_rng seed 7, normal(0, 3), float32), then the centre 3x3 block and four more pixels set to 0.
  // 68 pixels stay nonzero. Reference: np.std(nz) and np.median(np.abs(nz)) * np.float32(1.4826).
  const std::vector<float> stamp = {
      0.0F,         0.8962366F,   -0.82241356F, -2.6717756F, -1.3640124F, -2.9749396F,  0.18043081F,  4.0206456F,   -1.4766196F,
      -1.8614247F,  1.4695262F,   1.0706611F,   0.31624275F, -2.7914042F, -0.087755464F, 2.0859096F,  -4.032644F,   -1.3728473F,
      -5.703668F,   -3.8686132F,  -5.525205F,   -0.7052734F, -3.8023396F, 0.81379306F,  0.47025326F,  0.0F,         -7.550279F,
      -1.6160787F,  -0.14550284F, 0.33992696F,  0.0F,        0.0F,        0.0F,         -2.4265118F,  3.1826959F,   -2.422604F,
      -0.097565114F, 2.6531696F,  -1.7508013F,  0.0F,        0.0F,        0.0F,         -3.6751676F,  0.22842069F,  4.0764704F,
      0.0F,         2.5781481F,   0.3580621F,   0.0F,        0.0F,        0.0F,         -3.5978668F,  0.22354868F,  1.7300688F,
      -0.56634635F, 2.0487309F,   -0.19955195F, 2.0017426F,  4.315568F,   -2.0269868F,  0.6094158F,   -1.3899227F,  0.38180524F,
      -3.5615835F,  -1.7379048F,  -0.58858794F, 2.6962917F,  3.435666F,   -3.9705834F,  -2.383927F,   1.9407103F,   -5.977259F,
      -1.3895096F,  -0.2918608F,  3.771045F,    0.0F,        -0.9816403F, -1.1057277F,  -0.7505862F,  4.570588F,    -1.2840748F,
  };
  REQUIRE(stamp.size() == 81);

  std::vector<float> donut;
  std::vector<std::uint32_t> histogram;
  const auto stats = whole_stamp_stats(stamp, 4, 1, donut, histogram);

  CHECK_THAT(stats.stddev, Catch::Matchers::WithinRel(2.610630869687416, 1e-6));
  CHECK_THAT(stats.lmad, Catch::Matchers::WithinRel(static_cast<double>(2.5861778259277344F), 1e-6));
}

TEST_CASE("window_donut_stats averages the two middle ranks for an even count of nonzero pixels",
          "[window_donut_stats]")
{
  // 3x3 stamp with two nonzero pixels, -3 and 5. numpy: np.std([-3, 5]) = 4 (population), np.median([3, 5]) = 4, so
  // lmad is 4 * 1.4826. The sign of -3 matters for the spread and disappears in the absolute median.
  const std::vector<float> stamp = {
      0.F, -3.F, 0.F,
      0.F, 0.F,  0.F,
      5.F, 0.F,  0.F,
  };

  std::vector<float> donut;
  std::vector<std::uint32_t> histogram;
  const auto stats = whole_stamp_stats(stamp, 1, 0, donut, histogram);

  CHECK_THAT(stats.stddev, Catch::Matchers::WithinRel(4.0, 1e-12));
  CHECK_THAT(stats.lmad, Catch::Matchers::WithinRel(static_cast<double>(4.F * 1.4826F), 1e-6));
}

TEST_CASE("window_donut_stats gives zeros for an all-zero window and a zero spread for one nonzero pixel",
          "[window_donut_stats]")
{
  std::vector<float> donut;
  std::vector<std::uint32_t> histogram;
  // No donut pixel: both statistics are 0 (the empty-selection guard), for radius 0 and a larger window.
  const auto empty_small = whole_stamp_stats(std::vector<float>{0.F}, 0, 0, donut, histogram);
  CHECK(empty_small.stddev == 0.0);
  CHECK(empty_small.lmad == 0.F);

  const auto empty_large = whole_stamp_stats(std::vector<float>(25, 0.F), 2, 0, donut, histogram);
  CHECK(empty_large.stddev == 0.0);
  CHECK(empty_large.lmad == 0.F);

  // One nonzero pixel: np.std([-2.5]) = 0 and np.median([2.5]) * 1.4826 = 3.7065.
  std::vector<float> one(25, 0.F);
  one[7] = -2.5F;
  const auto single = whole_stamp_stats(one, 2, 0, donut, histogram);
  CHECK(single.stddev == 0.0);
  CHECK_THAT(single.lmad, Catch::Matchers::WithinRel(static_cast<double>(3.7065F), 1e-6));
}

TEST_CASE("window_donut_stats gives the floats of the xtensor expressions", "[window_donut_stats]")
{
  // Normal stamps of several sizes and scales, with an inner box of zeros, a few more zeros (some of them -0) and an
  // odd or even count of nonzero pixels; the 401 x 401 stamp is the donut of a boxsize of 400.
  std::mt19937 generator(3);
  std::vector<float> donut;
  std::vector<std::uint32_t> histogram;
  for (const std::int32_t radius : {1, 2, 4, 7, 20, 64, 200})
  {
    for (const float scale : {1e-3F, 1.F, 3e4F})
    {
      for (const std::int32_t extra_zero : {0, 1})
      {
        const auto size = static_cast<size_t>(2 * radius + 1);
        std::normal_distribution<float> normal(0.1F * scale, scale);
        std::vector<float> stamp(size * size);
        for (auto &value : stamp)
        {
          value = normal(generator);
        }
        const std::int32_t inner = radius / 3;
        zero_inner_box(stamp, radius, inner);
        stamp[0] = -0.F;
        if (extra_zero != 0)
        {
          stamp[size - 1] = 0.F;
        }

        const auto expected = xtensor_donut_stats(stamp, radius);
        const auto stats = whole_stamp_stats(stamp, radius, inner, donut, histogram);
        INFO("radius " << radius << ", scale " << scale << ", extra zero " << extra_zero);
        CHECK(stats.stddev == expected.stddev);
        CHECK(stats.lmad == expected.lmad);
      }
    }
  }
}

TEST_CASE("window_donut_stats gives the stats of the stamp with its inner box zeroed", "[window_donut_stats]")
{
  // A 40 x 57 plane with zeros and, every other trial, NaNs; windows inside, across the edges and corners, larger than
  // the plane, and inner boxes from the centre pixel to wider than the window. The stamp is stamp_extract()'s, with
  // zeros outside the plane.
  constexpr size_t n_y = 40;
  constexpr size_t n_x = 57;
  std::mt19937 generator(5);
  std::normal_distribution<float> normal(0.F, 1.F);
  std::vector<float> plane(n_y * n_x);
  std::vector<float> stamp;
  std::vector<float> donut;
  std::vector<std::uint32_t> histogram;
  for (int trial = 0; trial < 400; ++trial)
  {
    for (auto &value : plane)
    {
      const auto draw = generator() % 20;
      value = draw == 0                       ? 0.F
              : (draw == 1 && trial % 2 == 1) ? std::numeric_limits<float>::quiet_NaN()
                                              : normal(generator);
    }
    const std::int32_t radius = std::array<std::int32_t, 6>{0, 1, 3, 10, 25, 45}[trial % 6];
    const std::int32_t inner_boxsize = std::array<std::int32_t, 4>{0, 2, 5, 60}[(trial / 6) % 4];
    const auto centre_y = static_cast<std::int32_t>(generator() % n_y);
    const auto centre_x = static_cast<std::int32_t>(generator() % n_x);

    const auto size = static_cast<size_t>(2 * radius + 1);
    stamp.resize(size * size);
    stamp_extract(plane, n_y, n_x, centre_y, centre_x, radius, stamp);
    zero_inner_box(stamp, radius, inner_boxsize);
    const auto expected = xtensor_donut_stats(stamp, radius);
    bool expected_nan = false;
    float expected_extreme = 0.F;
    for (const float value : stamp)
    {
      expected_nan = expected_nan || std::isnan(value);
      if (!std::isnan(value))
      {
        expected_extreme = std::max(expected_extreme, std::abs(value));
      }
    }

    const auto stats = window_donut_stats(plane, n_y, n_x, centre_y, centre_x, radius, inner_boxsize, donut, histogram);
    INFO("trial " << trial << ", centre (" << centre_y << ", " << centre_x << "), radius " << radius << ", inner box "
                  << inner_boxsize);
    CHECK((stats.stddev == expected.stddev || (std::isnan(stats.stddev) && std::isnan(expected.stddev))));
    if (!expected_nan)
    {
      CHECK(stats.lmad == expected.lmad);
    }
    CHECK(stats.has_nan == expected_nan);
    CHECK(stats.extreme == expected_extreme);
  }
}
