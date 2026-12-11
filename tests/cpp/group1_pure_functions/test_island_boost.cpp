#include <cmath>
#include <limits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cpu/islands.hpp"

using breifast::common::IslandLabel;
using breifast::islands::fill_island;
using breifast::islands::island_boost;
using breifast::islands::IslandLabels;
using Catch::Approx;

namespace
{
/**
 * \brief A 6x7 label image with three islands, and a baseline flux image.
 *
 * The baseline is generated with numpy (default_rng seed 5: normal(0, 1) with the values below 0.3 in magnitude
 * replaced by 0.5).
 */
constexpr size_t n_y = 6;
constexpr size_t n_x = 7;

const std::vector<IslandLabel> labels = {
    0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 2, 2, 3, 0, 0, 0, 0, 0, 2, 3, 3, 0, 0, 0, 0, 0,
};

const std::vector<float> baseline = {
    -0.8019314408302307F, -1.3243589401245117F, 0.5F,                 0.4204452335834503F, 1.1360465288162231F,
    0.5F,                 -0.5526472926139832F, -0.7847803831100464F, 0.7487457990646362F, 1.6347830295562744F,
    0.5F,                 -1.2333287000656128F, -0.9582651853561401F, 1.600019097328186F,  0.5F,
    -1.7321348190307617F, 0.5F,                 -1.1632260084152222F, -0.6292880773544312F, -0.4880058169364929F,
    -0.7133134007453918F, 0.5533784627914429F,  0.5F,                 -0.5894312858581543F, 0.40963783860206604F,
    0.8298553228378296F,  -1.6430233716964722F, 0.5F,                 -0.9807473421096802F, 0.5F,
    -1.2894186973571777F, 0.5F,                 0.5F,                 -0.304337739944458F,  -1.0479265451431274F,
    -0.396190345287323F,  -1.0913288593292236F, -1.3552087545394897F, 0.5F,                 -1.1093499660491943F,
    1.1702960729599F,     0.7165876626968384F,
};

/**
 * \brief An island whose bounding box is the whole `n_y x n_x` plane.
 */
IslandLabels::PeakInfo whole_plane(size_t n_y, size_t n_x)
{
  IslandLabels::PeakInfo peak;
  peak.y_end = n_y;
  peak.x_end = n_x;
  return peak;
}

IslandLabels::PeakInfo island_with_box(size_t y_begin, size_t y_end, size_t x_begin, size_t x_end)
{
  IslandLabels::PeakInfo peak;
  peak.y_begin = y_begin;
  peak.y_end = y_end;
  peak.x_begin = x_begin;
  peak.x_end = x_end;
  return peak;
}
} // namespace

TEST_CASE("island_boost matches numpy for three islands of a seeded-random baseline", "[island_boost]")
{
  // numpy, flux 7.5: r = flux / baseline[labels == L], boost = r[np.argmax(np.abs(r))].
  // Label 1: r = [-5.66, 15, 17.84, 4.59]     -> 17.838232040405273 (the largest, not the first).
  // Label 2: r = [-4.56, 15, -7.16]           -> 15.
  // Label 3: r = [-7.65, -18.93, -6.87]       -> -18.930294036865234 (a negative ratio wins on its magnitude).
  REQUIRE(labels.size() == n_y * n_x);
  REQUIRE(baseline.size() == n_y * n_x);

  CHECK_THAT(island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 1, 7.5F),
             Catch::Matchers::WithinRel(17.838232040405273, 1e-6));
  CHECK_THAT(island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 2, 7.5F),
             Catch::Matchers::WithinRel(15.0, 1e-6));
  CHECK_THAT(island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 3, 7.5F),
             Catch::Matchers::WithinRel(-18.930294036865234, 1e-6));
}

TEST_CASE("island_boost gives the first pixel in raster order when two ratios tie on magnitude", "[island_boost]")
{
  // flux 1 over baselines 0.5 and -0.5 gives ratios 2 and -2. numpy argmax of np.abs([2, -2]) is 0, then of
  // np.abs([-2, 2]) is 0 again: the first pixel wins and keeps its sign.
  const std::vector<IslandLabel> two_pixels = {1, 1};
  CHECK(island_boost(two_pixels, std::vector<float>{0.5F, -0.5F}, 2, whole_plane(1, 2), 1, 1.F) == 2.F);
  CHECK(island_boost(two_pixels, std::vector<float>{-0.5F, 0.5F}, 2, whole_plane(1, 2), 1, 1.F) == -2.F);

  // The same tie across rows: raster order puts (0, 1) before (1, 0).
  const std::vector<IslandLabel> diagonal = {0, 1, 1, 0};
  CHECK(island_boost(diagonal, std::vector<float>{9.F, -0.5F, 0.5F, 9.F}, 2, whole_plane(2, 2), 1, 1.F) == -2.F);
}

TEST_CASE("island_boost is the plain ratio for a one-pixel island and infinite where the baseline is 0",
          "[island_boost]")
{
  // numpy: 6 / 4 = 1.5 for the one-pixel island, other islands and background do not enter.
  const std::vector<IslandLabel> image = {2, 0, 1, 0, 3, 3};
  const std::vector<float> flux_baseline = {100.F, 100.F, 4.F, 100.F, 100.F, 0.F};
  CHECK(island_boost(image, flux_baseline, 3, whole_plane(2, 3), 1, 6.F) == 1.5F);

  // Island 3 has a finite ratio (6 / 100) and a pixel with baseline 0. That pixel gives +inf or -inf by the sign of the
  // flux and wins the argmax.
  CHECK(island_boost(image, flux_baseline, 3, whole_plane(2, 3), 3, 6.F) == std::numeric_limits<float>::infinity());
  CHECK(island_boost(image, flux_baseline, 3, whole_plane(2, 3), 3, -6.F) == -std::numeric_limits<float>::infinity());
}

TEST_CASE("island_boost leaves NaN ratios out, and is NaN when every ratio is NaN", "[island_boost]")
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<IslandLabel> three_pixels = {1, 1, 1};
  // flux 1: a NaN ratio at the first pixel, then 2 and -4
  CHECK(island_boost(three_pixels, std::vector<float>{nan, 0.5F, -0.25F}, 3, whole_plane(1, 3), 1, 1.F) == -4.F);
  // a NaN ratio after the largest one
  CHECK(island_boost(three_pixels, std::vector<float>{0.5F, nan, -1.F}, 3, whole_plane(1, 3), 1, 1.F) == 2.F);
  // flux 0: 0 / 0 and 0 / NaN are NaN
  CHECK(std::isnan(island_boost(three_pixels, std::vector<float>{0.F, nan, 0.F}, 3, whole_plane(1, 3), 1, 0.F)));
}

TEST_CASE("island_boost over the island's bounding box gives the same value as over the whole plane", "[island_boost]")
{
  // The bounding boxes of the three islands of the 6x7 label image.
  CHECK(island_boost(labels, baseline, n_x, island_with_box(0, 2, 1, 4), 1, 7.5F) ==
        island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 1, 7.5F));
  CHECK(island_boost(labels, baseline, n_x, island_with_box(3, 5, 5, 7), 2, 7.5F) ==
        island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 2, 7.5F));
  CHECK(island_boost(labels, baseline, n_x, island_with_box(4, 6, 0, 2), 3, 7.5F) ==
        island_boost(labels, baseline, n_x, whole_plane(n_y, n_x), 3, 7.5F));
}

TEST_CASE("fill_island writes the pixels of its island only, also where another island shares the bounding box",
          "[fill_island]")
{
  // Island 1 is an L whose bounding box (rows 0..2, columns 0..2) holds a pixel of island 2 at (1, 1).
  const std::vector<IslandLabel> nested = {
      1, 1, 1, 1, 2, 0, 1, 0, 0,
  };
  std::vector<float> image(9, -1.F);

  fill_island(nested, 3, island_with_box(0, 3, 0, 3), 1, 5.F, image);

  CHECK(image == std::vector<float>{5.F, 5.F, 5.F, 5.F, -1.F, -1.F, 5.F, -1.F, -1.F});
}
