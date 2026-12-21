#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cpu/islands.hpp"

#include "../test_helpers.hpp"

using namespace breifast::islands;

TEST_CASE("label_islands on an all-false mask finds no islands", "[label_islands]")
{
  const auto mask = make_mask({{false, false, false}, {false, false, false}, {false, false, false}});
  const auto image = make_plane({{1.F, 2.F, 3.F}, {4.F, 5.F, 6.F}, {7.F, 8.F, 9.F}});
  const auto local_noise = make_plane({{1.F, 1.F, 1.F}, {1.F, 1.F, 1.F}, {1.F, 1.F, 1.F}});

  const auto result = label_islands(mask, image, local_noise);

  CHECK(result.peak_per_label.empty());
  for (size_t i_y = 0; i_y < 3; ++i_y)
  {
    for (size_t i_x = 0; i_x < 3; ++i_x)
    {
      CHECK(result.labels(i_y, i_x) == 0);
    }
  }
}

TEST_CASE("label_islands on a single rectangular island reports correct size, peak and local_noise",
         "[label_islands]")
{
  const auto mask = make_mask({{false, true, true}, {false, true, true}, {false, false, false}});
  const auto image = make_plane({{0.F, 2.F, -9.F}, {0.F, 5.F, 3.F}, {0.F, 0.F, 0.F}});
  const auto local_noise = make_plane({{0.F, 1.F, 4.F}, {0.F, 2.F, 3.F}, {0.F, 0.F, 0.F}});

  const auto result = label_islands(mask, image, local_noise);

  REQUIRE(result.peak_per_label.size() == 1);
  const auto &peak = result.peak_per_label.front();
  CHECK(peak.island_size == 4);
  CHECK_THAT(peak.value, Catch::Matchers::WithinRel(9.F)); // |-9| is the largest abs value in the island
  CHECK(peak.coordinates.first == 0);      // y
  CHECK(peak.coordinates.second == 2);     // x
  CHECK_THAT(peak.local_noise, Catch::Matchers::WithinRel(4.F));

  const auto label = result.labels(0, 2);
  CHECK(label != 0);
  for (const auto &[i_y, i_x] : std::vector<std::pair<size_t, size_t>>{{0, 1}, {0, 2}, {1, 1}, {1, 2}})
  {
    CHECK(result.labels(i_y, i_x) == label);
  }
  for (const auto &[i_y, i_x] : std::vector<std::pair<size_t, size_t>>{{0, 0}, {1, 0}, {2, 0}, {2, 1}, {2, 2}})
  {
    CHECK(result.labels(i_y, i_x) == 0);
  }
}

TEST_CASE("label_islands assigns two disjoint islands independent, distinct labels", "[label_islands]")
{
  const auto mask = make_mask({{true, true, false, false, true}, {false, false, false, false, false}});
  const auto image = make_plane({{-3.F, 5.F, 0.F, 0.F, 7.F}, {0.F, 0.F, 0.F, 0.F, 0.F}});
  const auto local_noise = make_plane({{1.F, 2.F, 0.F, 0.F, 9.F}, {0.F, 0.F, 0.F, 0.F, 0.F}});

  const auto result = label_islands(mask, image, local_noise);

  REQUIRE(result.peak_per_label.size() == 2);
  const auto label_a = result.labels(0, 0);
  const auto label_b = result.labels(0, 4);
  CHECK(label_a != 0);
  CHECK(label_b != 0);
  CHECK(label_a != label_b);
  CHECK(result.labels(0, 1) == label_a);

  const auto &peak_a = result.peak_per_label.at(label_a - 1);
  CHECK(peak_a.island_size == 2);
  CHECK_THAT(peak_a.value, Catch::Matchers::WithinRel(5.F));
  CHECK(peak_a.coordinates.first == 0);
  CHECK(peak_a.coordinates.second == 1);
  CHECK_THAT(peak_a.local_noise, Catch::Matchers::WithinRel(2.F));

  const auto &peak_b = result.peak_per_label.at(label_b - 1);
  CHECK(peak_b.island_size == 1);
  CHECK_THAT(peak_b.value, Catch::Matchers::WithinRel(7.F));
  CHECK_THAT(peak_b.local_noise, Catch::Matchers::WithinRel(9.F));
}

TEST_CASE("label_islands does not merge diagonally-adjacent pixels (4-connectivity only)", "[label_islands]")
{
  // A checkerboard pattern: every true pixel only touches other true pixels diagonally, never
  // up/down/left/right, so every one must be its own island.
  const auto mask = make_mask({{true, false, true}, {false, true, false}, {true, false, true}});
  const auto image = make_plane({{1.F, 0.F, 1.F}, {0.F, 1.F, 0.F}, {1.F, 0.F, 1.F}});
  const auto local_noise = make_plane({{1.F, 0.F, 1.F}, {0.F, 1.F, 0.F}, {1.F, 0.F, 1.F}});

  const auto result = label_islands(mask, image, local_noise);

  CHECK(result.peak_per_label.size() == 5);
  for (const auto &peak : result.peak_per_label)
  {
    CHECK(peak.island_size == 1);
  }
}

TEST_CASE("label_islands merges a bridge shape into a single island via union-find", "[label_islands]")
{
  // Two provisional labels started on row 0 (columns 0 and 2) that only turn out to be the same
  // island once row 1's bridging pixel (column 1) is reached -- exercises unite(), not just simple
  // rectangles that never need a merge.
  const auto mask = make_mask({{true, false, true}, {true, true, true}});
  const auto image = make_plane({{2.F, 0.F, -8.F}, {1.F, 1.F, 1.F}});
  const auto local_noise = make_plane({{1.F, 0.F, 1.F}, {1.F, 1.F, 1.F}});

  const auto result = label_islands(mask, image, local_noise);

  REQUIRE(result.peak_per_label.size() == 1);
  const auto &peak = result.peak_per_label.front();
  CHECK(peak.island_size == 5);
  CHECK_THAT(peak.value, Catch::Matchers::WithinRel(8.F));
  CHECK(peak.coordinates.first == 0);
  CHECK(peak.coordinates.second == 2);

  const auto label = result.labels(0, 0);
  CHECK(label != 0);
  CHECK(result.labels(0, 2) == label);
  CHECK(result.labels(1, 0) == label);
  CHECK(result.labels(1, 1) == label);
  CHECK(result.labels(1, 2) == label);
}

TEST_CASE("label_islands matches a seeded-random 5x6 mask against a Python reference", "[label_islands]")
{
  // Mask/image/local_noise and every expected island stat generated by an independent Python
  // implementation (flood fill in raster order, so label IDs are assigned in the same first-encounter
  // order as the C++ two-pass union-find implementation, numpy RNG seed=11).
  const auto mask = make_mask({{true, false, false, true, true, false},
                               {true, true, false, false, true, false},
                               {false, true, true, false, false, false},
                               {false, false, false, true, false, false},
                               {true, false, true, false, false, true}});
  const auto image = make_plane({{-0.660F, -4.460F, -8.340F, 7.920F, -1.400F, -7.050F},
                                 {3.470F, -5.960F, 8.030F, -5.660F, -9.340F, -5.980F},
                                 {-3.090F, -0.620F, 8.120F, 3.950F, -3.210F, -9.660F},
                                 {-6.800F, 9.930F, -0.810F, 3.820F, -8.910F, -9.320F},
                                 {6.920F, 1.760F, -3.830F, -3.650F, -8.220F, -6.550F}});
  const auto local_noise = make_plane({{0.220F, 4.210F, 2.380F, 0.720F, 3.720F, 1.060F},
                                       {0.400F, 3.030F, 4.490F, 0.230F, 4.050F, 1.030F},
                                       {0.560F, 0.190F, 1.540F, 3.660F, 2.520F, 4.280F},
                                       {1.160F, 1.640F, 1.360F, 4.890F, 4.710F, 1.770F},
                                       {2.240F, 1.640F, 3.760F, 0.300F, 0.430F, 2.080F}});

  const auto result = label_islands(mask, image, local_noise);

  const breifast::common::IslandLabel expected_labels[5][6] = {
      {1, 0, 0, 2, 2, 0}, {1, 1, 0, 0, 2, 0}, {0, 1, 1, 0, 0, 0}, {0, 0, 0, 3, 0, 0}, {4, 0, 5, 0, 0, 6}};
  for (size_t i_y = 0; i_y < 5; ++i_y)
  {
    for (size_t i_x = 0; i_x < 6; ++i_x)
    {
      CHECK(result.labels(i_y, i_x) == expected_labels[i_y][i_x]);
    }
  }

  REQUIRE(result.peak_per_label.size() == 6);
  struct Expected
  {
    size_t label, size, y, x;
    float value, local_noise;
  };
  const std::vector<Expected> expected = {
      {1, 5, 2, 2, 8.120F, 3.030F}, {2, 3, 1, 4, 9.340F, 4.050F}, {3, 1, 3, 3, 3.820F, 4.890F},
      {4, 1, 4, 0, 6.920F, 2.240F}, {5, 1, 4, 2, 3.830F, 3.760F}, {6, 1, 4, 5, 6.550F, 2.080F},
  };
  for (const auto &e : expected)
  {
    const auto &peak = result.peak_per_label.at(e.label - 1);
    CHECK(peak.island_size == e.size);
    CHECK(peak.coordinates.first == e.y);
    CHECK(peak.coordinates.second == e.x);
    CHECK_THAT(peak.value, Catch::Matchers::WithinRel(static_cast<double>(e.value), 1e-4));
    CHECK_THAT(peak.local_noise, Catch::Matchers::WithinRel(static_cast<double>(e.local_noise), 1e-4));
  }
}

TEST_CASE("label_islands matches a seeded-random 8x8 mask against a Python reference", "[label_islands]")
{
  // Same cross-check as the 5x6 case above, larger and denser (numpy RNG seed=22), including a
  // multi-pixel island (label 4, size 4) and an island that touches the array's bottom-right border.
  const auto mask = make_mask({{false, true, true, false, false, false, false, false},
                               {true, false, false, true, false, true, true, false},
                               {false, true, false, false, false, true, true, false},
                               {false, false, false, false, false, false, false, false},
                               {true, false, false, false, false, true, true, false},
                               {false, true, false, false, false, false, false, false},
                               {true, false, false, false, false, false, false, false},
                               {false, false, false, false, false, true, true, true}});
  const auto image = make_plane({{1.840F, 3.190F, 6.390F, -4.260F, 0.320F, -0.930F, -6.590F, 9.630F},
                                 {-3.290F, 3.810F, 3.830F, 5.420F, 6.670F, 8.930F, -3.580F, 3.370F},
                                 {-3.660F, -4.040F, 5.860F, 4.990F, 4.640F, -7.540F, 9.340F, 2.570F},
                                 {-0.700F, 8.260F, -7.770F, -3.970F, -7.140F, -3.450F, 5.740F, -7.000F},
                                 {5.230F, 1.960F, -3.410F, 7.000F, -9.150F, -5.130F, 0.000F, -2.000F},
                                 {-2.300F, 9.940F, 0.980F, 3.220F, -0.880F, -6.030F, -7.920F, 5.110F},
                                 {4.460F, 9.830F, -4.970F, -2.120F, -2.490F, 1.470F, -9.040F, 5.950F},
                                 {4.660F, -8.120F, 4.250F, -3.210F, -1.360F, -5.970F, 3.760F, 1.560F}});
  const auto local_noise = make_plane({{0.210F, 0.830F, 3.690F, 0.760F, 2.390F, 3.380F, 0.930F, 2.540F},
                                       {2.160F, 0.790F, 3.960F, 0.500F, 4.150F, 1.700F, 1.860F, 1.200F},
                                       {4.290F, 4.990F, 1.020F, 3.180F, 0.310F, 2.050F, 1.180F, 3.200F},
                                       {1.090F, 3.100F, 4.810F, 1.330F, 0.730F, 4.300F, 0.360F, 3.730F},
                                       {4.470F, 0.760F, 2.620F, 4.880F, 0.840F, 4.190F, 3.390F, 0.450F},
                                       {0.940F, 4.630F, 0.420F, 1.840F, 0.270F, 1.360F, 1.150F, 3.970F},
                                       {0.500F, 0.650F, 2.760F, 1.080F, 2.650F, 0.360F, 1.020F, 1.780F},
                                       {3.620F, 4.160F, 1.030F, 2.580F, 4.290F, 2.710F, 3.980F, 4.270F}});

  const auto result = label_islands(mask, image, local_noise);

  const breifast::common::IslandLabel expected_labels[8][8] = {
      {0, 1, 1, 0, 0, 0, 0, 0}, {2, 0, 0, 3, 0, 4, 4, 0}, {0, 5, 0, 0, 0, 4, 4, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
      {6, 0, 0, 0, 0, 7, 7, 0}, {0, 8, 0, 0, 0, 0, 0, 0}, {9, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 10, 10, 10}};
  for (size_t i_y = 0; i_y < 8; ++i_y)
  {
    for (size_t i_x = 0; i_x < 8; ++i_x)
    {
      CHECK(result.labels(i_y, i_x) == expected_labels[i_y][i_x]);
    }
  }

  REQUIRE(result.peak_per_label.size() == 10);
  struct Expected
  {
    size_t label, size, y, x;
    float value, local_noise;
  };
  const std::vector<Expected> expected = {
      {1, 2, 0, 2, 6.390F, 3.690F}, {2, 1, 1, 0, 3.290F, 2.160F}, {3, 1, 1, 3, 5.420F, 0.500F},
      {4, 4, 2, 6, 9.340F, 2.050F}, {5, 1, 2, 1, 4.040F, 4.990F}, {6, 1, 4, 0, 5.230F, 4.470F},
      {7, 2, 4, 5, 5.130F, 4.190F}, {8, 1, 5, 1, 9.940F, 4.630F}, {9, 1, 6, 0, 4.460F, 0.500F},
      {10, 3, 7, 5, 5.970F, 4.270F},
  };
  for (const auto &e : expected)
  {
    const auto &peak = result.peak_per_label.at(e.label - 1);
    CHECK(peak.island_size == e.size);
    CHECK(peak.coordinates.first == e.y);
    CHECK(peak.coordinates.second == e.x);
    CHECK_THAT(peak.value, Catch::Matchers::WithinRel(static_cast<double>(e.value), 1e-4));
    CHECK_THAT(peak.local_noise, Catch::Matchers::WithinRel(static_cast<double>(e.local_noise), 1e-4));
  }
}

TEST_CASE("label_islands reports each island's bounding box, end exclusive", "[label_islands]")
{
  // Island 1 is a U whose first pixel in raster order, (0, 3), is not its leftmost: the box must still reach column 1.
  // Island 2 is the single pixel (3, 4).
  const auto mask = make_mask({{false, false, false, true, false},
                               {false, true, false, true, false},
                               {false, true, true, true, false},
                               {false, false, false, false, true}});
  const auto image = make_plane(
      {{0.F, 0.F, 0.F, 1.F, 0.F}, {0.F, 1.F, 0.F, 1.F, 0.F}, {0.F, 1.F, 1.F, 1.F, 0.F}, {0.F, 0.F, 0.F, 0.F, 1.F}});
  const auto local_noise = image;

  const auto result = label_islands(mask, image, local_noise);

  REQUIRE(result.peak_per_label.size() == 2);
  const auto &u_shape = result.peak_per_label[0];
  CHECK(u_shape.y_begin == 0);
  CHECK(u_shape.y_end == 3);
  CHECK(u_shape.x_begin == 1);
  CHECK(u_shape.x_end == 4);
  const auto &single = result.peak_per_label[1];
  CHECK(single.y_begin == 3);
  CHECK(single.y_end == 4);
  CHECK(single.x_begin == 4);
  CHECK(single.x_end == 5);
}

namespace
{
/**
 * \brief An island known only by its bounding box, end exclusive.
 */
IslandLabels::PeakInfo island_with_box(size_t y_begin, size_t y_end, size_t x_begin, size_t x_end)
{
  IslandLabels::PeakInfo peak;
  peak.y_begin = y_begin;
  peak.y_end = y_end;
  peak.x_begin = x_begin;
  peak.x_end = x_end;
  return peak;
}

// A 9 x 10 plane with cells of 4 is a 3 x 3 grid whose last row and last column of cells are partial.
constexpr size_t cells_n_x = 10;
constexpr size_t cell_size = 4;
constexpr size_t n_cells = 3 * 3;
} // namespace

TEST_CASE("label_islands refuses an image or a local noise shaped unlike the masks", "[label_islands]")
{
  const auto mask = make_mask({{false, true, true}, {false, true, true}});
  const auto plane = make_plane({{1.F, 2.F, 3.F}, {4.F, 5.F, 6.F}});
  const auto narrower = make_plane({{1.F, 2.F}, {3.F, 4.F}});
  const auto shorter = make_plane({{1.F, 2.F, 3.F}});

  CHECK_THROWS_AS(label_islands(mask, narrower, plane), std::logic_error);
  CHECK_THROWS_AS(label_islands(mask, shorter, plane), std::logic_error);
  CHECK_THROWS_AS(label_islands(mask, plane, narrower), std::logic_error);
  CHECK_THROWS_AS(label_islands(mask, plane, shorter), std::logic_error);
  CHECK_NOTHROW(label_islands(mask, plane, plane));
}

TEST_CASE("count_islands_per_cell counts the islands of each cell and the flooded cells", "[count_islands_per_cell]")
{
  // Bounding-box centres (y, x) and their cells: (0, 0), (2, 3) and (3, 1) in cell (0, 0); (1, 9) in the partial
  // column, cell (0, 2); (8, 9) in the partial corner, cell (2, 2).
  const std::vector<IslandLabels::PeakInfo> peaks = {
      island_with_box(0, 1, 0, 1),  island_with_box(1, 3, 2, 4), island_with_box(0, 2, 9, 10),
      island_with_box(8, 9, 8, 10), island_with_box(3, 4, 1, 2),
  };
  std::vector<std::int32_t> counts(n_cells, 0);

  const size_t n_flooded = count_islands_per_cell(peaks, cells_n_x, cell_size, 2, counts);

  CHECK(counts == std::vector<std::int32_t>{3, 0, 1, 0, 0, 0, 0, 0, 1});
  CHECK(n_flooded == 1); // only cell (0, 0) has more than 2 islands
  CHECK(count_islands_per_cell(peaks, cells_n_x, cell_size, 0, counts) == 3);
}

TEST_CASE("count_islands_per_cell puts an island in the cell of its bounding-box centre", "[count_islands_per_cell]")
{
  // The box starts in cell (0, 0) and spans rows 2..6, columns 2..7: its centre (4, 5) is in cell (1, 1).
  const std::vector<IslandLabels::PeakInfo> peaks = {island_with_box(2, 7, 2, 8)};
  std::vector<std::int32_t> counts(n_cells, 0);

  count_islands_per_cell(peaks, cells_n_x, cell_size, 0, counts);

  CHECK(counts == std::vector<std::int32_t>{0, 0, 0, 0, 1, 0, 0, 0, 0});
}

TEST_CASE("count_islands_per_cell overwrites the stale values of out_cell_counts", "[count_islands_per_cell]")
{
  const std::vector<IslandLabels::PeakInfo> peaks = {island_with_box(0, 1, 0, 1), island_with_box(8, 9, 8, 10)};
  std::vector<std::int32_t> from_zero(n_cells, 0);
  std::vector<std::int32_t> from_garbage(n_cells, 1000);

  const size_t n_from_zero = count_islands_per_cell(peaks, cells_n_x, cell_size, 0, from_zero);
  const size_t n_from_garbage = count_islands_per_cell(peaks, cells_n_x, cell_size, 0, from_garbage);

  CHECK(from_garbage == from_zero);
  CHECK(n_from_garbage == n_from_zero);
}

TEST_CASE("count_islands_per_cell without islands gives empty cells and no flooded cell", "[count_islands_per_cell]")
{
  std::vector<std::int32_t> counts(n_cells, 5);

  const size_t n_flooded = count_islands_per_cell({}, cells_n_x, cell_size, 0, counts);

  CHECK(counts == std::vector<std::int32_t>(n_cells, 0));
  CHECK(n_flooded == 0);
}

TEST_CASE("island_flood_status keeps the islands of a clear cell, tags or drops those of a flooded cell",
          "[island_flood_status]")
{
  // Three islands in cell (0, 0), one in cell (0, 2).
  const std::vector<IslandLabels::PeakInfo> peaks = {island_with_box(0, 1, 0, 1), island_with_box(1, 3, 2, 4),
                                                     island_with_box(3, 4, 1, 2), island_with_box(0, 2, 9, 10)};
  std::vector<std::int32_t> counts(n_cells, 0);
  count_islands_per_cell(peaks, cells_n_x, cell_size, 2, counts);

  const auto status = [&](size_t i, std::int32_t cell_hard)
  { return island_flood_status(peaks[i], counts, cells_n_x, cell_size, 2, cell_hard); };

  CHECK(status(3, 0) == FloodStatus::clear);   // 1 island <= cell_max
  CHECK(status(0, 0) == FloodStatus::dropped); // flooded, cell_hard 0 drops
  CHECK(status(0, 3) == FloodStatus::tagged);  // 3 islands <= cell_hard
  CHECK(status(1, 2) == FloodStatus::dropped); // 3 islands > cell_hard
}

namespace
{
IslandLabels::PeakInfo island_with_peak(size_t y, size_t x)
{
  IslandLabels::PeakInfo peak;
  peak.coordinates = {y, x};
  return peak;
}
} // namespace

TEST_CASE("peak_near_edge drops the peaks less than margin pixels from each border", "[peak_near_edge]")
{
  // 9 x 10 plane, margin 2: rows 2..6 and columns 2..7 are kept.
  CHECK_FALSE(peak_near_edge(island_with_peak(2, 2), 9, 10, 2));
  CHECK_FALSE(peak_near_edge(island_with_peak(6, 7), 9, 10, 2));
  CHECK(peak_near_edge(island_with_peak(1, 5), 9, 10, 2));
  CHECK(peak_near_edge(island_with_peak(4, 1), 9, 10, 2));
  CHECK(peak_near_edge(island_with_peak(7, 5), 9, 10, 2));
  CHECK(peak_near_edge(island_with_peak(4, 8), 9, 10, 2));
  // No margin keeps the corner.
  CHECK_FALSE(peak_near_edge(island_with_peak(0, 0), 9, 10, 0));
  // A margin wider than half the plane drops everything.
  CHECK(peak_near_edge(island_with_peak(4, 5), 9, 10, 5));
}

namespace
{
constexpr size_t dipole_n = 12; // the dipole tests use a 12 x 12 plane

/**
 * \brief A zero 12 x 12 plane with the given (y, x, value) pixels set.
 */
std::vector<float> dipole_plane(std::initializer_list<std::tuple<size_t, size_t, float>> pixels, float fill = 0.F)
{
  std::vector<float> plane(dipole_n * dipole_n, fill);
  for (const auto &[y, x, value] : pixels)
  {
    plane[y * dipole_n + x] = value;
  }
  return plane;
}

/**
 * \brief Runs island_dipole on a 12 x 12 plane.
 */
DipoleMeasure run_island_dipole(const std::vector<float> &plane, std::int32_t peak_y, std::int32_t peak_x,
                                float peak_flux, const std::vector<double> &x, const std::vector<double> &y,
                                const std::vector<double> &flux, double radius)
{
  return island_dipole(plane, dipole_n, dipole_n, peak_y, peak_x, peak_flux, DipoleSources{x, y, flux}, radius);
}
} // namespace

TEST_CASE("island_dipole without a source within the radius returns the defaults", "[island_dipole]")
{
  const auto plane = dipole_plane({});

  // The only source is at distance 5 from the peak (1, 1), beyond the radius 4.9.
  const auto beyond = run_island_dipole(plane, 1, 1, 2.F, {5.}, {4.}, {7.}, 4.9);
  const auto no_source = run_island_dipole(plane, 1, 1, 2.F, {}, {}, {}, 100.);

  for (const auto &measure : {beyond, no_source})
  {
    CHECK(measure.source_flux == 0.);
    CHECK(std::isnan(measure.mirror_ratio));
    CHECK(std::isnan(measure.separation));
  }
}

TEST_CASE("island_dipole measures the nearest source", "[island_dipole]")
{
  // From the peak (1, 1): the source (y, x) = (20, 20) is far, (4, 5) is at 5 (3-4-5 triangle), (1, 8) is at 7.
  const auto plane = dipole_plane({});

  const auto measure = run_island_dipole(plane, 1, 1, 2.F, {20., 5., 8.}, {20., 4., 1.}, {1., 2., 3.}, 10.);

  CHECK(measure.source_flux == 2.);
  CHECK(measure.separation == 5.);
}

TEST_CASE("island_dipole takes the largest opposite-sign pixel of the window around the mirror point",
          "[island_dipole]")
{
  // Peak (1, 1), source (4, 5): separation 5, mirror point (7, 9), window half-width round(0.6 * 5) = 3, so rows 4..10
  // and columns 6..11. The positive 10 has the peak's sign, the -8 at column 5 is just outside the window: the answer
  // is the -3, the largest negative pixel inside.
  const auto plane = dipole_plane({{8, 8, 10.F}, {7, 5, -8.F}, {5, 10, -3.F}, {9, 7, -1.F}});

  const auto measure = run_island_dipole(plane, 1, 1, 2.F, {5.}, {4.}, {7.}, 10.);

  CHECK(measure.source_flux == 7.);
  CHECK(measure.mirror_ratio == -3. / 2.);
}

TEST_CASE("island_dipole falls back to the mirror pixel when no pixel of the window has the opposite sign",
          "[island_dipole]")
{
  // Same geometry, every pixel positive: the mirror pixel (7, 9) holds 0.5.
  const auto plane = dipole_plane({{7, 9, 0.5F}}, 1.F);

  const auto measure = run_island_dipole(plane, 1, 1, 2.F, {5.}, {4.}, {7.}, 10.);

  CHECK(measure.mirror_ratio == 0.25);
}

TEST_CASE("island_dipole leaves the mirror ratio NaN off the plane or for a zero peak", "[island_dipole]")
{
  const auto plane = dipole_plane({{7, 9, -3.F}});

  // Source (8, 1) at 7 from the peak (1, 1): the mirror point (15, 1) is below the 12 rows.
  const auto off_plane = run_island_dipole(plane, 1, 1, 2.F, {1.}, {8.}, {7.}, 10.);
  // On-plane geometry of the window test, with a zero peak.
  const auto zero_peak = run_island_dipole(plane, 1, 1, 0.F, {5.}, {4.}, {7.}, 10.);

  CHECK(off_plane.source_flux == 7.);
  CHECK(off_plane.separation == 7.);
  CHECK(std::isnan(off_plane.mirror_ratio));
  CHECK(zero_peak.separation == 5.);
  CHECK(std::isnan(zero_peak.mirror_ratio));
}

TEST_CASE("island_dipole takes the largest positive pixel for a negative peak", "[island_dipole]")
{
  // Window of the window test; the -10 has the peak's sign.
  const auto plane = dipole_plane({{8, 8, -10.F}, {5, 10, 4.F}, {9, 7, 1.F}});

  const auto measure = run_island_dipole(plane, 1, 1, -2.F, {5.}, {4.}, {7.}, 10.);

  CHECK(measure.mirror_ratio == 4. / -2.);
}

TEST_CASE("island_dipole rounds the mirror point half to even", "[island_dipole]")
{
  // Peak (1, 0), source (1, 2.25): separation 2.25, mirror column 4.5 rounds to 4, half-width round(1.35) = 1. The
  // window is columns 3..5 and holds the -1; rounding to 5 would give columns 4..6 and the -5 instead.
  const auto plane = dipole_plane({{1, 3, -1.F}, {1, 6, -5.F}});

  const auto measure = run_island_dipole(plane, 1, 0, 1.F, {2.25}, {1.}, {7.}, 10.);

  CHECK(measure.separation == 2.25);
  CHECK(measure.mirror_ratio == -1.);
}
