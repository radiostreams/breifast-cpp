/**
 * \file islands.hpp
 * \brief Connected-component (island) labeling for 2D boolean detection masks.
 *
 * Public interface for turning a boolean mask into a labeled image, where every 4-connected group of `true` pixels gets
 * a unique positive integer ID and `false` pixels are labeled `0`.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <xtensor/containers/xtensor.hpp>

#include "common/island_label.hpp"

namespace breifast::islands
{
using common::IslandLabel;

/**
 * \brief Result of label_islands(): a labeled image plus the peak of each island.
 */
struct IslandLabels
{
  /**
   * \brief Same shape as the input mask. `0` = background, `1..peak_per_label.size()` = island IDs.
   */
  xt::xtensor<IslandLabel, 2> labels;

  struct PeakInfo
  {
    float value = std::numeric_limits<float>::lowest();
    float local_noise = std::numeric_limits<float>::lowest();
    std::pair<size_t, size_t> coordinates;
    size_t island_size = 0;
    size_t y_begin = 0, y_end = 0; ///< rows of the bounding box, end exclusive
    size_t x_begin = 0, x_end = 0; ///< columns of the bounding box, end exclusive
  };
  std::vector<PeakInfo> peak_per_label;

private:
  std::vector<IslandLabel> parents;
  std::vector<IslandLabel> root_to_compact_id;

  friend void label_islands(IslandLabels &out, const xt::xtensor<bool, 2> &masks, const xt::xtensor<float, 2> &image,
                            const xt::xtensor<float, 2> &local_noise);
};

/**
 * \brief Labels every 4-connected group of `true` pixels in `image` with a unique ID.
 *
 * \param out          [out] IslandLabels with `labels` sized like `image` and `peak_per_label` holding one entry per
 *                     island found by this function
 * \param masks        2D boolean mask (row index = axis 0 / Y, column index = axis 1 / X)
 * \param image        2D float image (row index = axis 0 / Y, column index = axis 1 / X)
 * \param local_noise  2D local noise image (row index = axis 0 / Y, column index = axis 1 / X)
 */
void label_islands(IslandLabels &out, const xt::xtensor<bool, 2> &masks, const xt::xtensor<float, 2> &image,
                   const xt::xtensor<float, 2> &local_noise);

/**
 * \brief Labels every 4-connected group of `true` pixels in `image` with a unique ID.
 *
 * \param masks        2D boolean mask (row index = axis 0 / Y, column index = axis 1 / X)
 * \param image        2D float image (row index = axis 0 / Y, column index = axis 1 / X)
 * \param local_noise  2D local noise image (row index = axis 0 / Y, column index = axis 1 / X)
 * \return an IslandLabels with `labels` sized like `image` and `count` set to the number of distinct islands found
 */
IslandLabels label_islands(const xt::xtensor<bool, 2> &masks, const xt::xtensor<float, 2> &image,
                           const xt::xtensor<float, 2> &local_noise);

/**
 * \brief Flux boost of one island: the ratio `flux / baseline_flux` with the largest absolute value among its pixels.
 *
 * The first pixel in row-major order wins a tie. NaN ratios are left out. Scans the island's bounding box only.
 *
 * \param labels         `[n_y, n_x]` island labels from label_islands(), row major
 * \param baseline_flux  `[n_y, n_x]` baseline flux, row major
 * \param n_x            number of columns
 * \param peak           the island, from label_islands(), providing its bounding box
 * \param label          island to evaluate, `1..count`; it must have a pixel in the bounding box
 * \param flux           flux of the island, the numerator of every ratio
 * \return the ratio of the largest absolute value, NaN when every ratio is NaN
 */
float island_boost(std::span<const IslandLabel> labels, std::span<const float> baseline_flux, size_t n_x,
                   const IslandLabels::PeakInfo &peak, IslandLabel label, float flux);

/**
 * \brief Sets `out` to `value` on the pixels of island `label`, scanning its bounding box only.
 *
 * \param labels  `[n_y, n_x]` island labels from label_islands(), row major
 * \param n_x     number of columns
 * \param peak    the island, from label_islands(), providing its bounding box
 * \param label   island to fill, `1..count`
 * \param value   the value to write
 * \param out     [in,out] `[n_y, n_x]` image, row major; the other pixels are left as they are
 */
void fill_island(std::span<const IslandLabel> labels, size_t n_x, const IslandLabels::PeakInfo &peak, IslandLabel label,
                 float value, std::span<float> out);

/**
 * \brief Counts the islands whose bounding-box centre falls in each `cell_size x cell_size` cell of the plane.
 *
 * The cell of an island is `((y_begin + y_end) / 2 / cell_size, (x_begin + x_end) / 2 / cell_size)`. Writes
 * `out_cell_counts` completely.
 *
 * \param peaks            the islands, from label_islands()
 * \param n_x              number of columns of the plane
 * \param cell_size        side of a cell, in pixels
 * \param cell_max         a cell with more islands than this is flooded
 * \param out_cell_counts  [out] `[ceil(n_y / cell_size), ceil(n_x / cell_size)]` counts, row major
 * \return the number of flooded cells
 */
size_t count_islands_per_cell(std::span<const IslandLabels::PeakInfo> peaks, size_t n_x, size_t cell_size,
                              std::int32_t cell_max, std::span<std::int32_t> out_cell_counts);

/**
 * \brief What the local flood cap does with one island.
 */
enum class FloodStatus : std::uint8_t
{
  clear,   ///< its cell holds at most cell_max islands
  tagged,  ///< its cell is flooded, but holds at most cell_hard islands: kept and flagged
  dropped, ///< its cell is flooded
};

/**
 * \brief What the local flood cap does with one island, from the counts of count_islands_per_cell().
 *
 * \param peak         the island, from label_islands()
 * \param cell_counts  the counts written by count_islands_per_cell() with the same n_x and cell_size
 * \param n_x          number of columns of the plane
 * \param cell_size    side of a cell, in pixels
 * \param cell_max     a cell with more islands than this is flooded
 * \param cell_hard    a flooded cell with at most this many islands keeps them as tagged; 0 drops them all
 * \return the island's status
 */
FloodStatus island_flood_status(const IslandLabels::PeakInfo &peak, std::span<const std::int32_t> cell_counts,
                                size_t n_x, size_t cell_size, std::int32_t cell_max, std::int32_t cell_hard);

/**
 * \brief Whether the island's peak lies less than `margin` pixels from the border of the plane.
 *
 * \param peak    the island, from label_islands()
 * \param n_y     number of rows of the plane
 * \param n_x     number of columns of the plane
 * \param margin  width of the border, in pixels; 0 or less never drops
 * \return true when the peak is in the border
 */
bool peak_near_edge(const IslandLabels::PeakInfo &peak, size_t n_y, size_t n_x, std::int32_t margin);

/**
 * \brief The reference sources the dipole step measures detections against, in pixel coordinates.
 */
struct DipoleSources
{
  std::span<const double> x, y, flux;
};

/**
 * \brief Dipole measurement of one detection.
 */
struct DipoleMeasure
{
  double source_flux = 0.;                                        ///< flux of the nearest source within the radius
  double mirror_ratio = std::numeric_limits<double>::quiet_NaN(); ///< mirror value / peak flux
  double separation = std::numeric_limits<double>::quiet_NaN();   ///< distance peak - nearest source, in pixels
};

/**
 * \brief Measures the nearest source within `radius` of the peak, and the plane at the peak's mirror point through it.
 *
 * The mirror point `(round(2 * source_y - peak_y), round(2 * source_x - peak_x))` rounds half to even. Its value is the
 * pixel of largest absolute value whose sign is opposite to `peak_flux`, in a window of half-width
 * `clamp(round(0.6 * separation), 1, 4)` clipped to the plane, or the mirror pixel itself when no pixel has that sign.
 * `mirror_ratio` stays NaN when the mirror point is off the plane or `peak_flux` is 0.
 *
 * \param plane      `[n_y, n_x]` band image, row major
 * \param n_y        number of rows
 * \param n_x        number of columns
 * \param peak_y     row of the peak
 * \param peak_x     column of the peak
 * \param peak_flux  plane value at the peak
 * \param sources    the reference sources
 * \param radius     largest distance to a source, in pixels (the caller's `max(dipole_radius * bmaj, 2)`)
 * \return the measurement; the defaults when no source is within `radius`
 */
DipoleMeasure island_dipole(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t peak_y,
                            std::int32_t peak_x, float peak_flux, const DipoleSources &sources, double radius);
} // namespace breifast::islands
