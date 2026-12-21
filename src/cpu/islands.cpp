/**
 * \file islands.cpp
 * \brief Two-pass union-find implementation of label_islands().
 *
 * - Pass 1 walks the mask in raster order, assigning each `true` pixel a provisional label by looking at its
 *   already-visited up/left neighbors, and recording equivalences (via union-find) whenever two differently-labeled
 *   neighbors turn out to be the same island.
 * - Pass 2 resolves every pixel's provisional label to its canonical union-find root and compacts the (possibly sparse)
 *   root values into a dense `1..count` range.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/views/xindex_view.hpp>

#include "common/check.hpp"
#include "islands.hpp"

namespace breifast::islands
{
void label_islands(IslandLabels &out, const xt::xtensor<bool, 2> &masks, const xt::xtensor<float, 2> &image,
                   const xt::xtensor<float, 2> &local_noise)
{
  BREIFAST_CHECK(image.shape() == masks.shape() && local_noise.shape() == masks.shape(),
                 "image and local_noise are shaped like masks");
  auto &labels = out.labels;
  auto &parents = out.parents;
  labels.resize(masks.shape());

  const auto n_y = masks.shape(0);
  const auto n_x = masks.shape(1);
  parents.clear();
  parents.push_back(0);

  const auto find_root = [&](const IslandLabel index)
  {
    BREIFAST_CHECK(index < parents.size(), "the label is in the union-find table");
    auto current_index = index;
    auto current_parent = parents[index];
    while (current_index != current_parent)
    {
      current_index = current_parent;
      current_parent = parents[current_index];
    }

    const auto root = current_parent;

    current_index = index;
    current_parent = parents[index];
    while (current_index != current_parent)
    {
      const IslandLabel prev_index = current_index;
      current_index = current_parent;
      current_parent = parents[current_index];
      parents[prev_index] = root;
    }

    return root;
  };

  const auto unite = [&](const IslandLabel index0, const IslandLabel index1)
  {
    const IslandLabel root0 = find_root(index0);
    const IslandLabel root1 = find_root(index1);
    if (root0 != root1)
    {
      parents[root1] = root0;
    }
  };

  // Pass 1: assign provisional labels by looking at each pixel's up/left neighbors (the only two already visited in
  // raster-scan order for 4-connectivity), merging equivalent labels via unite() as needed.
  for (size_t i_y = 0; i_y < n_y; ++i_y)
  {
    for (size_t i_x = 0; i_x < n_x; ++i_x)
    {
      const auto mask = masks(i_y, i_x);
      if (!mask)
      {
        labels(i_y, i_x) = 0;
        continue;
      }

      const auto up = (i_y > 0) ? labels(i_y - 1, i_x) : 0;
      const auto left = (i_x > 0) ? labels(i_y, i_x - 1) : 0;

      if (up == 0 && left == 0)
      {
        const auto new_label = static_cast<IslandLabel>(parents.size());
        labels(i_y, i_x) = new_label;
        parents.push_back(new_label);
        continue;
      }

      if (up == 0 || left == 0 || left == up)
      {
        labels(i_y, i_x) = std::max(up, left);
        continue;
      }

      labels(i_y, i_x) = up;
      unite(up, left);
    }
  }

  // Pass 2: resolve every pixel's provisional label to its union-find root, and compact the root values into a
  // 1..count range.
  auto &root_to_compact_id = out.root_to_compact_id;
  root_to_compact_id.assign(parents.size(), 0);
  auto &peaks = out.peak_per_label;
  peaks.clear();
  for (size_t i_y = 0; i_y < n_y; ++i_y)
  {
    for (size_t i_x = 0; i_x < n_x; ++i_x)
    {
      auto &label = labels(i_y, i_x);
      if (!label)
      {
        continue;
      }
      const auto root = find_root(label);
      if (root_to_compact_id[root] == 0)
      {
        peaks.emplace_back();
        root_to_compact_id[root] = static_cast<IslandLabel>(peaks.size());
        // raster order: an island's first pixel is on its first row
        peaks.back().y_begin = i_y;
        peaks.back().x_begin = i_x;
      }
      label = root_to_compact_id[root];

      auto &peak = peaks[label - 1];
      peak.island_size++;
      peak.y_end = i_y + 1;
      peak.x_begin = std::min(peak.x_begin, i_x);
      peak.x_end = std::max(peak.x_end, i_x + 1);
      const auto abs_value = std::abs(image(i_y, i_x));
      peak.local_noise = std::max(peak.local_noise, local_noise(i_y, i_x));
      if (abs_value > peak.value)
      {
        peak.value = abs_value;
        peak.coordinates.first = i_y;
        peak.coordinates.second = i_x;
      }
    }
  }
}

IslandLabels label_islands(const xt::xtensor<bool, 2> &masks, const xt::xtensor<float, 2> &image,
                           const xt::xtensor<float, 2> &local_noise)
{
  IslandLabels result;
  label_islands(result, masks, image, local_noise);
  return result;
}

float island_boost(std::span<const IslandLabel> labels, std::span<const float> baseline_flux, size_t n_x,
                   const IslandLabels::PeakInfo &peak, IslandLabel label, float flux)
{
  BREIFAST_CHECK(baseline_flux.size() == labels.size(), "the baseline flux holds one value per pixel");
  BREIFAST_CHECK(peak.y_end * n_x <= labels.size() && peak.x_end <= n_x, "the island's box is inside the plane");

  float boost = std::numeric_limits<float>::quiet_NaN(); // stays NaN when every ratio is NaN
  bool found = false;
  for (size_t y = peak.y_begin; y < peak.y_end; ++y)
  {
    for (size_t x = peak.x_begin; x < peak.x_end; ++x)
    {
      const size_t i = y * n_x + x;
      if (labels[i] != label)
      {
        continue;
      }
      found = true;
      const float ratio = flux / baseline_flux[i];
      // a NaN ratio is left out: |NaN| > |boost| is false, and a NaN boost takes the next ratio
      if (std::isnan(boost) || std::abs(ratio) > std::abs(boost))
      {
        boost = ratio;
      }
    }
  }
  BREIFAST_CHECK(found, "the island's box holds a pixel of the island");
  return boost;
}

void fill_island(std::span<const IslandLabel> labels, size_t n_x, const IslandLabels::PeakInfo &peak, IslandLabel label,
                 float value, std::span<float> out)
{
  BREIFAST_CHECK(out.size() == labels.size(), "the output holds one value per pixel");
  BREIFAST_CHECK(peak.y_end * n_x <= labels.size() && peak.x_end <= n_x, "the island's box is inside the plane");

  for (size_t y = peak.y_begin; y < peak.y_end; ++y)
  {
    for (size_t x = peak.x_begin; x < peak.x_end; ++x)
    {
      const size_t i = y * n_x + x;
      if (labels[i] == label)
      {
        out[i] = value;
      }
    }
  }
}

size_t count_islands_per_cell(std::span<const IslandLabels::PeakInfo> peaks, size_t n_x, size_t cell_size,
                              std::int32_t cell_max, std::span<std::int32_t> out_cell_counts)
{
  BREIFAST_CHECK(cell_size > 0, "the cell size is positive");
  const size_t n_cells_x = (n_x + cell_size - 1) / cell_size;

  std::fill(out_cell_counts.begin(), out_cell_counts.end(), 0);
  for (const auto &peak : peaks)
  {
    const size_t cell_y = (peak.y_begin + peak.y_end) / 2 / cell_size;
    const size_t cell_x = (peak.x_begin + peak.x_end) / 2 / cell_size;
    BREIFAST_CHECK(cell_x < n_cells_x && cell_y * n_cells_x + cell_x < out_cell_counts.size(),
                   "the island's cell is inside the cell grid");
    ++out_cell_counts[cell_y * n_cells_x + cell_x];
  }
  return static_cast<size_t>(
      std::ranges::count_if(out_cell_counts, [&](std::int32_t count) { return count > cell_max; }));
}

FloodStatus island_flood_status(const IslandLabels::PeakInfo &peak, std::span<const std::int32_t> cell_counts,
                                size_t n_x, size_t cell_size, std::int32_t cell_max, std::int32_t cell_hard)
{
  BREIFAST_CHECK(cell_size > 0, "the cell size is positive");
  const size_t n_cells_x = (n_x + cell_size - 1) / cell_size;
  const size_t cell_y = (peak.y_begin + peak.y_end) / 2 / cell_size;
  const size_t cell_x = (peak.x_begin + peak.x_end) / 2 / cell_size;
  BREIFAST_CHECK(cell_x < n_cells_x && cell_y * n_cells_x + cell_x < cell_counts.size(),
                 "the island's cell is inside the cell grid");
  const std::int32_t count = cell_counts[cell_y * n_cells_x + cell_x];
  if (count <= cell_max)
  {
    return FloodStatus::clear;
  }
  return (cell_hard != 0 && count <= cell_hard) ? FloodStatus::tagged : FloodStatus::dropped;
}

bool peak_near_edge(const IslandLabels::PeakInfo &peak, size_t n_y, size_t n_x, std::int32_t margin)
{
  if (margin <= 0)
  {
    return false;
  }
  const auto y = static_cast<std::int32_t>(peak.coordinates.first);
  const auto x = static_cast<std::int32_t>(peak.coordinates.second);
  return x < margin || y < margin || x >= static_cast<std::int32_t>(n_x) - margin ||
         y >= static_cast<std::int32_t>(n_y) - margin;
}

DipoleMeasure island_dipole(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t peak_y,
                            std::int32_t peak_x, float peak_flux, const DipoleSources &sources, double radius)
{
  BREIFAST_CHECK(plane.size() == n_y * n_x, "the plane holds n_y * n_x pixels");
  BREIFAST_CHECK(sources.y.size() == sources.x.size() && sources.flux.size() == sources.x.size(),
                 "the dipole sources have as many y, x and flux values");

  DipoleMeasure measure;
  double distance_min = std::numeric_limits<double>::infinity();
  size_t i_min = 0;
  for (size_t i_source = 0; i_source < sources.x.size(); ++i_source)
  {
    const double dx = sources.x[i_source] - static_cast<double>(peak_x);
    const double dy = sources.y[i_source] - static_cast<double>(peak_y);
    const double distance = std::sqrt(dx * dx + dy * dy);
    if (distance < distance_min)
    {
      distance_min = distance;
      i_min = i_source;
    }
  }
  if (!std::isfinite(distance_min) || distance_min > radius)
  {
    return measure;
  }

  measure.source_flux = sources.flux[i_min];
  measure.separation = distance_min;

  const std::int32_t rows = static_cast<std::int32_t>(n_y);
  const std::int32_t columns = static_cast<std::int32_t>(n_x);
  // std::nearbyint rounds half to even in the default rounding mode, as Python's round()
  const std::int32_t mirror_x =
      static_cast<std::int32_t>(std::nearbyint(2. * sources.x[i_min] - static_cast<double>(peak_x)));
  const std::int32_t mirror_y =
      static_cast<std::int32_t>(std::nearbyint(2. * sources.y[i_min] - static_cast<double>(peak_y)));
  if (mirror_y < 0 || mirror_y >= rows || mirror_x < 0 || mirror_x >= columns || peak_flux == 0.F)
  {
    return measure;
  }

  const std::int32_t half_width = std::clamp(static_cast<std::int32_t>(std::nearbyint(0.6 * distance_min)), 1, 4);
  const bool want_negative = peak_flux > 0.F;
  float best = plane[static_cast<size_t>(mirror_y * columns + mirror_x)];
  float best_abs = -1.F;
  for (std::int32_t i_y = std::max(mirror_y - half_width, 0); i_y < std::min(mirror_y + half_width + 1, rows); ++i_y)
  {
    for (std::int32_t i_x = std::max(mirror_x - half_width, 0); i_x < std::min(mirror_x + half_width + 1, columns);
         ++i_x)
    {
      const float value = plane[static_cast<size_t>(i_y * columns + i_x)];
      const bool opposite = want_negative ? value < 0.F : value > 0.F; // NaN and 0 never match
      if (opposite && std::abs(value) > best_abs)
      {
        best_abs = std::abs(value);
        best = value;
      }
    }
  }
  measure.mirror_ratio = static_cast<double>(best) / static_cast<double>(peak_flux);
  return measure;
}
} // namespace breifast::islands
