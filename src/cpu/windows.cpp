#include "windows.hpp"

#include <algorithm>
#include <cmath>

#include "common/check.hpp"

namespace breifast::plane_lot::detail
{

void rms_noise_map(std::span<const float> plane, const std::int32_t n_y, const std::int32_t n_x,
                   const std::int32_t boxsize, std::span<float> row_window_sums,
                   std::span<std::int32_t> row_window_counts, std::span<double> column_accumulators,
                   std::span<std::int64_t> column_counts, std::span<float> out_rms)
{
  const size_t n_pixels = static_cast<size_t>(n_y) * static_cast<size_t>(n_x);
  BREIFAST_CHECK(plane.size() == n_pixels, "the plane holds n_y * n_x pixels");
  BREIFAST_CHECK(row_window_sums.size() == n_pixels && row_window_counts.size() == n_pixels,
                 "the row window sums and counts hold one value per pixel");
  BREIFAST_CHECK(column_accumulators.size() == static_cast<size_t>(n_x) &&
                     column_counts.size() == static_cast<size_t>(n_x),
                 "the column accumulators and counts hold one value per column");
  BREIFAST_CHECK(out_rms.size() == n_pixels, "the output holds one value per pixel");

  const std::int32_t radius = boxsize / 2;
  const std::int32_t window_size = std::max(boxsize, 1);

  const auto max_x_of = [&](std::int32_t i_x) { return std::min(i_x + window_size - radius, n_x); };
  const auto max_y_of = [&](std::int32_t i_y) { return std::min(i_y + window_size - radius, n_y); };

  for (std::int32_t i_y = 0; i_y < n_y; ++i_y)
  {
    double accumulator = 0.;
    std::int32_t count = 0; // finite pixels in the window, slid together with the sum
    // non-finite pixels are left out of the sums and of the counts
    for (std::int32_t i_x = 0; i_x < max_x_of(0); ++i_x)
    {
      const double value = plane[i_y * n_x + i_x];
      if (std::isfinite(value))
      {
        accumulator += value * value;
        ++count;
      }
    }

    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      row_window_sums[i_y * n_x + i_x] = static_cast<float>(accumulator);
      row_window_counts[i_y * n_x + i_x] = count;

      const auto entering_column = i_x + window_size - radius;
      const auto leaving_column = i_x - radius;
      if (entering_column < n_x)
      {
        const double value = plane[i_y * n_x + entering_column];
        if (std::isfinite(value))
        {
          accumulator += value * value;
          ++count;
        }
      }
      if (leaving_column >= 0)
      {
        const double value = plane[i_y * n_x + leaving_column];
        if (std::isfinite(value))
        {
          accumulator -= value * value;
          --count;
        }
      }
    }
  }

  std::fill(column_accumulators.begin(), column_accumulators.end(), 0.);
  std::fill(column_counts.begin(), column_counts.end(), 0);

  for (std::int32_t i_y = 0; i_y < max_y_of(0); ++i_y)
  {
    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      column_accumulators[i_x] += row_window_sums[i_y * n_x + i_x];
      column_counts[i_x] += row_window_counts[i_y * n_x + i_x];
    }
  }

  for (std::int32_t i_y = 0; i_y < n_y; ++i_y)
  {
    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      // a window without a finite pixel gives 0, as spectron's make_noise_map does
      const std::int64_t count = column_counts[i_x];
      out_rms[i_y * n_x + i_x] =
          count == 0 ? 0.F : static_cast<float>(std::sqrt(column_accumulators[i_x] / static_cast<double>(count)));
    }

    const std::int32_t entering_row = i_y + window_size - radius;
    const std::int32_t leaving_row = i_y - radius;
    if (entering_row < n_y)
    {
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_accumulators[i_x] += row_window_sums[entering_row * n_x + i_x];
        column_counts[i_x] += row_window_counts[entering_row * n_x + i_x];
      }
    }
    if (leaving_row >= 0)
    {
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_accumulators[i_x] -= row_window_sums[leaving_row * n_x + i_x];
        column_counts[i_x] -= row_window_counts[leaving_row * n_x + i_x];
      }
    }
  }
}

size_t compact_mask(std::span<const bool> mask, std::span<size_t> out_indices)
{
  size_t index_in = 0;
  size_t index_out = 0;
  for (const auto value : mask)
  {
    if (value)
    {
      out_indices[index_out++] = index_in;
    }
    ++index_in;
  }
  return index_out;
}

} // namespace breifast::plane_lot::detail
