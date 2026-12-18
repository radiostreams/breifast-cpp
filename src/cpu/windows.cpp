#include "windows.hpp"

#include <algorithm>
#include <cmath>

#include "common/check.hpp"

namespace breifast::plane_lot::detail
{

namespace
{
/**
 * \brief The row pass of rms_noise_map() on one row: running sums of `row^2` over each pixel's window along the row,
 *        and the counts of finite pixels, non-finite pixels left out.
 *
 * \param row          `n_x` values
 * \param n_x          number of columns
 * \param window_size  window side, at least 1
 * \param radius       pixels of the window before its pixel
 * \param out_sums     [out] `n_x` window sums, rounded to float
 * \param out_counts   [out] `n_x` counts
 */
void row_window_sums_of(const float *row, const std::int32_t n_x, const std::int32_t window_size,
                        const std::int32_t radius, float *out_sums, std::int32_t *out_counts)
{
  double accumulator = 0.;
  std::int32_t count = 0; // finite pixels in the window, slid together with the sum
  for (std::int32_t i_x = 0; i_x < std::min(window_size - radius, n_x); ++i_x)
  {
    const double value = row[i_x];
    if (std::isfinite(value))
    {
      accumulator += value * value;
      ++count;
    }
  }

  for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
  {
    out_sums[i_x] = static_cast<float>(accumulator);
    out_counts[i_x] = count;

    const auto entering_column = i_x + window_size - radius;
    const auto leaving_column = i_x - radius;
    if (entering_column < n_x)
    {
      const double value = row[entering_column];
      if (std::isfinite(value))
      {
        accumulator += value * value;
        ++count;
      }
    }
    if (leaving_column >= 0)
    {
      const double value = row[leaving_column];
      if (std::isfinite(value))
      {
        accumulator -= value * value;
        --count;
      }
    }
  }
}
} // namespace

void rms_noise_map(std::span<const float> plane, const std::int32_t n_y, const std::int32_t n_x,
                   const std::int32_t boxsize, std::span<float> row_window_sums,
                   std::span<std::int32_t> row_window_counts, std::span<double> column_accumulators,
                   std::span<std::int64_t> column_counts, std::span<float> out_rms)
{
  const size_t n_pixels = static_cast<size_t>(n_y) * static_cast<size_t>(n_x);
  const auto n_columns = static_cast<size_t>(n_x);
  BREIFAST_CHECK(plane.size() == n_pixels, "the plane holds n_y * n_x pixels");
  BREIFAST_CHECK(row_window_sums.size() == n_columns && row_window_counts.size() == n_columns,
                 "the row window sums and counts hold one value per column");
  BREIFAST_CHECK(column_accumulators.size() == n_columns && column_counts.size() == n_columns,
                 "the column accumulators and counts hold one value per column");
  BREIFAST_CHECK(out_rms.size() == n_pixels, "the output holds one value per pixel");

  const std::int32_t radius = boxsize / 2;
  const std::int32_t window_size = std::max(boxsize, 1);
  const auto max_y_of = [&](std::int32_t i_y) { return std::min(i_y + window_size - radius, n_y); };

  // the row sums of a row, computed again from the plane each time the column pass adds or subtracts it
  const auto row_sums = [&](std::int32_t i_row)
  {
    row_window_sums_of(plane.data() + static_cast<size_t>(i_row) * n_columns, n_x, window_size, radius,
                       row_window_sums.data(), row_window_counts.data());
  };

  std::fill(column_accumulators.begin(), column_accumulators.end(), 0.);
  std::fill(column_counts.begin(), column_counts.end(), 0);

  for (std::int32_t i_y = 0; i_y < max_y_of(0); ++i_y)
  {
    row_sums(i_y);
    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      column_accumulators[i_x] += row_window_sums[i_x];
      column_counts[i_x] += row_window_counts[i_x];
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
      row_sums(entering_row);
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_accumulators[i_x] += row_window_sums[i_x];
        column_counts[i_x] += row_window_counts[i_x];
      }
    }
    if (leaving_row >= 0)
    {
      row_sums(leaving_row);
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_accumulators[i_x] -= row_window_sums[i_x];
        column_counts[i_x] -= row_window_counts[i_x];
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
