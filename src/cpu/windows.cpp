#include "windows.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace breifast::plane_lot::detail
{

void rms_noise_map(std::span<const float> plane, const size_t n_y_size, const size_t n_x_size,
                   const std::int32_t boxsize, std::span<float> row_window_sums,
                   std::span<std::int32_t> row_window_counts, std::span<double> column_accumulators,
                   std::span<std::int64_t> column_counts, std::span<float> out_rms)
{
  [[maybe_unused]] const size_t n_pixels = n_y_size * n_x_size;
  assert(plane.size() == n_pixels);
  assert(row_window_sums.size() == n_pixels && row_window_counts.size() == n_pixels);
  assert(column_accumulators.size() == n_x_size && column_counts.size() == n_x_size);
  assert(out_rms.size() == n_pixels);

  const std::int32_t n_y = static_cast<std::int32_t>(n_y_size);
  const std::int32_t n_x = static_cast<std::int32_t>(n_x_size);

  const std::int32_t radius = boxsize / 2;
  const std::int32_t window_size = std::max(boxsize, 1);

  const auto max_x_of = [&](std::int32_t i_x) { return std::min(i_x + window_size - radius, n_x); };
  const auto max_y_of = [&](std::int32_t i_y) { return std::min(i_y + window_size - radius, n_y); };

  const float *const plane_ptr = plane.data();
  float *const row_sums = row_window_sums.data();
  std::int32_t *const row_counts = row_window_counts.data();
  double *const column_sums = column_accumulators.data();
  std::int64_t *const column_count = column_counts.data();
  float *const out = out_rms.data();

  for (std::int32_t i_y = 0; i_y < n_y; ++i_y)
  {
    double accumulator = 0.;
    std::int32_t count = 0; // finite pixels in the window, slid together with the sum
    // non-finite pixels are left out of the sums and of the counts
    for (std::int32_t i_x = 0; i_x < max_x_of(0); ++i_x)
    {
      const double value = plane_ptr[i_y * n_x + i_x];
      if (std::isfinite(value))
      {
        accumulator += value * value;
        ++count;
      }
    }

    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      row_sums[i_y * n_x + i_x] = static_cast<float>(accumulator);
      row_counts[i_y * n_x + i_x] = count;

      const auto entering_column = i_x + window_size - radius;
      const auto leaving_column = i_x - radius;
      if (entering_column < n_x)
      {
        const double value = plane_ptr[i_y * n_x + entering_column];
        if (std::isfinite(value))
        {
          accumulator += value * value;
          ++count;
        }
      }
      if (leaving_column >= 0)
      {
        const double value = plane_ptr[i_y * n_x + leaving_column];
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
      column_sums[i_x] += row_sums[i_y * n_x + i_x];
      column_count[i_x] += row_counts[i_y * n_x + i_x];
    }
  }

  for (std::int32_t i_y = 0; i_y < n_y; ++i_y)
  {
    for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
    {
      // a window without a finite pixel gives 0, as spectron's make_noise_map does
      const std::int64_t count = column_count[i_x];
      out[i_y * n_x + i_x] =
          count == 0 ? 0.F : static_cast<float>(std::sqrt(column_sums[i_x] / static_cast<double>(count)));
    }

    const std::int32_t entering_row = i_y + window_size - radius;
    const std::int32_t leaving_row = i_y - radius;
    if (entering_row < n_y)
    {
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_sums[i_x] += row_sums[entering_row * n_x + i_x];
        column_count[i_x] += row_counts[entering_row * n_x + i_x];
      }
    }
    if (leaving_row >= 0)
    {
      for (std::int32_t i_x = 0; i_x < n_x; ++i_x)
      {
        column_sums[i_x] -= row_sums[leaving_row * n_x + i_x];
        column_count[i_x] -= row_counts[leaving_row * n_x + i_x];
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
