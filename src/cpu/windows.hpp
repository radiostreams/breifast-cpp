#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace breifast::plane_lot::detail
{

/**
 * \brief Local RMS noise estimate over a sliding `boxsize x boxsize` window of `plane`.
 *
 * Non-finite pixels are left out: each window's sum of `plane^2` over its finite pixels is divided by their number,
 * which also corrects the border windows (only in-bounds pixels count). A window without a finite pixel gives 0. Two
 * separable passes with double accumulators: running sums of `plane^2` and finite counts along each row (sums rounded
 * to float), then along each column. The column pass computes a row's sums into `row_window_sums` each time it adds or
 * removes that row. Writes `out_rms` completely; the workspaces may hold anything on entry. The caller applies
 * `make_noise_map(method='std')`'s median floor.
 *
 * \param plane                `[n_y, n_x]` values, row major
 * \param n_y                  number of rows
 * \param n_x                  number of columns
 * \param boxsize              window side, in pixels
 * \param row_window_sums      [out] workspace of `n_x` floats
 * \param row_window_counts    [out] workspace of `n_x` counts
 * \param column_accumulators  [out] workspace of `n_x` doubles
 * \param column_counts        [out] workspace of `n_x` counts
 * \param out_rms              [out] `[n_y, n_x]` `sqrt(mean of plane^2 over the finite pixels of each pixel's window)`
 */
void rms_noise_map(std::span<const float> plane, const std::int32_t n_y, const std::int32_t n_x,
                   const std::int32_t boxsize, std::span<float> row_window_sums,
                   std::span<std::int32_t> row_window_counts, std::span<double> column_accumulators,
                   std::span<std::int64_t> column_counts, std::span<float> out_rms);

/**
 * \brief Indices of the true pixels of `mask`, in raster order (row major), matching np.flatnonzero.
 *
 * \param mask         `[n]` bools
 * \param out_indices  [out] caller buffer of `mask.size()` elements; the first `return` entries are written
 * \return the number of true pixels
 */
size_t compact_mask(std::span<const bool> mask, std::span<size_t> out_indices);

} // namespace breifast::plane_lot::detail
