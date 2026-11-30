#pragma once
#include <cstddef>
#include <span>

namespace breifast::plane_lot::detail
{

/**
 * \brief Local RMS noise estimate over a sliding `boxsize x boxsize` window of `plane`.
 *
 * The window is edge-corrected so border windows use only their true (in-bounds) pixel count. Two separable passes
 * with double accumulators: running sums of `plane^2` along each row (stored as float in `row_window_sums`), then
 * along each column. Writes `out_rms` completely, and fills `column_accumulators`; both workspaces may hold anything
 * on entry. The caller applies `make_noise_map(method='std')`'s median floor.
 *
 * \param plane                `[n_y, n_x]` values, row major
 * \param n_y_size             number of rows
 * \param n_x_size             number of columns
 * \param boxsize              window side, in pixels
 * \param row_window_sums      [out] workspace of `n_y * n_x` floats
 * \param column_accumulators  [out] workspace of `n_x` doubles
 * \param out_rms              [out] `[n_y, n_x]` `sqrt(mean of plane^2 within each pixel's window)`
 */
void rms_noise_map(std::span<const float> plane, const size_t n_y_size, const size_t n_x_size, const long boxsize,
                   std::span<float> row_window_sums, std::span<double> column_accumulators, std::span<float> out_rms);

/**
 * \brief Indices of the true pixels of `mask`, in raster order (row major), matching np.flatnonzero.
 *
 * \param mask         `[n]` bools
 * \param out_indices  [out] caller buffer of `mask.size()` elements; the first `return` entries are written
 * \return the number of true pixels
 */
size_t compact_mask(std::span<const bool> mask, std::span<size_t> out_indices);

} // namespace breifast::plane_lot::detail
