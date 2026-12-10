#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cub/warp/warp_scan.cuh>

#include "common/check.hpp"
#include "gpu_kernels.hpp"

#include "gpu_device_utils.cuh"
#include "radix_select.cuh"

namespace breifast::gpu
{

namespace
{
__device__ inline std::int32_t min_of(std::int32_t i, std::int32_t radius)
{
  const std::int32_t bound = i - radius;
  return bound > 0 ? bound : 0;
}

__device__ inline std::int32_t max_of(std::int32_t i, std::int32_t window_size, std::int32_t radius, std::int32_t n)
{
  const std::int32_t bound = i + window_size - radius;
  return bound < n ? bound : n;
}

/**
 * \brief Warps of a tile_prefix block: each takes 32 / tile_warps rows of the tile, then as many columns.
 */
constexpr std::int32_t tile_warps = 8;

/**
 * \brief The arrays of one 2D prefix of a part, of plane^2 (double) or of the count of finite pixels (std::int32_t).
 *
 * tile_prefix writes the prefix inside each tile, its last columns and its totals; part_carries the carries from the
 * tiles before; box_rms reads the prefix and the carries.
 */
template <typename T> struct PrefixArrays
{
  T *part_prefix; ///< region_rows x region_cols, row-major: the prefix inside each 32 x 32 tile
  T *above;       ///< tiles_y x region_cols: the carries from the tiles above
  T *left;        ///< tiles_x x region_rows: the carries from the tiles to the left
  T *corner;      ///< tiles_y x tiles_x: the carries from the tiles above and to the left
  T *last_cols;   ///< tiles_x x region_rows: each tile's last column
  T *tile_totals; ///< tiles_y x tiles_x: each tile's total
};

/**
 * \brief Step 1 of a part of the RMS map: the 2D prefixes of plane^2 and of the count of finite pixels inside each
 * 32 x 32 tile of the part's region, into their part_prefix. Non-finite pixels count 0 in both.
 *
 * A block of 32 x tile_warps threads takes one tile: it loads it coalesced, scans its rows then its columns in shared
 * memory, the squares and the counts one after the other, and writes them back coalesced. Launch with a grid of
 * tiles_x x tiles_y blocks of dim3(32, tile_warps).
 *
 * \param plane        the image, row-major
 * \param n_cols       number of columns of the image
 * \param region_y0    first row of the part's region, in image coordinates
 * \param region_x0    first column of the part's region, in image coordinates
 * \param region_rows  rows of the part's region, already clipped to the image
 * \param region_cols  columns of the part's region, already clipped to the image
 * \param squares      [out] part_prefix, last_cols and tile_totals of plane^2
 * \param counts       [out] part_prefix, last_cols and tile_totals of the count of finite pixels
 * \param any_non_finite [in,out] set to 1 when the tile has a non-finite pixel
 */
__global__ void tile_prefix(const float *plane, std::int32_t n_cols, std::int32_t region_y0, std::int32_t region_x0,
                            std::int32_t region_rows, std::int32_t region_cols, const PrefixArrays<double> squares,
                            const PrefixArrays<std::int32_t> counts, int *any_non_finite)
{
  __shared__ double tile[32][33]; // padding to avoid bank sharing issues
  __shared__ std::int32_t count_tile[32][33];

  const auto lane = static_cast<std::int32_t>(threadIdx.x);
  const auto warp = static_cast<std::int32_t>(threadIdx.y);

  const std::int32_t tile_x0 = static_cast<std::int32_t>(blockIdx.x) * 32;
  const std::int32_t tile_y0 = static_cast<std::int32_t>(blockIdx.y) * 32;
  const std::int32_t col = tile_x0 + lane;

  // The thread's loads all in flight at once: cells outside the region load a valid clamped address and count 0,
  // without branching, rather than each load waiting behind its own bounds check.
  constexpr std::int32_t rows_per_warp = 32 / tile_warps;
  float pixels[rows_per_warp];
  bool inside[rows_per_warp];
#pragma unroll
  for (std::int32_t k = 0; k < rows_per_warp; ++k)
  {
    const std::int32_t row = tile_y0 + warp + k * tile_warps;
    inside[k] = row < region_rows && col < region_cols;
    const std::int32_t y = region_y0 + (inside[k] ? row : 0);
    const std::int32_t x = region_x0 + (inside[k] ? col : 0);
    pixels[k] = plane[static_cast<std::size_t>(y) * static_cast<std::size_t>(n_cols) + static_cast<std::size_t>(x)];
  }
  bool non_finite = false;
#pragma unroll
  for (std::int32_t k = 0; k < rows_per_warp; ++k)
  {
    const bool counted = inside[k] && isfinite(pixels[k]);
    non_finite = non_finite || (inside[k] && !counted);
    tile[warp + k * tile_warps][lane] = counted ? static_cast<double>(pixels[k]) * pixels[k] : 0.;
    count_tile[warp + k * tile_warps][lane] = counted ? 1 : 0;
  }
  if (__syncthreads_or(non_finite) && lane == 0 && warp == 0)
  {
    atomicOr(any_non_finite, 1);
  }

  // Inclusive prefix of the tile's 32 lines along one direction: `cell(p)` is position p of line `lane`, and
  // `finish(p, sum)` receives its prefix. Warp w adds up positions 4 w .. 4 w + 3 of every line sequentially, then each
  // line's warp totals are summed in shared memory and added: no shuffles (warp scans in double cost two shuffles and
  // two selects a step). The line reads hit 32 different banks per half-warp, rows thanks to the padding.
  constexpr std::int32_t positions_per_warp = 32 / tile_warps;
  __shared__ double warp_totals[tile_warps][32];
  __shared__ std::int32_t warp_counts[tile_warps][32];
  const auto prefix_lines = [&]<typename T>(T(&totals)[tile_warps][32], const auto &cell, const auto &finish)
  {
    T sums[positions_per_warp];
    T running = 0;
#pragma unroll
    for (std::int32_t k = 0; k < positions_per_warp; ++k)
    {
      running += cell(warp * positions_per_warp + k);
      sums[k] = running;
    }
    totals[warp][lane] = running;
    __syncthreads();
    T before = 0;
#pragma unroll
    for (std::int32_t other = 0; other < tile_warps; ++other)
    {
      before += other < warp ? totals[other][lane] : 0;
    }
#pragma unroll
    for (std::int32_t k = 0; k < positions_per_warp; ++k)
    {
      finish(warp * positions_per_warp + k, sums[k] + before);
    }
    __syncthreads(); // the lines are whole, and warp_totals free again
  };

  // Along x, line = row: back into the tile.
  prefix_lines(
      warp_totals, [&](const std::int32_t column) { return tile[lane][column]; },
      [&](const std::int32_t column, const double sum) { tile[lane][column] = sum; });
  prefix_lines(
      warp_counts, [&](const std::int32_t column) { return count_tile[lane][column]; },
      [&](const std::int32_t column, const std::int32_t count) { count_tile[lane][column] = count; });

  // Along y, line = column: each thread ends with 4 rows of its column, and a warp's lanes are consecutive columns, so
  // the results go straight out, coalesced, rather than through the tile again. Lane 31 holds the tile's last column,
  // which part_carries reads again along y, and at row 31 the tile's total, packed with the other tiles' so that the
  // corner block of part_carries reads them coalesced.
  const auto store_into = [&]<typename T>(const PrefixArrays<T> &prefix)
  {
    return [&](const std::int32_t local_row, const T sum)
    {
      const std::int32_t row = tile_y0 + local_row;
      if (row < region_rows && col < region_cols)
      {
        prefix.part_prefix[row * region_cols + col] = sum;
      }
      if (lane == 31 && row < region_rows)
      {
        prefix.last_cols[static_cast<std::int32_t>(blockIdx.x) * region_rows + row] = sum;
      }
      if (lane == 31 && local_row == 31)
      {
        prefix.tile_totals[blockIdx.y * gridDim.x + blockIdx.x] = sum;
      }
    };
  };
  prefix_lines(warp_totals, [&](const std::int32_t row) { return tile[row][lane]; }, store_into(squares));
  prefix_lines(warp_counts, [&](const std::int32_t row) { return count_tile[row][lane]; }, store_into(counts));
}

/**
 * \brief What each 32 x 32 tile of the part adds to its values to turn them into the prefix of the whole part.
 *
 * For a pixel (y, x) of tile (tile_row, tile_col):
 *
 *   S(y, x) = part_prefix[y][x] + above[tile_row][x] + left[tile_col][y] + corner[tile_row][tile_col]
 *
 *   above:  the tiles directly above, columns up to x: the sum of their last rows at column x
 *   left:   the tiles directly to the left, rows up to y: the sum of their last columns at row y
 *   corner: the tiles above and to the left: the sum of their totals
 *
 * All three in one launch, part_carries. The tiles counted are always before another tile, so they are whole: the last
 * tile of a line counts 0.
 */
constexpr std::int32_t carry_warps = 8;          ///< warps of a part_carries block
constexpr std::int32_t carry_tiles_per_warp = 8; ///< tile slots of a thread in an above or left block
constexpr std::int32_t max_carry_tiles = carry_warps * carry_tiles_per_warp; ///< 64: regions of up to 2048 x 2048
static_assert(carry_warps * 32 == static_cast<std::int32_t>(block_size));

/**
 * \brief Exclusive sums down the tiles of 32 neighbouring lines, lane l taking line first_line + l.
 *
 * in[tile * in_stride + line] is the line's value at a tile, and out[tile * out_stride + line] receives the sum of its
 * values at the tiles before. Warp w takes tile slots 8 w to 8 w + 7. The neighbouring lines of a warp are
 * neighbouring addresses, so the loads and stores are coalesced. Lanes past the last line and slots past the last tile
 * load a valid clamped address and count 0, without branching.
 *
 * \param in          the value of every line at every tile
 * \param in_stride   distance between the values of consecutive tiles in `in`
 * \param out         [out] the sum of the values of every line at the tiles before each tile
 * \param out_stride  distance between the sums of consecutive tiles in `out`
 * \param first_line  first of the 32 lines of the block
 * \param n_lines     number of lines
 * \param n_tiles     number of tiles along a line
 */
template <typename T>
__device__ void carry_lines(const T *in, const std::int32_t in_stride, T *out, const std::int32_t out_stride,
                            const std::int32_t first_line, const std::int32_t n_lines, const std::int32_t n_tiles)
{
  __shared__ T warp_totals[carry_warps][32];
  const auto thread = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t lane = thread % 32;
  const std::int32_t warp = thread / 32;
  const std::int32_t line = first_line + lane;
  const bool line_inside = line < n_lines;
  const std::int32_t loaded_line = line_inside ? line : n_lines - 1;
  const std::int32_t first_tile = warp * carry_tiles_per_warp;

  T values[carry_tiles_per_warp];
  T warp_total = 0;
#pragma unroll
  for (std::int32_t k = 0; k < carry_tiles_per_warp; ++k)
  {
    const std::int32_t tile = first_tile + k;
    const bool counted = line_inside && tile < n_tiles - 1;
    const T loaded = in[(counted ? tile : 0) * in_stride + loaded_line];
    values[k] = counted ? loaded : 0;
    warp_total += values[k];
  }
  warp_totals[warp][lane] = warp_total;
  __syncthreads();

  T before = 0; // the line's values at the tiles of the warps before this one
#pragma unroll
  for (std::int32_t other_warp = 0; other_warp < carry_warps; ++other_warp)
  {
    before += other_warp < warp ? warp_totals[other_warp][lane] : 0;
  }
#pragma unroll
  for (std::int32_t k = 0; k < carry_tiles_per_warp; ++k)
  {
    const std::int32_t tile = first_tile + k;
    if (line_inside && tile < n_tiles)
    {
      out[tile * out_stride + line] = before;
    }
    before += values[k];
  }
}

/**
 * \brief The exclusive sums of a warp's 64 values, lane l holding values 2 l and 2 l + 1.
 *
 * sums[k] is the sum of all the values before values[k].
 *
 * \param values  the two values of the lane
 * \param sums    [out] the exclusive sums of the two values of the lane
 */
__device__ void warp_exclusive_sums(const double (&values)[2], double (&sums)[2])
{
  using WarpScan = cub::WarpScan<double>;
  __shared__ typename WarpScan::TempStorage scan_storage[carry_warps];
  double before = 0.;
  WarpScan(scan_storage[threadIdx.x / 32]).ExclusiveSum(values[0] + values[1], before);
  sums[0] = before;
  sums[1] = before + values[0];
}

/**
 * \brief corner: the 2D exclusive prefix of the tile totals.
 *
 * In shared memory: down the tile rows, then along the tile columns. The totals come packed from tile_prefix: gathered
 * from the tiles' last columns instead, 4096 scattered loads from one block, they were the critical path of
 * part_carries. Each warp takes 8 columns, then 8 rows, 2 values per lane.
 *
 * The sums are in double, exact for the counts too; `totals` is shared memory of the caller, so that the squares' and
 * the counts' instantiations share one array (two would not fit in the 48 KB of static shared memory).
 *
 * \param tile_totals  tiles_y x tiles_x: each tile's total, packed
 * \param tiles_y      number of tile rows of the region
 * \param tiles_x      number of tile columns of the region
 * \param corner       [out] tiles_y x tiles_x: the sum of the totals of the tiles above and to the left of each tile
 * \param totals       [in,out] shared memory of the block, overwritten
 */
template <typename T>
__device__ void carry_corners(const T *tile_totals, const std::int32_t tiles_y, const std::int32_t tiles_x, T *corner,
                              double (&totals)[max_carry_tiles][max_carry_tiles + 1])
{
  const auto thread = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t lane = thread % 32;
  const std::int32_t warp = thread / 32;

  // A thread's loads all in flight before its stores, rather than each store waiting on its load.
  constexpr auto n_threads = static_cast<std::int32_t>(block_size);
  constexpr std::int32_t loads_per_thread = max_carry_tiles * max_carry_tiles / n_threads;
  static_assert(max_carry_tiles * max_carry_tiles % n_threads == 0);
  double loaded[loads_per_thread];
#pragma unroll
  for (std::int32_t k = 0; k < loads_per_thread; ++k)
  {
    const std::int32_t index = thread + k * n_threads;
    const std::int32_t tile_row = index / max_carry_tiles;
    const std::int32_t tile_col = index % max_carry_tiles;
    const bool counted = tile_row < tiles_y - 1 && tile_col < tiles_x - 1;
    const auto value = static_cast<double>(tile_totals[(counted ? tile_row * tiles_x + tile_col : 0)]);
    loaded[k] = counted ? value : 0.;
  }
#pragma unroll
  for (std::int32_t k = 0; k < loads_per_thread; ++k)
  {
    const std::int32_t index = thread + k * n_threads;
    totals[index / max_carry_tiles][index % max_carry_tiles] = loaded[k];
  }
  __syncthreads();

  for (std::int32_t tile_col = warp; tile_col < max_carry_tiles; tile_col += carry_warps) // down the tile rows
  {
    const double values[2] = {totals[2 * lane][tile_col], totals[2 * lane + 1][tile_col]};
    double sums[2];
    warp_exclusive_sums(values, sums);
    totals[2 * lane][tile_col] = sums[0];
    totals[2 * lane + 1][tile_col] = sums[1];
  }
  __syncthreads();

  for (std::int32_t tile_row = warp; tile_row < max_carry_tiles; tile_row += carry_warps) // along the tile columns
  {
    const double values[2] = {totals[tile_row][2 * lane], totals[tile_row][2 * lane + 1]};
    double sums[2];
    warp_exclusive_sums(values, sums);
#pragma unroll
    for (std::int32_t k = 0; k < 2; ++k)
    {
      const std::int32_t tile_col = 2 * lane + k;
      if (tile_row < tiles_y && tile_col < tiles_x)
      {
        corner[tile_row * tiles_x + tile_col] = static_cast<T>(sums[k]);
      }
    }
  }
}

/**
 * \brief Step 2 of a part: above, left and corner of the squares and of the counts in one launch.
 *
 * Blocks 0 .. above_blocks - 1 take 32 columns each (above), the next left_blocks 32 rows each (left), for the squares
 * then for the counts; the last two the corners of the squares and of the counts, the long pole, side by side. The role
 * is the same for a whole block. Launch with carry_blocks() blocks of block_size.
 *
 * \param squares      [in,out] the prefix of plane^2: reads part_prefix, last_cols and tile_totals, from tile_prefix;
 *                     writes above, left and corner
 * \param counts       [in,out] the same for the prefix of the count of finite pixels
 * \param region_rows  rows of the part's region
 * \param region_cols  columns of the part's region
 */
__global__ void part_carries(const PrefixArrays<double> squares, const PrefixArrays<std::int32_t> counts,
                             std::int32_t region_rows, std::int32_t region_cols)
{
  const std::int32_t tiles_y = (region_rows + 31) / 32;
  const std::int32_t tiles_x = (region_cols + 31) / 32;
  const std::int32_t above_blocks = (region_cols + 31) / 32;
  const std::int32_t left_blocks = (region_rows + 31) / 32;
  const auto block = static_cast<std::int32_t>(blockIdx.x);

  if (block < above_blocks)
  {
    // A tile row's last row at column x: part_prefix[(32 tile_row + 31) * region_cols + x]. With one tile row nothing
    // is counted and row 31 may not exist, so the clamped loads read row 0 instead.
    const std::int32_t last_row_offset = tiles_y > 1 ? 31 * region_cols : 0;
    carry_lines(squares.part_prefix + last_row_offset, 32 * region_cols, squares.above, region_cols, block * 32,
                region_cols, tiles_y);
    carry_lines(counts.part_prefix + last_row_offset, 32 * region_cols, counts.above, region_cols, block * 32,
                region_cols, tiles_y);
  }
  else if (block < above_blocks + left_blocks)
  {
    const std::int32_t first_line = (block - above_blocks) * 32;
    carry_lines(squares.last_cols, region_rows, squares.left, region_rows, first_line, region_rows, tiles_x);
    carry_lines(counts.last_cols, region_rows, counts.left, region_rows, first_line, region_rows, tiles_x);
  }
  else
  {
    __shared__ double totals[max_carry_tiles][max_carry_tiles + 1]; // + 1: the column reads hit different banks
    if (block == above_blocks + left_blocks)
    {
      carry_corners(squares.tile_totals, tiles_y, tiles_x, squares.corner, totals);
    }
    else
    {
      carry_corners(counts.tile_totals, tiles_y, tiles_x, counts.corner, totals);
    }
  }
}

/**
 * \brief Blocks of part_carries for a region.
 *
 * \param region_rows  rows of the region
 * \param region_cols  columns of the region
 * \return the number of blocks to launch
 */
unsigned int carry_blocks(const std::int32_t region_rows, const std::int32_t region_cols)
{
  return static_cast<unsigned int>((region_cols + 31) / 32 + (region_rows + 31) / 32 + 2);
}

/**
 * \brief Grid of box_rms for a part: one block row per output row, enough block_size blocks to cover its columns.
 *
 * \param part_rows  rows of outputs of the part
 * \param part_cols  columns of outputs of the part
 * \return the grid to launch
 */
dim3 box_rms_grid(const std::int32_t part_rows, const std::int32_t part_cols)
{
  return {static_cast<unsigned int>((part_cols + block_size - 1) / block_size), static_cast<unsigned int>(part_rows)};
}

/**
 * \brief Step 3 of a part of the RMS map: each output's RMS from its box sum and its count of finite pixels, 4 values
 * of each prefix (part_prefix plus above, left and corner). A box without a finite pixel gives 0, as the CPU
 * rms_noise_map. While no tile has had a non-finite pixel, the count is the box's area, without reading the counts.
 *
 * One thread per output: block row blockIdx.y takes output row blockIdx.y of the part, its threads the columns. Launch
 * with box_rms_grid(part_rows, part_cols) blocks of block_size. Indices are 32-bit: a region is at most
 * 2048^2 values (check_gpu_rms_box()); only the output offset is 64-bit.
 *
 * \param squares      the prefix of plane^2, from tile_prefix and part_carries
 * \param counts       the prefix of the count of finite pixels, from tile_prefix and part_carries
 * \param any_non_finite whether a tile of this part or of a part before had a non-finite pixel, from tile_prefix
 * \param region_y0    first row of the part's region, in image coordinates
 * \param region_x0    first column of the part's region, in image coordinates
 * \param region_rows  rows of the part's region
 * \param region_cols  columns of the part's region
 * \param part_y0      first row of the part's outputs
 * \param part_x0      first column of the part's outputs
 * \param part_cols    columns of the part's outputs
 * \param n_rows       rows of the image
 * \param n_cols       columns of the image
 * \param box_size     side of the box of an output
 * \param rms          [out] n_rows x n_cols
 */
__global__ void box_rms(const PrefixArrays<double> squares, const PrefixArrays<std::int32_t> counts,
                        const int *any_non_finite, std::int32_t region_y0, std::int32_t region_x0,
                        std::int32_t region_rows, std::int32_t region_cols, std::int32_t part_y0, std::int32_t part_x0,
                        std::int32_t part_cols, std::int32_t n_rows, std::int32_t n_cols, std::int32_t box_size,
                        float *rms)
{
  const auto part_col = static_cast<std::int32_t>(global_index_x());
  if (part_col >= part_cols)
  {
    return;
  }
  const std::int32_t y = part_y0 + static_cast<std::int32_t>(blockIdx.y);
  const std::int32_t x = part_x0 + part_col;

  const std::int32_t radius = box_size / 2;
  const std::int32_t window_size = box_size > 0 ? box_size : 1;
  const std::int32_t row_min = min_of(y, radius);
  const std::int32_t row_max = max_of(y, window_size, radius, n_rows) - 1;
  const std::int32_t col_min = min_of(x, radius);
  const std::int32_t col_max = max_of(x, window_size, radius, n_cols) - 1;

  // The prefix of the whole part at a position of the region, 0 above or left of it. Unsigned past the check, so the
  // divisions by 32 are shifts.
  const auto rows = static_cast<unsigned int>(region_rows);
  const auto cols = static_cast<unsigned int>(region_cols);
  const unsigned int tiles_x = (cols + 31) / 32;
  const auto prefix_at = [&]<typename T>(const PrefixArrays<T> &prefix, const std::int32_t region_y,
                                         const std::int32_t region_x) -> T
  {
    if (region_y < 0 || region_x < 0)
    {
      return 0;
    }
    const auto ry = static_cast<unsigned int>(region_y);
    const auto rx = static_cast<unsigned int>(region_x);
    return prefix.part_prefix[ry * cols + rx] + prefix.above[(ry / 32) * cols + rx] +
           prefix.left[(rx / 32) * rows + ry] + prefix.corner[(ry / 32) * tiles_x + rx / 32];
  };

  // The box's last row and column, and the row and column just before it, in region coordinates.
  const std::int32_t last_row = row_max - region_y0;
  const std::int32_t row_before = row_min - 1 - region_y0;
  const std::int32_t last_col = col_max - region_x0;
  const std::int32_t col_before = col_min - 1 - region_x0;
  const auto box_total = [&]<typename T>(const PrefixArrays<T> &prefix)
  {
    return prefix_at(prefix, last_row, last_col) - prefix_at(prefix, row_before, last_col) -
           prefix_at(prefix, last_row, col_before) + prefix_at(prefix, row_before, col_before);
  };
  const double box_sum = box_total(squares);
  const std::int32_t area = (row_max - row_min + 1) * (col_max - col_min + 1);
  const std::int32_t count = *any_non_finite != 0 ? box_total(counts) : area; // at most 1025^2: exact in float
  rms[static_cast<size_t>(y) * static_cast<size_t>(n_cols) + static_cast<size_t>(x)] =
      count == 0 ? 0.F : sqrtf(static_cast<float>(box_sum) / static_cast<float>(count));
}

/**
 * \brief The noise of each pixel, stored as the median's first pass reads it.
 *
 * The base noise is max(rms[p], *base_noise) with an RMS map, else *base_noise.
 */
struct CombineNoise
{
  const float *rms;
  const float *base_noise;
  const float *selfnoise_offset;
  const float *dde_noise;
  float selfnoise_scale;
  float dde_scale;
  float *out_noise_map;

  /**
   * \brief 5 blocks per SM for its radix pass, what its 43 registers allow: memory bound already, it gains nothing
   * from fewer.
   */
  static constexpr unsigned int min_blocks_per_sm = 5;

  __device__ float noise(const float rms_value, const float offset, const float dde) const
  {
    const float base = rms != nullptr ? fmaxf(rms_value, *base_noise) : *base_noise;
    return sqrtf(base * base + selfnoise_scale * offset + dde_scale * dde);
  }
  __device__ float operator()(const size_t i) const
  {
    const float value = noise(rms != nullptr ? rms[i] : 0.F, selfnoise_offset[i], dde_noise[i]);
    out_noise_map[i] = value;
    return value;
  }
  __device__ float4 load4(const size_t i4) const
  {
    const float4 r = rms != nullptr ? reinterpret_cast<const float4 *>(rms)[i4] : float4{};
    const float4 o = reinterpret_cast<const float4 *>(selfnoise_offset)[i4];
    const float4 d = reinterpret_cast<const float4 *>(dde_noise)[i4];
    const float4 value = {noise(r.x, o.x, d.x), noise(r.y, o.y, d.y), noise(r.z, o.z, d.z), noise(r.w, o.w, d.w)};
    reinterpret_cast<float4 *>(out_noise_map)[i4] = value;
    return value;
  }
};

/**
 * \brief Outputs per side of a part of the RMS map.
 *
 * A part's prefix covers its outputs plus the reach of the box (1935 x 1935 doubles, 30 MB, with a box of 400) and
 * stays in L2 from its tile scans to its box sums.
 */
constexpr std::int32_t rms_part_size = 1536;

/**
 * \brief Where gpu_rms_noise_map's scratch holds each array, sized for the largest part's region.
 *
 * In order: part_prefix, then above, left, corner, last_cols and tile_totals, in double for the squares, then the same
 * in std::int32_t for the counts of finite pixels, then the int flag of a non-finite pixel.
 */
struct RmsScratchLayout
{
  std::int32_t max_rows;
  std::int32_t max_cols;
  std::int32_t max_tiles_y;
  std::int32_t max_tiles_x;

  RmsScratchLayout(const std::int32_t n_y, const std::int32_t n_x, const std::int32_t boxsize)
  {
    const std::int32_t window_size = boxsize > 0 ? boxsize : 1;
    max_rows = std::min(rms_part_size + window_size - 1, n_y);
    max_cols = std::min(rms_part_size + window_size - 1, n_x);
    max_tiles_y = (max_rows + 31) / 32;
    max_tiles_x = (max_cols + 31) / 32;
  }
  std::size_t prefix_size() const
  {
    return static_cast<std::size_t>(max_rows * max_cols);
  }
  std::size_t above_size() const
  {
    return static_cast<std::size_t>(max_tiles_y * max_cols);
  }
  std::size_t left_size() const
  {
    return static_cast<std::size_t>(max_tiles_x * max_rows);
  } // also last_cols
  std::size_t corner_size() const
  {
    return static_cast<std::size_t>(max_tiles_y * max_tiles_x);
  } // also tile_totals
  /// elements of one PrefixArrays, the same for the squares (doubles) and the counts (std::int32_t)
  std::size_t prefix_arrays_size() const
  {
    return prefix_size() + above_size() + 2 * left_size() + 2 * corner_size();
  }
  std::size_t total() const
  {
    return prefix_arrays_size() + (prefix_arrays_size() + 1) / 2 + 1; // the counts are half the size of doubles
  }
};
} // namespace

std::size_t gpu_rms_noise_map_scratch_size(const std::int32_t n_y, const std::int32_t n_x, const std::int32_t boxsize)
{
  return RmsScratchLayout(n_y, n_x, boxsize).total();
}

void check_gpu_rms_box(const std::int32_t n_y, const std::int32_t n_x, const std::int32_t boxsize)
{
  const RmsScratchLayout layout(n_y, n_x, boxsize);
  if (layout.max_tiles_y > max_carry_tiles || layout.max_tiles_x > max_carry_tiles)
  {
    constexpr std::int32_t max_region = max_carry_tiles * 32;
    throw std::invalid_argument("the GPU RMS noise map takes boxes of at most " +
                                std::to_string(max_region - rms_part_size + 1) + " on planes with a side over " +
                                std::to_string(max_region) + ": got " + std::to_string(boxsize) + " on a " +
                                std::to_string(n_y) + " x " + std::to_string(n_x) + " plane");
  }
}

void gpu_rms_noise_map(const float *plane, std::int32_t n_y, std::int32_t n_x, std::int32_t boxsize, double *scratch,
                       float *out_rms, float *out_median, MedianScratch &median_scratch, cudaStream_t stream)
{
  BREIFAST_CHECK(n_y > 0 && n_x > 0, "the plane is not empty");
  check_gpu_rms_box(n_y, n_x, boxsize);
  const RmsScratchLayout layout(n_y, n_x, boxsize);

  // the arrays of one prefix, from `first` on
  const auto arrays_from = [&]<typename T>(T *first)
  {
    PrefixArrays<T> arrays{};
    arrays.part_prefix = first;
    arrays.above = arrays.part_prefix + layout.prefix_size();
    arrays.left = arrays.above + layout.above_size();
    arrays.corner = arrays.left + layout.left_size();
    arrays.last_cols = arrays.corner + layout.corner_size();
    arrays.tile_totals = arrays.last_cols + layout.left_size();
    return arrays;
  };
  const PrefixArrays<double> squares = arrays_from(scratch);
  const PrefixArrays<std::int32_t> counts =
      arrays_from(reinterpret_cast<std::int32_t *>(scratch + layout.prefix_arrays_size()));
  auto *any_non_finite = reinterpret_cast<int *>(scratch + layout.total() - 1);
  CHECK_GPU(cudaMemsetAsync(any_non_finite, 0, sizeof(int), stream));

  const std::int32_t rows = n_y;
  const std::int32_t cols = n_x;
  const std::int32_t radius = boxsize / 2;
  const std::int32_t window_size = boxsize > 0 ? boxsize : 1;

  // The parts one after the other on the stream, sharing the scratch. A part's region is its outputs plus the rows and
  // columns their boxes reach, clipped to the image.
  for (std::int32_t part_y0 = 0; part_y0 < rows; part_y0 += rms_part_size)
  {
    const std::int32_t part_rows = std::min(rms_part_size, rows - part_y0);
    const std::int32_t region_y0 = std::max(part_y0 - radius, 0);
    const std::int32_t region_rows = std::min(part_y0 + part_rows + window_size - radius - 1, rows) - region_y0;
    for (std::int32_t part_x0 = 0; part_x0 < cols; part_x0 += rms_part_size)
    {
      const std::int32_t part_cols = std::min(rms_part_size, cols - part_x0);
      const std::int32_t region_x0 = std::max(part_x0 - radius, 0);
      const std::int32_t region_cols = std::min(part_x0 + part_cols + window_size - radius - 1, cols) - region_x0;
      const std::int32_t tiles_y = (region_rows + 31) / 32;
      const std::int32_t tiles_x = (region_cols + 31) / 32;

      const dim3 tile_grid(static_cast<unsigned int>(tiles_x), static_cast<unsigned int>(tiles_y));
      tile_prefix<<<tile_grid, dim3(32, tile_warps), 0, stream>>>(plane, cols, region_y0, region_x0, region_rows,
                                                                  region_cols, squares, counts, any_non_finite);
      CHECK_GPU(cudaGetLastError());
      launch(part_carries, carry_blocks(region_rows, region_cols), block_size, stream, squares, counts, region_rows,
             region_cols);
      box_rms<<<box_rms_grid(part_rows, part_cols), block_size, 0, stream>>>(
          squares, counts, any_non_finite, region_y0, region_x0, region_rows, region_cols, part_y0, part_x0, part_cols,
          rows, cols, boxsize, out_rms);
      CHECK_GPU(cudaGetLastError());
    }
  }
  radix_median(RadixValues{out_rms}, out_rms, static_cast<std::size_t>(n_y) * static_cast<std::size_t>(n_x), false, 1.F,
               out_median, median_scratch, stream);
}

void gpu_combine_noise_map(const float *rms, const float *base_noise, const float *selfnoise_offset,
                           const float *dde_noise, const float selfnoise_scale, const float dde_scale,
                           float *out_noise_map, const size_t n_pixels, float *out_median, MedianScratch &scratch,
                           cudaStream_t stream)
{
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");
  radix_median(CombineNoise{rms, base_noise, selfnoise_offset, dde_noise, selfnoise_scale, dde_scale, out_noise_map},
               out_noise_map, n_pixels, false, 1.F, out_median, scratch, stream);
}

namespace
{
/**
 * \brief The noise of each pixel of a spectron slice, stored as the median's first pass reads it, with its
 * inverse-variance sums: the loop of the CPU combine_noise_map_rms and combine_noise_map_constant.
 *
 * Each pixel is read once, by the first pass: the sums are added to once.
 */
struct SpectronNoise
{
  const float *rms;
  const float *base_noise;
  GpuNoiseTerms terms;
  GpuInverseVarianceSums sums; ///< inverse_variance nullptr: no sums
  float base_factor;           ///< 1 + terms.noise_floor_excess, rounded to float
  float *out_noise_map;

  /// 4 blocks per SM: 64 registers for the double model term and the sums
  static constexpr unsigned int min_blocks_per_sm = 4;

  __device__ float operator()(const size_t i) const
  {
    const float rms_value = rms != nullptr ? rms[i] : 0.F;
    const float base = rms != nullptr && !(rms_value < *base_noise) ? rms_value : *base_noise;
    const float dde_term = terms.dde_scale * terms.dde_noise[i];
    const float selfnoise_term = terms.selfnoise_scale * terms.selfnoise_offset[i];
    const float sum = base * base * base_factor + selfnoise_term + dde_term;

    double model_term = 0.;
    if (terms.n_bands > 0)
    {
      for (std::int32_t band = 0; band < terms.n_bands; ++band)
      {
        model_term += terms.band_coefficients[band] *
                      static_cast<double>(terms.band_models[static_cast<size_t>(band) * terms.band_models_stride + i]);
      }
    }
    else if (terms.model != nullptr)
    {
      model_term = terms.model[i];
    }

    double noise = sqrt(static_cast<double>(sum) + model_term);
    if (terms.scale != nullptr)
    {
      noise *= terms.scale[i];
    }
    const auto result = static_cast<float>(noise);
    out_noise_map[i] = result;

    if (sums.inverse_variance != nullptr)
    {
      const double inverse_variance =
          (result != 0.F && isfinite(result) && base > 0.F) ? static_cast<double>(1.F / (base * base)) : 0.;
      if (inverse_variance != 0.)
      {
        sums.inverse_variance[i] += inverse_variance;
        sums.model_excess[i] +=
            inverse_variance * (static_cast<double>(selfnoise_term) + static_cast<double>(dde_term) + model_term);
        if (sums.channel_ivar != nullptr)
        {
          atomicAdd(&sums.channel_ivar[i], inverse_variance); // planes of other slots add into the same channel
        }
      }
    }
    return result;
  }
  __device__ float4 load4(const size_t i4) const
  {
    return {(*this)(4 * i4), (*this)(4 * i4 + 1), (*this)(4 * i4 + 2), (*this)(4 * i4 + 3)};
  }
};
} // namespace

void gpu_spectron_noise_map(const float *rms, const float *base_noise, const GpuNoiseTerms &terms,
                            const GpuInverseVarianceSums *sums, float *out_noise_map, const size_t n_pixels,
                            float *out_median, MedianScratch &scratch, cudaStream_t stream)
{
  BREIFAST_CHECK(n_pixels > 0, "the plane is not empty");
  BREIFAST_CHECK(terms.selfnoise_offset != nullptr && terms.dde_noise != nullptr,
                 "the selfnoise offset and DDE noise maps are given");
  BREIFAST_CHECK(terms.n_bands == 0 || (terms.band_models != nullptr && terms.band_coefficients != nullptr),
                 "the band models come with their coefficients");
  BREIFAST_CHECK(sums == nullptr || (sums->inverse_variance != nullptr && sums->model_excess != nullptr),
                 "the inverse variance and model excess sums are given");
  const SpectronNoise source{rms,
                             base_noise,
                             terms,
                             sums != nullptr ? *sums : GpuInverseVarianceSums{},
                             static_cast<float>(1.0 + terms.noise_floor_excess),
                             out_noise_map};
  radix_median(source, out_noise_map, n_pixels, false, 1.F, out_median, scratch, stream, true);
}
} // namespace breifast::gpu