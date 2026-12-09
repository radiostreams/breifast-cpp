#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "common/island_label.hpp"

namespace breifast::plane_lot::detail
{

/**
 * \brief Copies the `(2 * radius + 1)^2` window of `plane` centred on `(centre_y, centre_x)` into `out_stamp`.
 *
 * Pixels where the window leaves the plane are zero. The same stamp as slicing a plane padded with `radius` zeros on
 * every side, without building the padded plane. Writes `out_stamp` completely.
 *
 * \param plane      `[n_y, n_x]` values, row major
 * \param n_y        number of rows of `plane`
 * \param n_x        number of columns of `plane`
 * \param centre_y   row of the window centre
 * \param centre_x   column of the window centre
 * \param radius     window half-width
 * \param out_stamp  [out] `[2 * radius + 1, 2 * radius + 1]` values, row major
 */
void stamp_extract(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t centre_y, std::int32_t centre_x,
                   std::int32_t radius, std::span<float> out_stamp);

/**
 * \brief Zeros the `(2 * inner_boxsize + 1)^2` block at the centre of a square stamp, in place.
 *
 * A block wider than the stamp is clipped to it, so `inner_boxsize >= radius` zeros the whole stamp.
 *
 * \param stamp          [in,out] `[2 * radius + 1, 2 * radius + 1]` values, row major
 * \param radius         stamp half-width
 * \param inner_boxsize  half-width of the block to zero
 */
void stamp_zero_inner_box(std::span<float> stamp, std::int32_t radius, std::int32_t inner_boxsize);

/**
 * \brief `max(|min|, |max|)` over the stamp.
 *
 * The minimum is a running minimum starting at `FLT_MAX` and the maximum a running maximum starting at `lowest()`. NaN
 * pixels are ignored, and a stamp without any other value gives `FLT_MAX`.
 *
 * \param stamp  the stamp values
 * \return `max(|min|, |max|)` of the stamp
 */
float stamp_abs_extreme(std::span<const float> stamp);

/**
 * \brief Spread of the nonzero pixels of a stamp, see stamp_donut_stats().
 */
struct DonutStats
{
  double stddev; ///< xt::stddev of the nonzero pixels (a double), 0 when there are none
  float lmad;    ///< 1.4826 * xt::median of their absolute values, 0 when there are none
  float extreme; ///< largest absolute value of the pixels, NaNs left out; 0 when there is none
  bool has_nan;  ///< a pixel is NaN
};

/**
 * \brief Standard deviation and median absolute value of the nonzero pixels of a stamp.
 *
 * The nonzero pixels are the donut around an island once its inner box is zeroed. Gives the floats of the xtensor
 * expressions the detection loop used (xt::stddev, xt::median), in one pass over the stamp and a radix median.
 *
 * \param stamp      `[2 * radius + 1, 2 * radius + 1]` values, row major
 * \param radius     stamp half-width
 * \param donut      [out] workspace, resized to the stamp size and overwritten with the nonzero pixels
 * \param histogram  [out] workspace of the radix median
 * \return the spread of the nonzero pixels
 */
DonutStats stamp_donut_stats(std::span<const float> stamp, std::int32_t radius, std::vector<float> &donut,
                             std::vector<std::uint32_t> &histogram);

/**
 * \brief stamp_donut_stats() of the donut around `(centre_y, centre_x)`, read from the plane.
 *
 * The same values as stamp_extract(), stamp_zero_inner_box() and stamp_donut_stats() on the
 * `(2 * radius + 1)^2` window, without the stamp: the window's rows are read from the plane, minus the pixels of the
 * inner box and those outside the plane, in the stamp's raster order.
 *
 * \param plane          `[n_y, n_x]` values, row major
 * \param n_y            number of rows of `plane`
 * \param n_x            number of columns of `plane`
 * \param centre_y       row of the window centre
 * \param centre_x       column of the window centre
 * \param radius         window half-width
 * \param inner_boxsize  half-width of the inner box, clipped to the window
 * \param donut          [out] workspace, resized to the window size and overwritten with the nonzero pixels
 * \param histogram      [out] workspace of the radix median
 * \return the spread of the nonzero pixels
 */
DonutStats window_donut_stats(std::span<const float> plane, size_t n_y, size_t n_x, std::int32_t centre_y,
                              std::int32_t centre_x, std::int32_t radius, std::int32_t inner_boxsize,
                              std::vector<float> &donut, std::vector<std::uint32_t> &histogram);

/**
 * \brief Reduced chi2 of a stamp against the beam kernel, over the nonzero stamp pixels.
 *
 * Computed with the xtensor expressions the detection loop used. The kernel is scaled to the stamp
 * (`sum(stamp) / sum(kernel)`), and the result is `sum(residual^2) / (adjacent_noise^2 * count)` over the `count`
 * nonzero pixels. 0 when there is no nonzero pixel or `adjacent_noise` is 0.
 *
 * \param beam_stamp      `[2 * halfsize + 1, 2 * halfsize + 1]` values, row major
 * \param beam_kernel     same shape as `beam_stamp`
 * \param halfsize        stamp half-width
 * \param adjacent_noise  noise estimate of the donut around the island, normalises the chi2
 * \return the reduced chi2
 */
float stamp_beam_chi2(std::span<const float> beam_stamp, std::span<const float> beam_kernel, std::int32_t halfsize,
                      float adjacent_noise);

/**
 * \brief Where a stamp pixel lies relative to the peak, in units of the beam FWHM `fw`.
 */
enum class PsfRegion : std::uint8_t
{
  none,    ///< 1.5 fw < r < 2 fw, or r > 6 fw
  core,    ///< r <= 1.5 fw
  annulus, ///< 2 fw <= r <= 6 fw
};

/**
 * \brief What the PSF-shape measurement needs of a slice's beam, the same for all its detections.
 */
struct PsfStampGeometry
{
  double fwhm = 0.;                  ///< `fw = max(2.355 * sqrt(sigma_major * sigma_minor), 1)`, in pixels
  std::int32_t radius = 0;           ///< stamp half-width, `min(ceil(6 fw), pad - 1)`
  std::int32_t dilation_steps = 0;   ///< `max(round(fw), 1)`
  std::vector<PsfRegion> region;     ///< [w * w] region of each stamp pixel, `w = 2 * radius + 1`
  std::vector<double> core_template; ///< [w * w] beam Gaussian minus its mean over the core, 0 outside the core
  double core_template_sum2 = 0.;    ///< sum of `core_template^2`
  size_t n_core = 0;                 ///< number of core pixels
};

/**
 * \brief Builds the PSF-shape geometry of a slice's beam.
 *
 * The template is `exp(-(x0^2 / (2 sigma_major^2) + x1^2 / (2 sigma_minor^2)))` over the stamp offsets rotated by
 * `rotation`, without the unit-sum normalisation (the correlation does not depend on the template's scale).
 *
 * \param sigma_major  beam sigma along the first axis, in pixels
 * \param sigma_minor  beam sigma along the second axis, in pixels
 * \param rotation     beam rotation, in radians
 * \param pad          padding of the plane around the island stamps; the stamp radius stays below it
 * \return the geometry
 */
PsfStampGeometry build_psf_stamp_geometry(double sigma_major, double sigma_minor, double rotation, std::int32_t pad);

/**
 * \brief PSF-shape measurement of one detection, see stamp_psf_shape().
 */
struct PsfShape
{
  double isolation;                ///< |peak| / max |v| over the nonzero annulus pixels, NaN without any
  double isolation_without_others; ///< same, without the annulus pixels near another island
  double core_correlation;         ///< Pearson correlation of the sign-corrected core with the template, in [-1, 1]
};

/**
 * \brief Isolation and core correlation of one detection, in one pass over its stamp.
 *
 * The annulus pixels within `dilation_steps` cross steps (L1 distance, inside the stamp) of a pixel of another island
 * are left out of `isolation_without_others`. The correlation runs over the core pixels multiplied by the sign of
 * `peak_flux`, and is NaN when they are all equal or one is NaN.
 *
 * \param stamp      `[w, w]` plane around the peak, from stamp_extract() with `geometry.radius`
 * \param labels     `[n_y, n_x]` island labels of the plane, row major
 * \param n_y        number of rows of the plane
 * \param n_x        number of columns of the plane
 * \param peak_y     row of the peak, the stamp centre
 * \param peak_x     column of the peak, the stamp centre
 * \param own_label  label of this detection's island
 * \param peak_flux  plane value at the peak
 * \param geometry   the slice's geometry, from build_psf_stamp_geometry()
 * \param distance   [out] workspace of `w * w` longs
 * \return the measurement
 */
PsfShape stamp_psf_shape(std::span<const float> stamp, std::span<const common::IslandLabel> labels, size_t n_y,
                         size_t n_x, std::int32_t peak_y, std::int32_t peak_x, common::IslandLabel own_label,
                         float peak_flux, const PsfStampGeometry &geometry, std::span<std::int32_t> distance);

} // namespace breifast::plane_lot::detail
