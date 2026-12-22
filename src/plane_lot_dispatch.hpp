/**
 * \file plane_lot_dispatch.hpp
 * \brief The spectron port of procres' process_plane: one (interval, Stokes) plane, or a lot of them in parallel.
 *
 * A `SpectronLot` holds one `SpectronLotPlane` per (interval, Stokes) pair and the `SpectronPlaneInputs` groups the
 * planes point at. `run_spectron_lot()` runs `process_spectron_plane()` over the planes in parallel (TBB);
 * `process_spectron_plane()` runs every slice of `SpectronConfig::band_slices`, then the plane's spectral-variance
 * moments, into a `SpectronPlaneResult`.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "cpu/beam_kernel.hpp"
#include "cpu/channel_reductions.hpp"
#include "cpu/island_stamps.hpp"
#include "cpu/islands.hpp"
#include "cpu/scalar_reductions.hpp"
#include "host_memory.hpp"

namespace breifast
{
/**
 * \brief A (band, y, x) array whose planes are C-contiguous; `band_stride` is in elements, 0 for a broadcast band axis.
 */
template <typename T> struct BandArray
{
  const T *data = nullptr;
  std::ptrdiff_t band_stride = 0;
  const T *plane(std::int32_t band) const
  {
    return data + band * band_stride;
  }
  explicit operator bool() const
  {
    return data != nullptr;
  }
};

/**
 * \brief Per-run settings of the spectron pipeline: the closure variables of procres' process_plane that do not
 * change from plane to plane.
 */
struct SpectronConfig
{
  std::int32_t ny = 0;
  std::int32_t nx = 0;
  std::int32_t nfreq = 0;
  struct Slice
  {
    std::int32_t start;
    std::int32_t stop;
    std::string label;
  };
  std::vector<Slice> band_slices; ///< forward order, as procres builds them

  bool subtract_mean = false;
  enum class NoiseEstimator
  {
    rms,
    mad
  } noise_estimator = NoiseEstimator::rms;
  std::int32_t boxsize = 0;
  std::int32_t inner_boxsize = 10;
  double noise_floor_excess = 0.;
  bool selfnoise_bandwidth_scaling = true;
  double ddenoise_scaling_factor = 0.;
  float full_bandwidth = 0.F;
  double reject_noise_threshold = 0.;
  std::int32_t histogram_detail = 0;
  std::int32_t max_sigma_bin = 200;
  bool skip_detection = false;
  bool nominal_peaks = false; ///< flood_rate_early_planes and flood_rate_max
  double threshold = 6.;       ///< the nominal detection threshold (tail calibration counts islands above it)

  std::int32_t flood_cell_max = 0;
  std::int32_t flood_cell_size = 0;
  std::int32_t flood_cell_hard = 0;
  std::int32_t edge_margin = 0;
  double min_sigma_rms = 0.;

  bool beam_size = false;
  bool fixed_beam = false;          ///< beam_kernel is not None
  std::vector<float> fixed_kernel;  ///< (2*fixed_halfsize+1)^2
  std::int32_t fixed_halfsize = 0;
  double fixed_bmaj = 0.; ///< the scalar bmaj of a fixed beam (dipole radius)

  // the continuum sources of the dipole test, from the source catalog, or empty without the test
  std::vector<double> dipole_source_x;    ///< pixel x (column) of each source
  std::vector<double> dipole_source_y;    ///< pixel y (row) of each source
  std::vector<double> dipole_source_flux; ///< |peak flux| of each source
  double dipole_radius = 0.;
};

/**
 * \brief The noise estimator named `name`, "rms" or "mad"; throws std::invalid_argument for any other name.
 *
 * \param name  the estimator's name
 * \return the estimator
 */
SpectronConfig::NoiseEstimator noise_estimator_from(const std::string &name);

/**
 * \brief Checks the settings the kernels take as given: a plane of at most 2^31 - 1 pixels, which they index with
 *        32-bit signed integers, sizes that are not negative, a fixed beam kernel of (2 fixed_halfsize + 1)^2 values, a
 *        max_sigma_bin between 1 and 1536, band slices inside the channels and as many dipole y, x and flux values.
 *
 * \param config  the run's settings; throws std::invalid_argument naming the setting that fails
 */
void check_config(const SpectronConfig &config);

/**
 * \brief Per-plane inputs. Arrays are indexed by the Stokes slot procres uses for this plane (Q's for P).
 */
struct SpectronPlaneInputs
{
  // (nfreq, ny, nx) float32 views of the plane's cube slots, modified in place as procres does
  float *cube = nullptr; ///< the slot used for detection (Q's for P)
  std::ptrdiff_t cube_band_stride = 0;
  float *cube_u = nullptr; ///< U for P; when set, the slot above is replaced by sqrt(Q^2 + U^2) first
  std::ptrdiff_t cube_u_band_stride = 0;

  std::vector<uint8_t> nonzero_gate; ///< nfreq
  std::vector<float> weights;        ///< nfreq, float32 as procres has them, non-negative numbers
  std::vector<float> chanwidth;      ///< nfreq
  BandArray<uint8_t> accept_mask;    ///< (nfreq, ny, nx)
  BandArray<float> mean_image;       ///< (nfreq, ny, nx), when subtract_mean
  BandArray<float> snr_cutoff;
  BandArray<float> flux_cutoff;

  // 2D noise terms, float32
  const float *selfnoise_offset = nullptr;
  const float *dde_noise = nullptr;
  const float *nm_noise = nullptr;
  BandArray<float> nm_noise_band; ///< per-band noise model
  const float *noise_scale_sqrt = nullptr;
  const float *selfnoise = nullptr; ///< raw selfnoise, recorded per detection
  const float *baseline_flux = nullptr;

  /**
   * \brief Per-plane beam (float32, one per band), when beam_size and no fixed beam.
   */
  std::vector<float> bmaj, bmin, bpa;

  std::vector<double> slice_threshold; ///< detection threshold in force per band slice (forward order)

  /**
   * \brief procres' pb_ivar_sum[stokes], (nfreq, ny, nx): a running total over the planes of the Stokes.
   *
   * For each single-band slice of a multi-band cube, a plane adds iv, the inverse variance of the slice's noise map
   * (1 / base^2, see InverseVarianceSums), into the slice's channel.
   */
  double *pb_ivar = nullptr;
  std::span<std::mutex> pb_ivar_locks; ///< one lock per chunk of the pixels of pb_ivar

  /**
   * \brief procres' spectral-variance accumulators, added into here so that procres' main thread does not have to.
   *
   * This is what process_plane_result does with variance_stats, under its names. Each is a running total over the
   * planes of one Stokes, pixel by pixel, but the maxima, which every plane of every Stokes takes the max into, in
   * every slot. v is a pixel's value in one channel once the band slices have run (a single-band slice leaves its SNR
   * there), and only the plane's usable channels count.
   */
  struct Accumulators
  {
    double *spvar_sum = nullptr;      ///< (ny, nx) += the plane's sum over channels of v^2
    double *spskew_sum = nullptr;     ///< (ny, nx) += the plane's sum over channels of v^3
    double *spkurt_sum = nullptr;     ///< (ny, nx) += the plane's sum over channels of v^4
    double *spinvvar_sum = nullptr;   ///< (ny, nx) += the plane's inv_var: iv summed over its single-band slices
    double *spmodel_sum = nullptr;    ///< (ny, nx) += the plane's model_excess (see InverseVarianceSums)
    int64_t *spvar_counts = nullptr;  ///< (ny, nx) += the plane's number of usable channels
    double *spvar_max = nullptr;      ///< (nslots, ny, nx) the largest sum over channels of v^2 of any plane
    double *spkurt_max = nullptr;     ///< (nslots, ny, nx) the largest sum over channels of v^4 of any plane
    std::int32_t nslots = 0;          ///< number of slots of spvar_max and spkurt_max
    double *pb_var_sum = nullptr;     ///< (nfreq, ny, nx) += v^2, in each usable channel
    int64_t *pb_var_counts = nullptr; ///< (nfreq) += 1, for each usable channel
    std::span<std::mutex> locks;      ///< one lock per chunk of the pixels; chunk 0's also guards pb_var_counts
  };
  std::optional<Accumulators> accumulate;
};

/**
 * \brief The arrays every plane of a Stokes slot shares, copied into memory the group owns, and the inputs that read
 *        them.
 *
 * The memory comes from HostMemoryPool: page-locked once the GPU module has set the pool up, so that the GPU uploads
 * from it at full speed. A band array holds (nfreq, ny, nx) values, or one (ny, nx) plane with `band_stride` 0 when
 * the caller's band axis has one band or a zero stride. Moving a group keeps `inputs` valid; copying would not.
 */
struct SpectronGroup
{
  /// reads the arrays below and the run's baseline_flux and maxima; the per-plane fields and slice_threshold are left
  /// empty
  SpectronPlaneInputs inputs;

  HostVector<std::uint8_t> accept_mask;
  HostVector<float> mean_image;
  HostVector<float> snr_cutoff;
  HostVector<float> flux_cutoff;
  HostVector<float> nm_noise_band;
  HostVector<float> selfnoise_offset;
  HostVector<float> dde_noise;
  HostVector<float> nm_noise;
  HostVector<float> noise_scale_sqrt;
  HostVector<float> selfnoise;

  // what the planes add into, as defined at SpectronPlaneInputs::pb_ivar and SpectronPlaneInputs::Accumulators, or
  // empty: copies of the caller's arrays, which finish copies them back into
  HostVector<double> pb_ivar;
  HostVector<double> spvar_sum;
  HostVector<double> spskew_sum;
  HostVector<double> spkurt_sum;
  HostVector<double> spinvvar_sum;
  HostVector<double> spmodel_sum;
  HostVector<std::int64_t> spvar_counts;
  HostVector<double> pb_var_sum;
  HostVector<std::int64_t> pb_var_counts;

  // the caller's arrays the buffers above were copied from, which finish copies them back into
  double *caller_pb_ivar = nullptr;
  std::optional<SpectronPlaneInputs::Accumulators> caller_sums; ///< its maxima and locks are left empty

  SpectronGroup() = default;
  SpectronGroup(const SpectronGroup &) = delete;
  SpectronGroup &operator=(const SpectronGroup &) = delete;
  SpectronGroup(SpectronGroup &&) = default;
  SpectronGroup &operator=(SpectronGroup &&) = default;
};

namespace gpu
{
struct GpuSpectronRun; // gpu/gpu_band.hpp, which needs the CUDA headers
} // namespace gpu

/**
 * \brief One run of the spectron pipeline, built once: its settings, the baseline image, the maxima and one group per
 *        Stokes slot.
 */
struct SpectronRun
{
  SpectronConfig config;
  HostVector<float> baseline_flux; ///< (ny, nx), or empty without a baseline image
  HostVector<double> spvar_max;    ///< see SpectronPlaneInputs::Accumulators, or empty
  HostVector<double> spkurt_max;   ///< see SpectronPlaneInputs::Accumulators, or empty
  double *caller_spvar_max = nullptr;  ///< the caller's array spvar_max was copied from, which finish copies it into
  double *caller_spkurt_max = nullptr; ///< the same for spkurt_max
  std::vector<SpectronGroup> groups;
  bool use_gpu = false;
  /// the run on the device with use_gpu, else null; a shared_ptr, which code without the CUDA headers can destroy
  std::shared_ptr<gpu::GpuSpectronRun> gpu_run;

  static constexpr std::size_t lock_chunks = 256; ///< chunks of the pixels the planes add into, each with its lock
  /// one lock per chunk of the pixels of every group's pb_ivar
  std::vector<std::mutex> pb_ivar_locks = std::vector<std::mutex>(lock_chunks);
  /// one lock per chunk of the pixels of every group's accumulators and of the maxima, which every group shares
  std::vector<std::mutex> sum_locks = std::vector<std::mutex>(lock_chunks);

  SpectronRun() = default;
  SpectronRun(const SpectronRun &) = delete;
  SpectronRun &operator=(const SpectronRun &) = delete;
};

/**
 * \brief What process_plane returns, minus what the caller already has.
 */
struct SpectronPlaneResult
{
  bool returned_early = false; ///< no usable band: process_plane returned before the band loop
  std::vector<uint8_t> usable;
  std::int32_t live_without_finite = 0;

  bool any_minsig = false;
  double minsig = 0., maxsig = 0.;
  std::optional<std::vector<std::int64_t>> hist[3];
  std::vector<double> mednoises;
  double last_mednoise = 0.; ///< the `mednoise` the detection table divides by (the last band's)

  // detections
  std::vector<std::int64_t> x;
  std::vector<std::int64_t> y;
  std::vector<std::int64_t> size;
  std::vector<std::int64_t> flooded;
  std::vector<std::string> band;
  std::vector<float> flux, sigma_gmad, selfnoise, sigma_rms, sigma_lmad;
  std::vector<double> sigma, sigma_ext, enf, beamchi2, psf_iso, psf_iso_x, psf_corr, dip_src, dip_mirror, dip_sep,
      localnoise, boost;

  /**
   * \brief One detection, as spectron_measure_island() measures it.
   */
  struct Detection
  {
    std::int64_t y = 0;              ///< row of the peak pixel
    std::int64_t x = 0;              ///< column of the peak pixel
    std::int64_t size = 0;           ///< number of pixels of the island
    bool flooded = false;            ///< kept in a flooded cell under flood_cell_hard
    std::string band;                ///< label of the band slice
    float flux = 0.F;                ///< plane value at the peak
    double abs_snr = 0.;             ///< |snr| at the peak
    float snr_extended_box = 0.F;    ///< flux / (donut extreme / max_to_std_ratio)
    float snr_donut_rms = 0.F;       ///< flux / donut stddev
    float snr_donut_lmad = 0.F;      ///< flux / donut lmad
    float snr_global_mad = 0.F;      ///< flux / global MAD noise
    float noise_ratio = 0.F;         ///< noise map / base noise at the peak
    float local_noise = 0.F;         ///< max noise over the island
    float selfnoise = 0.F;           ///< raw selfnoise at the peak
    float boost = 0.F;               ///< flux boost against the baseline image, 0 without one
    float beam_chi2 = 0.F;           ///< reduced chi2 of the beam fit, 0 without beam_size
    plane_lot::detail::PsfShape psf; ///< NaNs without beam_size
    islands::DipoleMeasure dipole;   ///< the defaults without the dipole test
  };

  /**
   * \brief Appends `detection` to the detection columns, and counts it in flood_tagged when it is flooded.
   *
   * \param detection  the detection to append
   */
  void add(const Detection &detection);

  /**
   * \brief The peak of an island above the nominal threshold.
   */
  struct NominalPeak
  {
    double abs_snr; ///< |snr| at the peak
    size_t y;       ///< row of the peak pixel, the first in raster order (the tail calibration counts distinct positions)
    size_t x;       ///< column of the peak pixel
  };
  /**
   * \brief Nominal-threshold islands, by band label: one peak per island, in label order.
   */
  std::vector<std::pair<std::string, std::vector<NominalPeak>>> nominal_peaks;

  // counters the caller adds to its own
  std::int32_t flood_dropped_islands = 0;
  std::int32_t flood_dropped_cells = 0;
  std::int32_t edge_dropped = 0;
  std::int32_t rms_dropped = 0;
  std::int32_t flood_tagged = 0;

  // spectral variance (nfreq > 1)
  bool has_variance = false;
  std::vector<float> spvar, spskew, spkurt; ///< (ny, nx)
  std::int32_t counts = 0;
  std::vector<float> pb_var;       ///< (nfreq, ny, nx)
  std::vector<double> inv_var;     ///< (ny, nx), empty when no single-band slice contributed
  std::vector<double> model_excess;
};

inline void SpectronPlaneResult::add(const Detection &detection)
{
  y.push_back(detection.y);
  x.push_back(detection.x);
  size.push_back(detection.size);
  flooded.push_back(detection.flooded ? 1 : 0);
  flood_tagged += detection.flooded ? 1 : 0;
  band.push_back(detection.band);
  flux.push_back(detection.flux);
  sigma.push_back(detection.abs_snr);
  sigma_ext.push_back(detection.snr_extended_box);
  sigma_rms.push_back(detection.snr_donut_rms);
  sigma_lmad.push_back(detection.snr_donut_lmad);
  sigma_gmad.push_back(detection.snr_global_mad);
  enf.push_back(detection.noise_ratio);
  localnoise.push_back(detection.local_noise);
  selfnoise.push_back(detection.selfnoise);
  boost.push_back(detection.boost);
  beamchi2.push_back(detection.beam_chi2);
  psf_iso.push_back(detection.psf.isolation);
  psf_iso_x.push_back(detection.psf.isolation_without_others);
  psf_corr.push_back(detection.psf.core_correlation);
  dip_src.push_back(detection.dipole.source_flux);
  dip_mirror.push_back(detection.dipole.mirror_ratio);
  dip_sep.push_back(detection.dipole.separation);
}

struct ProcessBandScratch
{
  std::vector<float> row_window_sums;
  std::vector<std::int32_t> row_window_counts;
  std::vector<double> column_accumulators;
  std::vector<std::int64_t> column_counts;
  xt::xtensor<float, 2> snr;
  xt::xtensor<float, 2> windows_sums;
  xt::xtensor<float, 2> plane;
  std::vector<float> donut;                   ///< a detection's nonzero donut pixels, workspace of window_donut_stats()
  std::vector<std::uint32_t> radix_histogram; ///< workspace of the radix medians
  xt::xtensor<bool, 2> image_mask;
  xt::xtensor<float, 2> noise_map;
  xt::xtensor<float, 2> beam_stamp;
  islands::IslandLabels islands;
  std::vector<float> mean_image;              ///< a spectron slice's mean image, averaged over its usable bands
  std::vector<float> snr_cutoff;              ///< a spectron slice's SNR cutoff map, averaged over its usable bands
  std::vector<float> flux_cutoff;             ///< a spectron slice's flux cutoff map, averaged over its usable bands
  xt::xtensor<bool, 2> nominal_mask;          ///< a spectron slice's pixels above the nominal threshold
  xt::xtensor<float, 2> beam_kernel;          ///< a spectron slice's beam kernel
  xt::xtensor<float, 2> psf_stamp;            ///< stamp of a spectron detection's PSF-shape measurement
  std::vector<std::int32_t> psf_distance;     ///< workspace of stamp_psf_shape()
  std::vector<double> band_iv;                ///< one chunk of a spectron single-band slice's inverse variance
};

/**
 * \brief Local RMS noise estimate: a sliding `boxsize x boxsize` box filter over `plane`, edge-corrected so border
 *        windows use only their true (in-bounds) pixel count.
 *
 * Two separable passes: running sums of `plane^2` along each row, one row at a time into `scratch.row_window_sums`,
 * then along each column into `scratch.windows_sums`. The caller applies `make_noise_map(method='std')`'s median floor.
 *
 * \param scratch  [in,out] buffers reused across calls: the running sums and the result live here
 * \param plane    2D image to compute the noise map over
 * \param boxsize  full window width/height
 * \return `sqrt(mean of plane^2 within each pixel's window)`, same shape as `plane`. Refers to `scratch.windows_sums`,
 *         so it stays valid only until the next call sharing that scratch.
 */
const xt::xtensor<float, 2> &compute_rms_noise_map(ProcessBandScratch &scratch, const xt::xtensor<float, 2> &plane,
                                                   std::int32_t boxsize);

/**
 * \brief Processes one (interval, Stokes) plane on the spectron path: every band slice, its detections, and the
 *        plane's spectral-variance moments.
 *
 * Starts where the plane's cube slots are loaded and the plane is gated in. Forms Stokes P first when `in.cube_u` is
 * set. Runs the band slices in reverse, as procres does.
 *
 * \param config  the run's settings
 * \param in      the plane's inputs; [in,out] the cube slots and, when set, the run's accumulators are modified
 * \param out     [out] the plane's result
 */
void process_spectron_plane(const SpectronConfig &config, SpectronPlaneInputs &in, SpectronPlaneResult &out);

/**
 * \brief Flags into `out.usable` the channels that are gated in and hold a finite value.
 *
 * \param config      the run's settings
 * \param in          the plane's inputs, providing the nonzero gate
 * \param any_finite  [nfreq] nonzero for a channel with a finite pixel
 * \param out         [in,out] the plane's result; `usable` is written, live_without_finite is added to
 * \return true when a channel is usable
 */
inline bool spectron_usable_channels(const SpectronConfig &config, const SpectronPlaneInputs &in,
                                     std::span<const int> any_finite, SpectronPlaneResult &out)
{
  out.usable.assign(static_cast<size_t>(config.nfreq), 0);
  for (std::int32_t b = 0; b < config.nfreq; ++b)
  {
    const bool finite = any_finite[static_cast<size_t>(b)] != 0;
    const bool gated = in.nonzero_gate[static_cast<size_t>(b)] != 0;
    out.usable[static_cast<size_t>(b)] = finite && gated ? 1 : 0;
    out.live_without_finite += gated && !finite ? 1 : 0;
  }
  return std::ranges::any_of(out.usable, [](uint8_t flag) { return flag != 0; });
}

/**
 * \brief The beam axes of a band slice: the weighted means over its usable bands, or the fixed beam's.
 */
struct SpectronBeamAxes
{
  float bmaj;        ///< plain mean of bmaj, for the kernel size and the dipole radius
  float sigma_major; ///< weighted mean of bmaj
  float sigma_minor; ///< weighted mean of bmin
  float rotation;    ///< weighted mean of bpa
};

/**
 * \brief The beam axes of a band slice.
 *
 * \param config  the run's settings, providing the fixed beam when there is one
 * \param in      the plane's inputs, providing the per-band beam axes and weights
 * \param slice   the band slice
 * \param usable  one flag per channel
 * \param n_used  number of usable channels in the slice
 * \param sumww   sum of the weights of the slice's usable channels
 * \return the slice's beam axes
 */
inline SpectronBeamAxes spectron_beam_axes(const SpectronConfig &config, const SpectronPlaneInputs &in,
                                           const SpectronConfig::Slice &slice, std::span<const bool> usable,
                                           std::int32_t n_used, float sumww)
{
  using plane_lot::detail::usable_band_sum;
  using plane_lot::detail::usable_band_weighted_sum;
  if (config.fixed_beam)
  {
    const float sigma = static_cast<float>(2 * config.fixed_halfsize + 1) / 6.F;
    return {static_cast<float>(config.fixed_bmaj), sigma, sigma, 0.F};
  }
  return {usable_band_sum(in.bmaj, usable, slice.start, slice.stop) / static_cast<float>(n_used),
          usable_band_weighted_sum(in.bmaj, in.weights, usable, slice.start, slice.stop) / sumww,
          usable_band_weighted_sum(in.bmin, in.weights, usable, slice.start, slice.stop) / sumww,
          usable_band_weighted_sum(in.bpa, in.weights, usable, slice.start, slice.stop) / sumww};
}

/**
 * \brief The sum of the weights of a band slice's usable channels, which the slice image and beam divide by.
 *
 * \throws std::invalid_argument when it is not positive
 */
inline float spectron_slice_weight_sum(const SpectronPlaneInputs &in, const SpectronConfig::Slice &slice,
                                       std::span<const bool> usable)
{
  const float sumww = plane_lot::detail::usable_band_sum(in.weights, usable, slice.start, slice.stop);
  if (!(sumww > 0.F))
  {
    throw std::invalid_argument("spectron: weights: the usable channels of band slice " + slice.label +
                                " have no weight");
  }
  return sumww;
}

/**
 * \brief The island count of each flood cell of a slice.
 *
 * \param config  the run's settings
 * \param peaks   the slice's islands
 * \param out     [in,out] the plane's result; flood_dropped_cells is added to
 * \return the island count of each `flood_cell_size` cell, row major; empty when the flood cap is off or the slice
 *         has at most `flood_cell_max` islands
 */
std::vector<std::int32_t> spectron_flood_cell_counts(const SpectronConfig &config,
                                                     std::span<const islands::IslandLabels::PeakInfo> peaks,
                                                     SpectronPlaneResult &out);

/**
 * \brief The beam of a band slice, the same for all its detections.
 */
struct SpectronSliceBeam
{
  std::int32_t halfsize = 0;                              ///< beam kernel half-width
  std::span<const float> kernel;                          ///< the fixed kernel, or the kernel buffer
  std::optional<plane_lot::detail::PsfStampGeometry> psf; ///< nullopt without beam_size
  double dipole_radius = 0.;                              ///< max(dipole_radius * bmaj, 2); 0 without dipole test
};

/**
 * \brief The beam kernel, PSF-shape geometry and dipole radius of a band slice.
 *
 * \param config         the run's settings
 * \param in             the plane's inputs, providing the per-band beam axes and weights
 * \param slice          the band slice
 * \param usable         one flag per channel
 * \param n_used         number of usable channels in the slice
 * \param sumww          sum of the weights of the slice's usable channels
 * \param kernel_buffer  [out] receives the slice's kernel when there is no fixed beam
 * \return the slice's beam; empty without beam_size
 */
SpectronSliceBeam spectron_slice_beam(const SpectronConfig &config, const SpectronPlaneInputs &in,
                                      const SpectronConfig::Slice &slice, std::span<const bool> usable,
                                      std::int32_t n_used, float sumww, xt::xtensor<float, 2> &kernel_buffer);

/**
 * \brief One (interval, Stokes) plane of a spectron lot: what changes from plane to plane.
 */
struct SpectronLotPlane
{
  float *cube = nullptr; ///< the slot used for detection (Q's for P), C-contiguous (ny, nx) planes
  std::ptrdiff_t cube_band_stride = 0;
  float *cube_u = nullptr; ///< U for P
  std::ptrdiff_t cube_u_band_stride = 0;

  std::vector<uint8_t> nonzero_gate; ///< nfreq
  std::vector<float> weights;        ///< nfreq, non-negative numbers
  std::vector<float> bmaj;           ///< nfreq, when beam_size and no fixed beam
  std::vector<float> bmin;           ///< nfreq, when beam_size and no fixed beam
  std::vector<float> bpa;            ///< nfreq, when beam_size and no fixed beam
  size_t group_index = 0;            ///< the plane's Stokes slot, in SpectronLot::groups
};

/**
 * \brief The planes of a spectron lot and what the planes of each Stokes slot share.
 *
 * procres loads a lot of intervals as one (polarization, frequency, time, m, l) array; with the windowed tail
 * calibration on, a lot never straddles a calibration window, so the thresholds stay the same for all its planes. A
 * group is the SpectronPlaneInputs of its Stokes slot with the per-plane fields left empty: plane_inputs fills
 * `cube`, `cube_u`, `nonzero_gate`, `weights`, `bmaj`, `bmin` and `bpa` from each plane.
 */
struct SpectronLot
{
  std::vector<SpectronLotPlane> planes;
  std::vector<SpectronPlaneInputs> groups;
};

/**
 * \brief The inputs of the lot's plane `index`: its group's, with the plane's cube slots, gate, weights and beam.
 *
 * \param lot    the lot
 * \param index  the plane, in `lot.planes`
 * \return the plane's inputs
 */
SpectronPlaneInputs plane_inputs(const SpectronLot &lot, size_t index);

/**
 * \brief Runs process_spectron_plane on every plane of the lot, in parallel (numa_parallel_for).
 *
 * The planes share the groups' accumulators, folded under one lock. A plane that throws leaves its result empty and its
 * exception in `errors`; the other planes go on.
 *
 * \param config       the run's settings
 * \param lot          [in,out] the lot; the cube slots and the accumulators are modified in place
 * \param num_threads  total number of threads; `<= 0` uses every core
 * \param errors       [out] one entry per plane, null for the planes that finished
 * \return one result per plane, in `lot.planes` order
 */
std::vector<SpectronPlaneResult> run_spectron_lot(const SpectronConfig &config, SpectronLot &lot, int num_threads,
                                                  std::vector<std::exception_ptr> &errors);
} // namespace breifast