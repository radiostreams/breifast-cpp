/**
 * \file plane_lot_dispatch.hpp
 * \brief Manual C++ reimplementation of breifast.py's per-lot plane-processing dispatch (breifast.py:1157-1197).
 *
 * Pipeline shape: a `LotBatch` holds one `PlaneBatchItem` per (interval, stokes) pair plus the shared
 * `PlaneBatchGroup` arrays each item's group_index points at. `run_lot_core()`/`run_batch_core()` dispatch
 * `process_plane()` over all items in parallel (via TBB); `process_plane()` loops over `PlaneConfig::band_slices`,
 * calling `process_band()` for each; `process_band()` computes the band's weighted image, noise map, SNR, and
 * (eventually) per-island detections into a shared `ProcessPlaneResult&`.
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
#include <string>
#include <vector>

#include <xtensor/containers/xarray.hpp>
#include <xtensor/core/xmath.hpp>
#include <xtensor/core/xshape.hpp>
#include <xtensor/core/xtensor_forward.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/reducers/xreducer.hpp>
#include <xtensor/views/xslice.hpp>
#include <xtensor/views/xview.hpp>

#include "cpu/beam_kernel.hpp"
#include "cpu/channel_reductions.hpp"
#include "cpu/island_stamps.hpp"
#include "cpu/islands.hpp"
#include "cpu/scalar_reductions.hpp"
#include "detection_arrays.hpp"
#include "host_memory.hpp"
#include "process_plane_result.hpp"

namespace breifast
{
/**
 * \brief One contiguous range of channels within a plane, processed as one unit.
 *
 * Iterable (`begin()`/`end()`) over its channel indices via `std::views::iota`. `xrange()` returns a fresh
 * `xt::range(start, stop)` on every call — xtensor's range adaptor must be constructed at each `xt::view()`
 * call site, not stored and reused, or stride computation breaks.
 */
struct BandSlice
{
  std::int32_t start = std::numeric_limits<std::int32_t>::max();
  std::int32_t stop = std::numeric_limits<std::int32_t>::lowest();
  /**
   * \brief Precomputed self-noise scaling factor for this band (Python's `snsf` = `full_bandwidth / bandwidth`).
   *
   * Supplied by the Python side rather than computed here.
   */
  float selfnoise_scale_factor = std::numeric_limits<float>::quiet_NaN();
  std::string label;

  auto begin() const
  {
    return std::views::iota(start, stop).begin();
  }
  auto end() const
  {
    return std::views::iota(start, stop).end();
  }

  auto cbegin() const
  {
    return std::views::iota(start, stop).begin();
  }
  auto cend() const
  {
    return std::views::iota(start, stop).end();
  }

  size_t size() const
  {
    return stop - start;
  }

  auto xrange() const
  {
    return xt::range(start, stop);
  }
};

/**
 * \brief Run-level configuration shared by every plane/band processed in a lot.
 *
 * Mirrors the keyword arguments of breifast.py's per-plane processing loop (subtract_mean, noise-estimator choice,
 * cutoff/threshold parameters, etc.).
 */
class PlaneConfig
{
private:
  mutable std::optional<float> max_to_std_ratio_value_;

public:
  std::vector<BandSlice> band_slices;
  bool subtract_mean = false;
  bool use_rms_noise_estimator = true;
  std::int32_t boxsize = 0;
  std::int32_t inner_boxsize = 10;
  float ddenoise_scaling_factor = 1.f;
  float full_bandwidth = 0.f;
  float reject_noise_threshold = 0.f;
  std::int32_t histogram_detail = 0;
  std::int32_t max_sigma_bin = 200;
  float threshold = 0.f;
  bool save_stat_cubes = false;
  bool beam_size_enabled = false;
  std::optional<xt::xtensor<double, 2>> fixed_beam_kernel;
  std::int32_t fixed_beam_halfsize = 0;
  std::optional<xt::xtensor<float, 2>> baseline_flux;

  /**
   * \brief max_to_std_ratio() for this config's postage-stamp box (`(2*(boxsize/2)+1)^2` pixels), cached per instance
   *        after the first call.
   *
   * \return the cached ratio
   */
  float max_to_std_ratio_value() const
  {
    if (max_to_std_ratio_value_.has_value())
    {
      return *max_to_std_ratio_value_;
    }
    const auto radius = boxsize / 2;
    const auto n = (2 * radius + 1) * (2 * radius + 1);
    max_to_std_ratio_value_ = plane_lot::detail::max_to_std_ratio(static_cast<size_t>(n));
    return *max_to_std_ratio_value_;
  }
};

/**
 * \brief One (interval, stokes) unit of work: a plane's worth of channel data.
 *
 * `group_index` looks up the shared `PlaneBatchGroup` (accept_mask, mean_image, noise arrays) this item's Stokes
 * label reuses across many planes in the lot.
 */
struct PlaneBatchItem
{
  size_t group_index = 0;
  HostCube stokes_cube; ///< pooled, page-locked in GPU builds: the GPU uploads it at full speed
  xt::xtensor<float, 1> weights;
  xt::xtensor<bool, 1> nonzero_channels;
  std::string stokes_label;
  std::optional<xt::xtensor<float, 1>> beam_major_axis, beam_minor_axis, beam_position_angle;
};

/**
 * \brief Per-Stokes-label arrays shared by every `PlaneBatchItem` that references them via `group_index` (accept
 *        mask, mean image, noise/cutoff maps).
 */
struct PlaneBatchGroup
{
  xt::xtensor<bool, 3> accept_mask;
  std::optional<xt::xtensor<float, 3>> mean_image;
  xt::xtensor<float, 2> selfnoise_offset;
  xt::xtensor<float, 2> selfnoise_raw;
  xt::xtensor<float, 2> dde_noise;
  std::optional<xt::xtensor<float, 3>> flux_cutoff;
  std::optional<xt::xtensor<float, 3>> snr_cutoff;
};

/**
 * \brief A group's cutoff maps averaged over each band, indexed like `PlaneConfig::band_slices`; a map the group does
 *        not have leaves its vector empty.
 */
struct BandCutoffPlanes
{
  std::vector<std::vector<float>> snr;  ///< `[n_bands][n_pixels]` mean of `snr_cutoff` over each band
  std::vector<std::vector<float>> flux; ///< `[n_bands][n_pixels]` mean of `flux_cutoff` over each band
};

/**
 * \brief Averages the group's cutoff maps over each band of the config, in float (see band_average()).
 *
 * The maps are the same for every plane of the group, so run_batch_core() averages them once per run.
 *
 * \param group   the group, providing the optional `snr_cutoff` and `flux_cutoff`
 * \param config  the run-level configuration, providing the band slices
 * \return the averaged maps
 */
BandCutoffPlanes average_cutoffs_over_bands(const PlaneBatchGroup &group, const PlaneConfig &config);

/**
 * \brief One already-loaded lot: every plane to process, plus the groups they reference — the input to
 *        run_lot_core().
 */
struct LotBatch
{
  std::vector<PlaneBatchItem> planes;
  std::vector<PlaneBatchGroup> groups; ///< indexed by PlaneBatchItem::group_index
};

/**
 * \brief The beam of one band: its half size, and its kernel, empty when the beam is disabled.
 */
struct BeamKernel
{
  std::int32_t halfsize = 0;
  std::optional<xt::xtensor<float, 2>> kernel;
};

/**
 * \brief Half size and kernel of the beam for the band: the fixed kernel of the config, or a Gaussian built from the
 *        band's weighted beam axes.
 *
 * Both backends call it, so they use the same kernel.
 *
 * \param item    the plane, providing the weights and the beam axes
 * \param band    the band to build the beam for
 * \param config  the run-level configuration, providing the fixed kernel when there is one
 * \return the beam of the band
 */
inline BeamKernel beam_kernel_for_band(const PlaneBatchItem &item, const BandSlice &band, const PlaneConfig &config)
{
  BeamKernel beam;
  if (config.beam_size_enabled)
  {
    if (config.fixed_beam_kernel.has_value())
    {
      beam.halfsize = config.fixed_beam_halfsize;
      beam.kernel = xt::xtensor<float, 2>(*config.fixed_beam_kernel);
    }
    else
    {
      float beam_kernel_halfsize_flt = 0.F;
      for (auto i_channel = band.start; i_channel < band.stop; ++i_channel)
      {
        beam_kernel_halfsize_flt += (*item.beam_major_axis)(i_channel);
      }
      beam_kernel_halfsize_flt *= 3 / static_cast<float>(band.size());
      beam.halfsize = static_cast<std::int32_t>(beam_kernel_halfsize_flt) + 1;

      // The band weights and their sum, computed as process_band computes them.
      const xt::xtensor<float, 1> weights_sliced = xt::view(item.weights, band.xrange());
      const float weights_sum = std::accumulate(weights_sliced.cbegin(), weights_sliced.cend(), 0.F);
      const auto beam_major_sliced = xt::view(*item.beam_major_axis, band.xrange());
      const auto beam_minor_sliced = xt::view(*item.beam_minor_axis, band.xrange());
      const auto beam_position_angle_sliced = xt::view(*item.beam_position_angle, band.xrange());
      const float beam_major_weighted = xt::sum(beam_major_sliced * weights_sliced)() / weights_sum;
      const float beam_minor_weighted = xt::sum(beam_minor_sliced * weights_sliced)() / weights_sum;
      const auto beam_position_angle_weighted = xt::sum(beam_position_angle_sliced * weights_sliced)() / weights_sum;
      beam.kernel = build_gaussian_beam_kernel(beam.halfsize, beam_major_weighted, beam_minor_weighted,
                                               beam_position_angle_weighted);
    }
  }
  return beam;
}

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
 * \brief Opaque per-run store the spectron binding keeps its C-contiguous copies of non-contiguous input images in.
 */
struct InputCache;

/**
 * \brief Per-run settings of the spectron pipeline: the closure variables of procres' process_plane that do not
 * change from plane to plane.
 */
struct SpectronConfig
{
  /**
   * \brief C-contiguous copies of per-run input images that arrived with other memory layouts, made once per run.
   *
   * See plane_lot_bindings.cpp. Lives and dies with the run's Config.
   */
  mutable std::shared_ptr<InputCache> input_cache;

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

  std::vector<double> dip_x;
  std::vector<double> dip_y;
  std::vector<double> dip_flux;
  double dipole_radius = 0.;
};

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
  std::vector<float> weights;        ///< nfreq, float32 as procres has them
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

  // accumulator for the per-band inverse thermal variance (pb_ivar_sum[stokes]), shared between planes
  double *pb_ivar = nullptr;
  std::span<std::mutex> pb_ivar_locks; ///< one lock per chunk of the pixels of pb_ivar

  /**
   * \brief procres' spectral-variance accumulators, folded here so that procres' main thread does not have to.
   *
   * This is what process_plane_result does with variance_stats: per-Stokes slices except the maxima, which take every
   * slot.
   */
  struct Accumulators
  {
    double *spvar_sum = nullptr, *spskew_sum = nullptr, *spkurt_sum = nullptr; ///< (ny, nx)
    double *spinvvar_sum = nullptr, *spmodel_sum = nullptr;                    ///< (ny, nx)
    int64_t *spvar_counts = nullptr;                                           ///< (ny, nx)
    double *spvar_max = nullptr, *spkurt_max = nullptr;                        ///< (nslots, ny, nx)
    std::int32_t nslots = 0;
    double *pb_var_sum = nullptr;     ///< (nfreq, ny, nx)
    int64_t *pb_var_counts = nullptr; ///< (nfreq)
    std::span<std::mutex> locks;      ///< one lock per chunk of the pixels; chunk 0's also guards pb_var_counts
  };
  std::optional<Accumulators> accumulate;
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
  std::array<std::vector<std::int64_t>, 3> histograms;
  xt::xtensor<float, 2> windows_sums;
  xt::xtensor<float, 2> plane;
  std::vector<float> donut;                   ///< a detection's nonzero stamp pixels, workspace of stamp_donut_stats()
  std::vector<std::uint32_t> radix_histogram; ///< workspace of the radix medians
  xt::xtensor<bool, 2> image_mask;
  xt::xtensor<float, 2> noise_map;
  xt::xtensor<float, 2> stamp;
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
 * \brief Convert `plane` to SNR units and apply the full per-pixel cutoff cascade in one pass
 *        (breifast.py:741-804): SNR/valid-noisemap masking, optional `snr_cutoff`/`flux_cutoff`/
 *        `reject_noise_threshold` filters, histogram accumulation, plane-level min/max sigma tracking, and finally
 *        the `threshold` mask.
 *
 * `image_mask` is refined in place through four cumulative (never-widening) stages per pixel. `scratch.snr` and
 * `scratch.histograms` are resized-and-reused scratch buffers; `result.histograms` is overwritten from
 * `scratch.histograms` each call.
 * `result.min_sigma`/`max_sigma` persist and combine across every `process_band()` call for the plane.
 *
 * \param scratch        [in,out] supplies `scratch.snr` (resized to `plane`'s shape) and `scratch.histograms`
 *                       (resized to `config.max_sigma_bin * 2`), both reused across calls to avoid a per-call
 *                       allocation
 * \param plane          band's weighted (or raw, for single-channel bands) image
 * \param noise_map      combined noise map for this band (see process_band())
 * \param median_noise       median of `noise_map`, used by the `reject_noise_threshold` filter
 * \param snr_cutoff_plane   `[n_pixels]` the group's `snr_cutoff` averaged over the band, or empty for no cutoff
 * \param flux_cutoff_plane  `[n_pixels]` the group's `flux_cutoff` averaged over the band, or empty for no cutoff
 * \param image_mask         [in,out] narrowed in place to the final per-pixel mask
 * \param config             supplies `max_sigma_bin`, `histogram_detail`, `threshold`, `reject_noise_threshold`
 * \param result             [in,out] histogram and min/max-sigma outputs are written here
 */
void compute_snr_and_apply_filters(ProcessBandScratch &scratch, const xt::xtensor<float, 2> &plane,
                                   const xt::xtensor<float, 2> &noise_map, float median_noise,
                                   std::span<const float> snr_cutoff_plane, std::span<const float> flux_cutoff_plane,
                                   xt::xtensor<bool, 2> &image_mask, const PlaneConfig &config,
                                   ProcessPlaneResult &result);

/**
 * \brief Process one band slice of one plane: mask, weight, denoise, convert to SNR, label islands, and compute
 *        every per-detection statistic for this band.
 *
 * Mirrors breifast.py's per-band-slice body inside the plane loop. Steps, each with early-exit checks so later,
 * more expensive work is skipped when possible: OR-reduce `accept_mask` across the band's channels; compute the
 * weighted-mean (or raw, for single-channel bands) image with optional mean subtraction; combine an RMS-box or
 * global-MAD noise estimate with the group's self-noise/DDE-noise maps; convert to SNR and apply cutoff filters via
 * compute_snr_and_apply_filters(). Label connected-component islands via breifast::islands::label_islands(), then
 * for each island extract a zero-padded postage stamp to estimate adjacent noise (feeding the extended-box/RMS/
 * local-MAD SNR variants), optionally fit a beam kernel for `beam_chi2`, and optionally compute flux `boost`
 * against `config.baseline_flux`. Writes histogram/min-max-sigma outputs and detections into `result`, shared
 * across every band of the plane.
 *
 * \param scratch  [in,out] per-thread buffers reused across calls
 * \param item     [in,out] plane data (stokes cube, weights, nonzero-channel mask, optional beam axes) to process.
 *                 Mutated for single-channel bands, which overwrite their channel's `stokes_cube` slice with SNR
 *                 values.
 * \param group    shared per-Stokes arrays (accept mask, mean image, noise maps)
 * \param band     channel range this call processes
 * \param config   run-level configuration
 * \param snr_cutoff_plane   the group's `snr_cutoff` averaged over the band, or empty
 * \param flux_cutoff_plane  the group's `flux_cutoff` averaged over the band, or empty
 * \param result   [in,out] accumulator shared across all of this plane's process_band() calls
 */
void process_band(ProcessBandScratch &scratch, PlaneBatchItem &item, const PlaneBatchGroup &group,
                  const BandSlice &band, const PlaneConfig &config, std::span<const float> snr_cutoff_plane,
                  std::span<const float> flux_cutoff_plane, ProcessPlaneResult &result);

/**
 * \brief Compute per-pixel spectral-variance QA stats across all of a plane's frequency channels (raw sums of
 *        squares/cubes/4th powers per pixel).
 *
 * Diagnostic aggregation only, not part of source detection — see breifast.py:960-1095's
 * `spvar`/`spskew`/`spkurt` computation and its running-sum accumulation in `process_plane_result`
 * (breifast.py:1107-1153).
 *
 * \param item    plane data providing the channel cube to accumulate over
 * \param group   shared per-Stokes arrays
 * \param config  run-level configuration
 * \return accumulated per-pixel moment sums and channel-validity mask
 */
SpectralVarianceStats compute_spectral_variance_stats(const PlaneBatchItem &item, const PlaneBatchGroup &group,
                                                      const PlaneConfig &config);

/**
 * \brief Process every band of one plane, then (for multi-channel planes) compute plane-wide spectral-variance
 *        QA stats.
 *
 * \param scratch  [in,out] per-thread buffers reused across calls
 * \param config   run-level configuration, including the band slices to process
 * \param item     [in,out] plane data to process
 * \param group    shared per-Stokes arrays `item` references
 * \param cutoffs  the group's cutoff maps averaged over each band, from average_cutoffs_over_bands()
 * \return combined detections/histograms/sigma-range/variance-stats for the plane
 */
ProcessPlaneResult process_plane(ProcessBandScratch &scratch, const PlaneConfig &config, PlaneBatchItem &item,
                                 const PlaneBatchGroup &group, const BandCutoffPlanes &cutoffs);

/**
 * \brief process_plane() for a single plane: averages the group's cutoff maps over the bands first.
 *
 * \param scratch  [in,out] per-thread buffers reused across calls
 * \param config   run-level configuration, including the band slices to process
 * \param item     [in,out] plane data to process
 * \param group    shared per-Stokes arrays `item` references
 * \return combined detections/histograms/sigma-range/variance-stats for the plane
 */
ProcessPlaneResult process_plane(ProcessBandScratch &scratch, const PlaneConfig &config, PlaneBatchItem &item,
                                 const PlaneBatchGroup &group);

/**
 * \brief Throws std::invalid_argument, naming the plane and the field, when a plane is inconsistent with itself, its
 *        group or the config: array shapes, band ranges, group index, beam inputs and config values.
 *
 * Both backends run it on every plane before any work, so a bad input fails the whole call up front instead of one
 * plane midway.
 *
 * \param items   the planes to check
 * \param groups  the groups the planes refer to
 * \param config  the run-level configuration
 */
void validate_plane_inputs(const std::vector<PlaneBatchItem> &items, const std::vector<PlaneBatchGroup> &groups,
                           const PlaneConfig &config);

/**
 * \brief Run process_plane() over every item in `items`, in parallel via TBB.
 *
 * Each item's group is looked up by `group_index` into `groups`. Every plane is validated first
 * (validate_plane_inputs()). If a plane throws during the run, the planes not started yet are skipped and its
 * exception is rethrown once the workers have stopped.
 *
 * \param items        planes to process; not modified, but non-const to match TBB's expected iteration interface
 * \param groups       shared per-Stokes arrays, indexed by `PlaneBatchItem::group_index`
 * \param config       run-level configuration shared by every item
 * \param num_threads  TBB arena size; `<= 0` means `tbb::task_arena::automatic`
 * \return one `ProcessPlaneResult` per item, in `items` order
 */
std::vector<ProcessPlaneResult> run_batch_core(std::vector<PlaneBatchItem> &items,
                                               const std::vector<PlaneBatchGroup> &groups, const PlaneConfig &config,
                                               int num_threads);

/**
 * \brief Replaces breifast.py:1173-1192's futures-submit-and-wait loop for one already-loaded lot.
 *
 * Thin wrapper over run_batch_core(). Caller (Python) still does the per-plane breifast.py:1192
 * `process_plane_result(*result)` unpacking, same as today.
 *
 * \param lot          planes and groups to process
 * \param config       run-level configuration
 * \param num_threads  TBB arena size; `0` (default) means automatic
 * \return one `ProcessPlaneResult` per plane, in `lot.planes` order
 */
inline std::vector<ProcessPlaneResult> run_lot_core(LotBatch &lot, const PlaneConfig &config, int num_threads = 0)
{
  return run_batch_core(lot.planes, lot.groups, config, num_threads);
}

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
 * \brief One (interval, Stokes) plane of a spectron lot: what changes from plane to plane.
 */
struct SpectronLotPlane
{
  float *cube = nullptr; ///< the slot used for detection (Q's for P), C-contiguous (ny, nx) planes
  std::ptrdiff_t cube_band_stride = 0;
  float *cube_u = nullptr; ///< U for P
  std::ptrdiff_t cube_u_band_stride = 0;

  std::vector<uint8_t> nonzero_gate; ///< nfreq
  std::vector<float> weights;        ///< nfreq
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
 * group is the SpectronPlaneInputs of its Stokes slot with the per-plane fields left empty: run_spectron_lot fills
 * `cube`, `cube_u`, `nonzero_gate`, `weights`, `bmaj`, `bmin` and `bpa` from each plane, and the two locks itself.
 */
struct SpectronLot
{
  std::vector<SpectronLotPlane> planes;
  std::vector<SpectronPlaneInputs> groups;
};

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