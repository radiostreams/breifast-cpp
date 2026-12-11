#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "gpu_kernels.hpp"
#include "gpu_runtime.hpp"

namespace breifast
{
struct PlaneBatchGroup;
struct PlaneBatchItem;
struct PlaneConfig;
struct ProcessPlaneResult; // process_plane_result.hpp includes xtensor, which nvcc cannot compile
struct SpectronConfig;
struct SpectronLot;
} // namespace breifast

/**
 * \file gpu_band.hpp
 * \brief The band level of the GPU pipeline, for gpu_plane.cpp and the tests.
 */
namespace breifast::gpu
{
/**
 * \brief The inputs every band of a plane shares, built once per plane.
 *
 * Device pointers (null for an absent optional input) and the plane-wide settings.
 */
struct GpuPlaneInput
{
  float *cube = nullptr;             ///< [n_channels, n_y, n_x]; a single-channel band writes its SNR into its channel
  const float *weights = nullptr;    ///< [n_channels]
  const float *mean_image = nullptr; ///< [n_channels, n_y, n_x]; null unless the mean is subtracted
  const float *selfnoise_offset = nullptr; ///< [n_y, n_x]
  const float *selfnoise_raw = nullptr;    ///< [n_y, n_x]
  const float *dde_noise = nullptr;        ///< [n_y, n_x]
  const float *snr_cutoff = nullptr;       ///< [n_channels, n_y, n_x], optional
  const float *flux_cutoff = nullptr;      ///< [n_channels, n_y, n_x], optional
  const float *baseline_flux = nullptr;    ///< [n_y, n_x], optional

  std::int32_t n_y = 0;
  std::int32_t n_x = 0;
  std::int32_t n_channels = 0;

  std::int32_t boxsize = 0;
  std::int32_t inner_boxsize = 0;
  std::int32_t histogram_detail = 0;
  std::int32_t max_sigma_bin = 0;

  float ddenoise_scaling_factor = 1.F;
  float reject_noise_threshold = 0.F;
  float threshold = 0.F;
  float max_to_std_ratio = 0.F;

  bool use_rms_noise_estimator = false;

  std::size_t n_pixels() const
  {
    return static_cast<std::size_t>(n_y) * static_cast<std::size_t>(n_x);
  }
};

/**
 * \brief What changes from one band of the plane to the next.
 */
struct GpuBand
{
  std::int32_t start = 0;
  std::int32_t stop = 0;
  float selfnoise_scale_factor = 1.F;
  const float *beam_kernel = nullptr; ///< device, (2 * beam_halfsize + 1)^2; null when the beam is disabled
  std::int32_t beam_halfsize = 0;
  float beam_kernel_sum = 0.F; ///< summed on the host, as the CPU does
  const bool *accept_mask = nullptr;
};

/**
 * \brief The per-island outputs of a band, declared once.
 *
 * IslandColumns<DeviceVector> on the device and IslandColumns<std::vector> on the host. tie() lists every column, for
 * the code that treats them all alike.
 */
template <template <class...> class Vector> struct IslandColumns
{
  Vector<float> peak_value;
  Vector<float> peak_local_noise;
  Vector<std::int64_t> peak_y;
  Vector<std::int64_t> peak_x;
  Vector<unsigned int> island_size;
  Vector<float> stamp_extreme;
  Vector<float> donut_std;
  Vector<float> donut_lmad;
  Vector<float> beam_chi2;
  Vector<float> flux;
  Vector<float> boost;
  Vector<float> noise_at_peak;
  Vector<float> rms_at_peak;
  Vector<float> selfnoise_at_peak;

  auto tie()
  {
    return std::tie(peak_value, peak_local_noise, peak_y, peak_x, island_size, stamp_extreme, donut_std, donut_lmad,
                    beam_chi2, flux, boost, noise_at_peak, rms_at_peak, selfnoise_at_peak);
  }
  auto tie() const
  {
    return std::tie(peak_value, peak_local_noise, peak_y, peak_x, island_size, stamp_extreme, donut_std, donut_lmad,
                    beam_chi2, flux, boost, noise_at_peak, rms_at_peak, selfnoise_at_peak);
  }
};

/**
 * \brief Device buffers of gpu_process_band, grown to what each band needs and reused from band to band.
 */
struct GpuBandWorkspace
{
  /**
   * \brief Grows the per-pixel buffers for a plane like `input`; the contents are unspecified after growing.
   *
   * \param input  the plane whose size the buffers must fit
   */
  void ensure(const GpuPlaneInput &input);

  DeviceVector<float> plane;
  DeviceVector<float> noise_map;
  DeviceVector<float> snr;
  DeviceVector<bool> mask;
  DeviceVector<double> rms_scratch; ///< gpu_rms_noise_map's scratch
  DeviceVector<float> rms_map;

  DeviceVector<IslandLabel> labels;
  LabelScratch label_scratch;
  IslandScratch island_scratch;

  DeviceVector<IslandLabel> label_count{1};

  MedianScratch median_scratch;
};

/**
 * \brief Device outputs of gpu_process_band, grown as needed and reused from band to band.
 *
 * The counts say how much of each buffer is valid.
 */
struct GpuBandResult
{
  /**
   * \brief Grows every buffer for `n_islands` islands and `histogram_bins` bins, and sets histogram_bins.
   *
   * The contents are unspecified after growing.
   *
   * \param n_islands       number of islands the island columns must hold
   * \param histogram_bins  number of bins each histogram must hold
   */
  void ensure(std::size_t n_islands, std::size_t histogram_bins);

  IslandLabel label_count = 0;    ///< valid entries of every island column
  std::size_t histogram_bins = 0; ///< valid entries of every histogram

  IslandColumns<DeviceVector> islands;

  DeviceVector<unsigned long long> histogram0;
  DeviceVector<unsigned long long> histogram1;
  DeviceVector<unsigned long long> histogram2;

  DeviceVector<float> min_sigma{1};
  DeviceVector<float> max_sigma{1};
  DeviceVector<float> median_noise{1};
  DeviceVector<float> rms_floor{1};
  DeviceVector<float> global_mad{1};
};

/**
 * \brief Runs one band on `stream` and leaves its outputs in `result`.
 *
 * Grows `workspace` and `result` to what the band needs.
 *
 * \param plane      the inputs shared by the bands of the plane
 * \param band       what is specific to this band
 * \param workspace  [in,out] scratch buffers, reused from band to band
 * \param result     [out] the band's outputs
 * \param stream     the stream the band runs on
 */
void gpu_process_band(const GpuPlaneInput &plane, const GpuBand &band, GpuBandWorkspace &workspace,
                      GpuBandResult &result, cudaStream_t stream);

/**
 * \brief Host copy of a GpuBandResult: every island column holds label_count entries.
 */
struct GpuBandHostResult
{
  std::size_t label_count = 0;

  IslandColumns<std::vector> islands;

  std::vector<unsigned long long> histogram0;
  std::vector<unsigned long long> histogram1;
  std::vector<unsigned long long> histogram2;

  float min_sigma = 0.F;
  float max_sigma = 0.F;
  float median_noise = 0.F;
  float rms_floor = 0.F;
  float global_mad = 0.F;
};

/**
 * \brief Copies the band outputs of `source` into `destination` and waits for `stream`.
 *
 * \param source       the device outputs of the band
 * \param destination  [out] the host copy
 * \param stream       the stream the band ran on
 */
void copy_band_result(const GpuBandResult &source, GpuBandHostResult &destination, cudaStream_t stream);

struct GpuBandLabels
{
  std::string stokes_label;
  std::string band_label;
};

/**
 * \brief Adds one processed band to `result` as the CPU process_band does.
 *
 * Its histograms replace the previous band's, its median noise is appended, its sigma range merged, and its islands
 * appended as detections. Called in CPU band order.
 *
 * \param band                    the band's host outputs
 * \param labels                  the stokes and band labels of the detections
 * \param max_to_std_ratio        the plane's max_to_std_ratio setting
 * \param use_rms_noise_estimator whether the plane uses the RMS noise estimator
 * \param result                  [in,out] the plane's result
 */
void append_band_result(const GpuBandHostResult &band, const GpuBandLabels &labels, float max_to_std_ratio,
                        bool use_rms_noise_estimator, breifast::ProcessPlaneResult &result);

/**
 * \brief Device copy of one PlaneBatchGroup. An array the group does not have stays empty.
 */
struct GpuGroupInputs
{
  DeviceVector<bool> accept_mask;
  DeviceVector<float> mean_image;
  DeviceVector<float> selfnoise_offset;
  DeviceVector<float> selfnoise_raw;
  DeviceVector<float> dde_noise;
  DeviceVector<float> snr_cutoff;
  DeviceVector<float> flux_cutoff;
  DeviceVector<bool> band_masks;
  std::vector<int> band_accepted;
};

/**
 * \brief What the planes of one call share on the device: every group's arrays and the baseline flux.
 *
 * Kept from call to call and grown as needed.
 */
struct GpuSharedInputs
{
  /**
   * \brief Replaces the contents with `batch_groups` and the config's baseline flux, and waits for the copies.
   *
   * The mean image is copied only when the config subtracts it. An input that is absent ends up empty, never left over
   * from before.
   *
   * \param batch_groups  the groups of the call
   * \param config        the configuration of the call
   */
  void assign(std::span<const breifast::PlaneBatchGroup> batch_groups, const breifast::PlaneConfig &config);

  std::vector<GpuGroupInputs> groups; ///< indexed like batch_groups
  DeviceVector<float> baseline_flux;
  DeviceVector<int> band_any;
};

/**
 * \brief Device copies of a plane's own inputs, grown to the largest plane and reused.
 */
struct GpuPlaneBuffers
{
  DeviceVector<float> cube;
  DeviceVector<float> weights;
  DeviceVector<bool> nonzero_channels;
  DeviceVector<float> beam_kernel; ///< the current band's
};

/**
 * \brief Everything one plane in flight needs on the GPU, reused from plane to plane.
 *
 * The input buffers, the band workspace and outputs, the host staging, and the stream they all run on.
 */
struct GpuSlot
{
  Stream stream; ///< first: destroyed after the buffers
  GpuPlaneBuffers inputs;
  GpuBandWorkspace workspace;
  GpuBandResult result;
  GpuBandHostResult host;
  /**
   * \brief Spectral variance moments of the plane, per pixel.
   */
  DeviceVector<float> sum_pow2;
  DeviceVector<float> sum_pow3;
  DeviceVector<float> sum_pow4;

  GpuSlot() = default;
  GpuSlot(const GpuSlot &) = delete;
  GpuSlot(GpuSlot &&) = default;
  GpuSlot &&operator=(const GpuSlot &) = delete;
  GpuSlot &operator=(GpuSlot &&) = default;
};

/**
 * \brief Device bytes a GpuSlot holds once it has run `item`: the cube and the other per-plane buffers.
 *
 * Leaves out what depends on the island count, the beam kernel and CUB's scratch, small next to the per-pixel buffers.
 *
 * \param item    the plane
 * \param config  the plane's configuration
 * \return the number of bytes
 */
std::size_t gpu_slot_bytes(const breifast::PlaneBatchItem &item, const breifast::PlaneConfig &config);

/**
 * \brief Device copy of a BandArray: `band_stride` is the number of pixels, 0 for a broadcast band axis.
 */
template <typename T> struct DeviceBandArray
{
  DeviceVector<T> data; ///< empty when the input is absent
  std::size_t band_stride = 0;
  const T *plane(std::int32_t band) const
  {
    return data.data() == nullptr ? nullptr : data.data() + static_cast<std::size_t>(band) * band_stride;
  }
};

/**
 * \brief One group of the lot on the device: its inputs, and pointers to its accumulators.
 */
struct GpuSpectronGroup
{
  DeviceBandArray<bool> accept_mask;
  DeviceBandArray<float> mean_image; ///< empty unless the config subtracts it
  DeviceBandArray<float> snr_cutoff;
  DeviceBandArray<float> flux_cutoff;
  DeviceBandArray<float> nm_noise_band;
  DeviceVector<float> selfnoise_offset;
  DeviceVector<float> dde_noise;
  DeviceVector<float> nm_noise;
  DeviceVector<float> noise_scale_sqrt;
  DeviceVector<float> selfnoise;
  DeviceVector<float> baseline_flux;

  // pointers into GpuSpectronShared's copies, null when the group has none
  double *pb_ivar = nullptr; ///< (nfreq, ny, nx)
  double *spvar_sum = nullptr;
  double *spskew_sum = nullptr;
  double *spkurt_sum = nullptr;
  double *spinvvar_sum = nullptr;
  double *spmodel_sum = nullptr;
  std::int64_t *spvar_counts = nullptr;
  double *spvar_max = nullptr;  ///< (nslots, ny, nx)
  double *spkurt_max = nullptr; ///< (nslots, ny, nx)
  std::int32_t n_slots = 0;
  double *pb_var_sum = nullptr; ///< (nfreq, ny, nx)
};

/**
 * \brief What the planes of a lot share on the device: the groups, the dipole sources and the accumulators.
 *
 * Each distinct host accumulator has one device copy, so that groups given the same array (the maxima) add into the
 * same buffer. pb_var_counts stays on the host.
 */
struct GpuSpectronShared
{
  /**
   * \brief Replaces the contents with the lot's groups and accumulators and the config's dipole sources, and waits for
   * the copies.
   *
   * \param config  the run's settings
   * \param lot     the lot
   */
  void assign(const breifast::SpectronConfig &config, const breifast::SpectronLot &lot);

  /**
   * \brief Copies every accumulator back into its host array, and waits for the copies.
   */
  void copy_back();

  std::vector<GpuSpectronGroup> groups; ///< indexed like lot.groups
  DeviceVector<double> dip_x;
  DeviceVector<double> dip_y;
  DeviceVector<double> dip_flux;
  std::map<double *, DeviceVector<double>> accumulators;       ///< by host pointer
  std::map<std::int64_t *, DeviceVector<std::int64_t>> counts; ///< by host pointer
};

/**
 * \brief The per-island columns spectron adds to IslandColumns, grown to the largest island count and reused.
 */
struct GpuSpectronIslands
{
  /**
   * \brief Grows every column for `n_islands` islands; the contents are unspecified after growing.
   *
   * \param n_islands  number of islands the columns must hold
   */
  void ensure(std::size_t n_islands);

  DeviceVector<std::int32_t> y_begin; ///< the bounding boxes of gpu_label_stats
  DeviceVector<std::int32_t> y_end;
  DeviceVector<std::int32_t> x_begin;
  DeviceVector<std::int32_t> x_end;
  DeviceVector<double> isolation; ///< gpu_stamp_psf_shape
  DeviceVector<double> isolation_without_others;
  DeviceVector<double> core_correlation;
  DeviceVector<double> source_flux; ///< gpu_island_dipole
  DeviceVector<double> mirror_ratio;
  DeviceVector<double> separation;
  DeviceVector<float> extended_box; ///< snr_extended_box of each island, from the host, for gpu_fill_islands
  DeviceVector<bool> kept;          ///< the host's keep flags, for gpu_fill_islands
};

/**
 * \brief Everything one spectron plane in flight needs on the GPU, reused from plane to plane.
 *
 * The plane's cube and per-channel flags, its inverse-variance sums and moments, the slice buffers, the band workspace
 * and outputs of the process_lot path, and the stream they all run on. The beam kernel and the PSF geometry are
 * assigned per slice.
 */
struct GpuSpectronSlot
{
  /**
   * \brief Grows the per-pixel and per-channel buffers for a plane of the run; the contents are unspecified after
   * growing.
   *
   * \param config      the run's settings
   * \param polarized   whether the plane has a U cube (Stokes P)
   * \param accumulate  whether the plane adds into the run's accumulators; otherwise its moments are kept
   */
  void ensure(const breifast::SpectronConfig &config, bool polarized, bool accumulate);

  Stream stream; ///< first: destroyed after the buffers

  // the plane
  DeviceVector<float> cube;           ///< [nfreq, n_pixels]; P after stage 1
  DeviceVector<float> cube_u;         ///< [nfreq, n_pixels], for P
  DeviceVector<float> weights;        ///< [nfreq]
  DeviceVector<int> any_finite_flags; ///< [nfreq] nonzero for a channel with a finite pixel
  DeviceVector<bool> usable;          ///< [nfreq]
  DeviceVector<double> inv_var;       ///< [n_pixels] the single-band slices' sums, zeroed per plane
  DeviceVector<double> model_excess;  ///< [n_pixels]
  DeviceVector<float> sum2;           ///< [n_pixels] the plane's moments, when it does not accumulate
  DeviceVector<float> sum3;
  DeviceVector<float> sum4;
  DeviceVector<float> band_squares; ///< [nfreq, n_pixels], when it does not accumulate

  // the slice
  DeviceVector<bool> accept_mask;         ///< [n_pixels] OR of the usable channels' accept masks
  DeviceVector<int> accept_any{1};        ///< whether a pixel of accept_mask is set
  DeviceVector<int> image_any_nonzero{1}; ///< whether a pixel of the slice image is nonzero
  DeviceVector<double> band_coefficients; ///< [nfreq] of GpuNoiseTerms
  DeviceVector<float> beam_kernel;
  DeviceVector<std::uint8_t> psf_region;
  DeviceVector<double> psf_core_template;
  GpuBandWorkspace workspace;
  GpuBandResult result;
  GpuSpectronIslands islands;

  GpuSpectronSlot() = default;
  GpuSpectronSlot(const GpuSpectronSlot &) = delete;
  GpuSpectronSlot(GpuSpectronSlot &&) = default;
  GpuSpectronSlot &operator=(const GpuSpectronSlot &) = delete;
  GpuSpectronSlot &operator=(GpuSpectronSlot &&) = default;
};
} // namespace breifast::gpu
