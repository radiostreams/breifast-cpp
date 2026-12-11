#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "gpu_band.hpp"
#include "gpu_runtime.hpp"
#include "plane_lot_dispatch.hpp"

/**
 * \file gpu_spectron_buffers.hpp
 * \brief Device copies of what the planes of a spectron lot share. Private to the GPU library.
 */
namespace breifast::gpu
{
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
  void assign(const SpectronConfig &config, const SpectronLot &lot);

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
  void ensure(const SpectronConfig &config, bool polarized, bool accumulate);

  Stream stream; ///< first: destroyed after the buffers

  // the plane
  DeviceVector<float> cube;          ///< [nfreq, n_pixels]; P after stage 1
  DeviceVector<float> cube_u;        ///< [nfreq, n_pixels], for P
  DeviceVector<float> weights;       ///< [nfreq]
  DeviceVector<int> finite_channels; ///< [nfreq] the flags of gpu_any_finite_per_channel
  DeviceVector<bool> usable;         ///< [nfreq]
  DeviceVector<double> inv_var;      ///< [n_pixels] the single-band slices' sums, zeroed per plane
  DeviceVector<double> model_excess; ///< [n_pixels]
  DeviceVector<float> sum2;          ///< [n_pixels] the plane's moments, when it does not accumulate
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
