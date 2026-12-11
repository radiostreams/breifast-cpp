#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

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
} // namespace breifast::gpu
