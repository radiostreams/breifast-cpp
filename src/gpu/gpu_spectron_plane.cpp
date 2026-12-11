#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <stdexcept>
#include <vector>

#include "common/check.hpp"
#include "gpu_spectron.hpp"
#include "gpu_spectron_buffers.hpp"

namespace breifast::gpu
{
namespace
{
/**
 * \brief Copies a host BandArray into `device`, one plane per band, or a single plane for a broadcast band axis.
 *
 * \param device    [out] the device copy; emptied when `host` is absent
 * \param host      the host array
 * \param n_bands   number of bands
 * \param n_pixels  number of pixels of a plane
 */
template <typename T, typename HostT>
void upload_bands(DeviceBandArray<T> &device, const BandArray<HostT> &host, std::int32_t n_bands, std::size_t n_pixels)
{
  static_assert(sizeof(T) == sizeof(HostT));
  if (!host)
  {
    device = DeviceBandArray<T>{};
    return;
  }
  const std::size_t n_copied = host.band_stride == 0 ? 1 : static_cast<std::size_t>(n_bands);
  device.band_stride = host.band_stride == 0 ? 0 : n_pixels;
  device.data.ensure(n_copied * n_pixels);
  const std::size_t host_pitch = host.band_stride == 0 ? n_pixels : static_cast<std::size_t>(host.band_stride);
  CHECK_GPU(cudaMemcpy2DAsync(device.data.data(), n_pixels * sizeof(T), host.data, host_pitch * sizeof(HostT),
                              n_pixels * sizeof(T), n_copied, cudaMemcpyHostToDevice, Stream::local_stream()));
}

/**
 * \brief Copies a host image into `device`, or empties it when `host` is null.
 *
 * \param device    [out] the device copy
 * \param host      the host image, or null
 * \param n_pixels  number of pixels
 */
void upload_plane(DeviceVector<float> &device, const float *host, std::size_t n_pixels)
{
  if (host == nullptr)
  {
    device = DeviceVector<float>{};
    return;
  }
  device.assign(host, n_pixels);
}

/**
 * \brief The device copy of the host accumulator `host`, made on its first use.
 *
 * \param copies  [in,out] the device copies, by host pointer
 * \param host    the host accumulator, or null
 * \param n       its number of elements
 * \return the device copy, or null when `host` is null
 */
template <typename T> T *device_copy(std::map<T *, DeviceVector<T>> &copies, T *host, std::size_t n)
{
  if (host == nullptr)
  {
    return nullptr;
  }
  const auto [entry, added] = copies.try_emplace(host);
  if (added)
  {
    entry->second.assign(host, n);
  }
  BREIFAST_CHECK(entry->second.size() == n, "groups that share an accumulator give it the same size");
  return entry->second.data();
}

/**
 * \brief Copies every device copy back into its host array.
 *
 * \param copies  the device copies, by host pointer
 */
template <typename T> void download(const std::map<T *, DeviceVector<T>> &copies)
{
  for (const auto &[host, device] : copies)
  {
    CHECK_GPU(cudaMemcpyAsync(host, device.data(), device.size() * sizeof(T), cudaMemcpyDeviceToHost,
                              Stream::local_stream()));
  }
}
} // namespace

void GpuSpectronShared::assign(const SpectronConfig &config, const SpectronLot &lot)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  const std::size_t n_band_pixels = static_cast<std::size_t>(config.nfreq) * n_pixels;
  groups.clear();
  groups.resize(lot.groups.size());
  accumulators.clear();
  counts.clear();
  for (std::size_t i = 0; i < lot.groups.size(); ++i)
  {
    const SpectronPlaneInputs &host = lot.groups[i];
    GpuSpectronGroup &device = groups[i];
    upload_bands(device.accept_mask, host.accept_mask, config.nfreq, n_pixels);
    upload_bands(device.mean_image, config.subtract_mean ? host.mean_image : BandArray<float>{}, config.nfreq,
                 n_pixels);
    upload_bands(device.snr_cutoff, host.snr_cutoff, config.nfreq, n_pixels);
    upload_bands(device.flux_cutoff, host.flux_cutoff, config.nfreq, n_pixels);
    upload_bands(device.nm_noise_band, host.nm_noise_band, config.nfreq, n_pixels);
    upload_plane(device.selfnoise_offset, host.selfnoise_offset, n_pixels);
    upload_plane(device.dde_noise, host.dde_noise, n_pixels);
    upload_plane(device.nm_noise, host.nm_noise, n_pixels);
    upload_plane(device.noise_scale_sqrt, host.noise_scale_sqrt, n_pixels);
    upload_plane(device.selfnoise, host.selfnoise, n_pixels);
    upload_plane(device.baseline_flux, host.baseline_flux, n_pixels);

    device.pb_ivar = device_copy(accumulators, host.pb_ivar, n_band_pixels);
    if (host.accumulate)
    {
      const SpectronPlaneInputs::Accumulators &sums = *host.accumulate;
      const std::size_t n_slot_pixels = static_cast<std::size_t>(sums.nslots) * n_pixels;
      device.spvar_sum = device_copy(accumulators, sums.spvar_sum, n_pixels);
      device.spskew_sum = device_copy(accumulators, sums.spskew_sum, n_pixels);
      device.spkurt_sum = device_copy(accumulators, sums.spkurt_sum, n_pixels);
      device.spinvvar_sum = device_copy(accumulators, sums.spinvvar_sum, n_pixels);
      device.spmodel_sum = device_copy(accumulators, sums.spmodel_sum, n_pixels);
      device.spvar_counts = device_copy(counts, sums.spvar_counts, n_pixels);
      device.spvar_max = device_copy(accumulators, sums.spvar_max, n_slot_pixels);
      device.spkurt_max = device_copy(accumulators, sums.spkurt_max, n_slot_pixels);
      device.n_slots = sums.nslots;
      device.pb_var_sum = device_copy(accumulators, sums.pb_var_sum, n_band_pixels);
    }
  }
  dip_x.assign(config.dip_x.data(), config.dip_x.size());
  dip_y.assign(config.dip_y.data(), config.dip_y.size());
  dip_flux.assign(config.dip_flux.data(), config.dip_flux.size());
  Stream::local_stream().synchronize();
}

void GpuSpectronShared::copy_back()
{
  download(accumulators);
  download(counts);
  Stream::local_stream().synchronize();
}

void GpuSpectronIslands::ensure(const std::size_t n_islands)
{
  y_begin.ensure(n_islands);
  y_end.ensure(n_islands);
  x_begin.ensure(n_islands);
  x_end.ensure(n_islands);
  isolation.ensure(n_islands);
  isolation_without_others.ensure(n_islands);
  core_correlation.ensure(n_islands);
  source_flux.ensure(n_islands);
  mirror_ratio.ensure(n_islands);
  separation.ensure(n_islands);
  extended_box.ensure(n_islands);
  kept.ensure(n_islands);
}

void GpuSpectronSlot::ensure(const SpectronConfig &config, const bool polarized, const bool accumulate)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  const auto n_channels = static_cast<std::size_t>(config.nfreq);
  cube.ensure(n_channels * n_pixels);
  if (polarized)
  {
    cube_u.ensure(n_channels * n_pixels);
  }
  weights.ensure(n_channels);
  finite_channels.ensure(n_channels);
  usable.ensure(n_channels);
  inv_var.ensure(n_pixels);
  model_excess.ensure(n_pixels);
  if (!accumulate)
  {
    sum2.ensure(n_pixels);
    sum3.ensure(n_pixels);
    sum4.ensure(n_pixels);
    band_squares.ensure(n_channels * n_pixels);
  }
  accept_mask.ensure(n_pixels);
  band_coefficients.ensure(n_channels);
  workspace.ensure(GpuPlaneInput{.n_y = config.ny, .n_x = config.nx, .boxsize = config.boxsize});
}

std::vector<SpectronPlaneResult> run_spectron_lot_gpu(const SpectronConfig & /*config*/, SpectronLot & /*lot*/,
                                                      std::vector<std::exception_ptr> & /*errors*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}

SpectronPlaneResult run_spectron_plane_gpu(const SpectronConfig & /*config*/, SpectronPlaneInputs & /*in*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}
} // namespace breifast::gpu
