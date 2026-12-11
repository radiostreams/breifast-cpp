#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>

#include "common/check.hpp"
#include "cpu/channel_reductions.hpp"
#include "gpu_band.hpp"
#include "gpu_kernels.hpp"
#include "gpu_plane.hpp"

namespace breifast::gpu
{
void append_band_result(const GpuBandHostResult &band, const GpuBandLabels &labels, float max_to_std_ratio,
                        bool use_rms_noise_estimator, breifast::ProcessPlaneResult &result)
{
  const NvtxRange range{"append detections"};
  BREIFAST_CHECK(max_to_std_ratio >= 0.F, "the max to std ratio is not negative");

  const std::array<const std::vector<unsigned long long> *, 3> histograms{&band.histogram0, &band.histogram1,
                                                                          &band.histogram2};
  for (size_t i = 0; i < result.histograms.size(); ++i)
  {
    result.histograms[i].resize(histograms[i]->size());
    std::transform(histograms[i]->begin(), histograms[i]->end(), result.histograms[i].begin(),
                   [](const unsigned long long value) { return static_cast<std::int64_t>(value); });
  }
  result.median_noises.push_back(band.median_noise);
  if (band.min_sigma < std::numeric_limits<float>::infinity())
  {
    result.min_sigma = result.min_sigma ? std::min(*result.min_sigma, band.min_sigma) : band.min_sigma;
    result.max_sigma = result.max_sigma ? std::max(*result.max_sigma, band.max_sigma) : band.max_sigma;
  }

  const size_t count = band.label_count;
  const auto &islands = band.islands;
  BREIFAST_CHECK(
      std::apply([count](const auto &...column) { return ((column.size() >= count) && ...); }, islands.tie()),
      "every island column holds the island count");

  auto &detections = result.detections;
  detections.reserve(detections.size() + count);
  for (size_t j = 0; j < count; ++j)
  {
    const float flux = islands.flux[j];
    const float rms = islands.donut_std[j];
    const float lmad = islands.donut_lmad[j];
    const float adjacent_noise = islands.stamp_extreme[j] / max_to_std_ratio;
    const float noisemap0_at_peak =
        use_rms_noise_estimator ? std::max(islands.rms_at_peak[j], band.rms_floor) : band.global_mad;

    detections.add(islands.peak_y[j], islands.peak_x[j], static_cast<std::int64_t>(islands.island_size[j]),
                   labels.stokes_label, labels.band_label, flux, islands.peak_local_noise[j],
                   islands.peak_local_noise[j] / band.median_noise, islands.peak_value[j],
                   rms != 0.F ? flux / rms : 0.F, adjacent_noise != 0.F ? flux / adjacent_noise : 0.F,
                   lmad != 0.F ? flux / lmad : 0.F, flux / band.global_mad, islands.selfnoise_at_peak[j],
                   islands.noise_at_peak[j] / noisemap0_at_peak, islands.beam_chi2[j], islands.boost[j]);
  }
}

namespace
{
/**
 * \brief Sum of a (2 * halfsize + 1)^2 beam kernel.
 *
 * Computed with the same xtensor expression as the CPU stamp_beam_chi2, so that both backends divide by the same float.
 *
 * \param kernel    host array of (2 * halfsize + 1)^2 floats
 * \param halfsize  half side of the kernel
 * \return the sum of the kernel
 */
float beam_kernel_sum(const float *kernel, std::int32_t halfsize)
{
  const auto side = static_cast<std::size_t>(2 * halfsize + 1);
  return xt::sum(xt::adapt(kernel, side * side, xt::no_ownership(), std::array<std::size_t, 2>{side, side}))();
}

/**
 * \brief Copies `array` into `buffer`, growing it if needed, and returns the device pointer.
 *
 * \param buffer  [in,out] the device buffer to fill
 * \param array   the host array to copy
 * \return the device pointer of `buffer`
 */
template <typename T, typename Array> T *upload(DeviceVector<T> &buffer, const Array &array)
{
  buffer.assign(array.data(), array.size());
  return buffer.data();
}

/**
 * \brief Same for an optional input: null when it is absent.
 *
 * \param buffer  [in,out] the device buffer to fill
 * \param array   the host array to copy, when there is one
 * \return the device pointer of `buffer`, or null when `array` is absent
 */
template <typename T, typename Array> T *upload(DeviceVector<T> &buffer, const std::optional<Array> &array)
{
  return array ? upload(buffer, *array) : nullptr;
}

/**
 * \brief `upload`, but an absent optional input empties the buffer.
 *
 * Its data() is then null, so that a buffer kept from an earlier call never passes for this call's input.
 *
 * \param buffer  [in,out] the device buffer to fill
 * \param array   the host array to copy
 */
template <typename T, typename Array> void set_input(DeviceVector<T> &buffer, const Array &array)
{
  upload(buffer, array);
}

template <typename T, typename Array> void set_input(DeviceVector<T> &buffer, const std::optional<Array> &array)
{
  if (array)
  {
    set_input(buffer, *array);
  }
  else
  {
    buffer = DeviceVector<T>{};
  }
}

/**
 * \brief Spectral variance moments of the slot's cube, after the bands.
 *
 * As the CPU compute_spectral_variance_stats computes them: copied from the slot's buffers straight into the result.
 *
 * \param slot   [in,out] the slot whose cube and buffers are used
 * \param plane  the plane's device inputs
 * \param item   the plane being processed
 * \return the sums of the second, third and fourth powers, and the nonzero channels mask
 */
SpectralVarianceStats spectral_variance_stats(GpuSlot &slot, const GpuPlaneInput &plane, const PlaneBatchItem &item)
{
  const std::size_t n_pixels = plane.n_pixels();
  const bool *const nonzero_channels = upload(slot.inputs.nonzero_channels, item.nonzero_channels);
  slot.sum_pow2.ensure(n_pixels);
  slot.sum_pow3.ensure(n_pixels);
  slot.sum_pow4.ensure(n_pixels);
  gpu_spectral_variance_moments(plane.cube, nonzero_channels, slot.sum_pow2, slot.sum_pow3, slot.sum_pow4, n_pixels,
                                plane.n_channels, nullptr, nullptr, Stream::local_stream());

  SpectralVarianceStats stats;
  for (auto [host, device] : {std::pair{&stats.sum_pow2, &slot.sum_pow2}, std::pair{&stats.sum_pow3, &slot.sum_pow3},
                              std::pair{&stats.sum_pow4, &slot.sum_pow4}})
  {
    host->resize({static_cast<std::size_t>(plane.n_y), static_cast<std::size_t>(plane.n_x)});
    CHECK_GPU(cudaMemcpyAsync(host->data(), device->data(), n_pixels * sizeof(float), cudaMemcpyDeviceToHost,
                              Stream::local_stream()));
  }
  Stream::local_stream().synchronize();
  stats.nonzero_channels_mask = item.nonzero_channels;
  return stats;
}
} // namespace

void GpuSharedInputs::assign(std::span<const PlaneBatchGroup> batch_groups, const PlaneConfig &config)
{
  const NvtxRange range{"upload groups"};
  groups.resize(batch_groups.size());

  const std::size_t n_bands = config.band_slices.size();
  band_any.ensure(groups.size() * n_bands);
  CHECK_GPU(cudaMemsetAsync(band_any.data(), 0, groups.size() * n_bands * sizeof(int), Stream::local_stream()));
  for (std::size_t i = 0; i < batch_groups.size(); ++i)
  {
    const auto &host = batch_groups[i];
    auto &device = groups[i];
    if (config.subtract_mean)
    {
      set_input(device.mean_image, host.mean_image);
    }
    else
    {
      device.mean_image = DeviceVector<float>{};
    }
    set_input(device.selfnoise_offset, host.selfnoise_offset);
    set_input(device.selfnoise_raw, host.selfnoise_raw);
    set_input(device.dde_noise, host.dde_noise);
    set_input(device.snr_cutoff, host.snr_cutoff);
    set_input(device.flux_cutoff, host.flux_cutoff);
    set_input(device.accept_mask, host.accept_mask);
    const std::size_t n_pixels = host.accept_mask.shape(1) * host.accept_mask.shape(2);
    device.band_masks.ensure(n_bands * n_pixels);
    for (std::size_t b = 0; b < n_bands; ++b)
    {
      const auto &slice = config.band_slices[b];
      gpu_mask_or(device.accept_mask.data(), n_pixels, n_pixels, slice.start, slice.stop,
                  device.band_masks.data() + b * n_pixels, band_any.data() + i * n_bands + b, nullptr,
                  Stream::local_stream());
    }
  }
  set_input(baseline_flux, config.baseline_flux);
  std::vector<int> any(groups.size() * n_bands);
  CHECK_GPU(cudaMemcpyAsync(any.data(), band_any.data(), any.size() * sizeof(int), cudaMemcpyDeviceToHost,
                            Stream::local_stream()));
  Stream::local_stream().synchronize();
  for (std::size_t i = 0; i < groups.size(); ++i)
  {
    groups[i].band_accepted.assign(any.begin() + i * n_bands, any.begin() + (i + 1) * n_bands);
  }
}

std::size_t gpu_slot_bytes(const PlaneBatchItem &item, const PlaneConfig &config)
{
  const std::size_t n_channels = item.stokes_cube.shape(0);
  const std::size_t n_pixels = item.stokes_cube.shape(1) * item.stokes_cube.shape(2);
  // GpuPlaneBuffers: the cube, the weights and the nonzero channels
  const std::size_t inputs = n_channels * (n_pixels * sizeof(float) + sizeof(float) + sizeof(bool));
  // GpuBandWorkspace's plane, noise_map, snr and rms_map, and the slot's three moments
  const std::size_t float_maps = 7 * n_pixels * sizeof(float);
  // the labels and LabelScratch's root ranks
  const std::size_t label_maps = 2 * n_pixels * sizeof(IslandLabel);
  const std::size_t mask = n_pixels * sizeof(bool);
  const std::size_t rms_scratch =
      gpu_rms_noise_map_scratch_size(static_cast<std::int32_t>(item.stokes_cube.shape(1)),
                                     static_cast<std::int32_t>(item.stokes_cube.shape(2)), config.boxsize) *
      sizeof(double);
  // GpuBandResult's three histograms
  const std::size_t histograms = 3 * 2 * static_cast<std::size_t>(config.max_sigma_bin) * sizeof(unsigned long long);
  return inputs + float_maps + label_maps + mask + rms_scratch + histograms;
}

ProcessPlaneResult gpu_process_plane(GpuSlot &slot, const GpuSharedInputs &shared, const PlaneBatchItem &item,
                                     const PlaneConfig &config)
{
  const NvtxRange range{"plane"};
  const auto n_channels = static_cast<std::int32_t>(item.stokes_cube.shape(0));
  const auto n_y = static_cast<std::int32_t>(item.stokes_cube.shape(1));
  const auto n_x = static_cast<std::int32_t>(item.stokes_cube.shape(2));

  auto &inputs = slot.inputs;
  const auto &group_inputs = shared.groups[item.group_index];
  const GpuPlaneInput plane = [&]
  {
    const NvtxRange upload_range{"upload"};
    return GpuPlaneInput{
        .cube = upload(inputs.cube, item.stokes_cube),
        .weights = upload(inputs.weights, item.weights),
        .mean_image = group_inputs.mean_image.data(),
        .selfnoise_offset = group_inputs.selfnoise_offset.data(),
        .selfnoise_raw = group_inputs.selfnoise_raw.data(),
        .dde_noise = group_inputs.dde_noise.data(),
        .snr_cutoff = group_inputs.snr_cutoff.data(),
        .flux_cutoff = group_inputs.flux_cutoff.data(),
        .baseline_flux = shared.baseline_flux.data(),
        .n_y = n_y,
        .n_x = n_x,
        .n_channels = n_channels,
        .boxsize = config.boxsize,
        .inner_boxsize = config.inner_boxsize,
        .histogram_detail = config.histogram_detail,
        .max_sigma_bin = config.max_sigma_bin,
        .ddenoise_scaling_factor = config.ddenoise_scaling_factor,
        .reject_noise_threshold = config.reject_noise_threshold,
        .threshold = config.threshold,
        .max_to_std_ratio = config.max_to_std_ratio_value(),
        .use_rms_noise_estimator = config.use_rms_noise_estimator,
    };
  }();

  ProcessPlaneResult result;
  // Same order as the CPU process_plane: the last band first.
  const bool *const nonzero = item.nonzero_channels.data();
  for (auto slice = config.band_slices.rbegin(); slice != config.band_slices.rend(); ++slice)
  {
    const auto i_band = static_cast<std::size_t>(config.band_slices.rend() - slice - 1);
    if (group_inputs.band_accepted[i_band] == 0 ||
        std::none_of(nonzero + slice->start, nonzero + slice->stop, std::identity{}))
    {
      continue;
    }
    const std::string band_name = "band " + slice->label;
    const NvtxRange band_range{band_name};
    const auto beam = beam_kernel_for_band(item, *slice, config);
    const auto beam_halfsize = beam.halfsize;
    const GpuBand band{
        .start = slice->start,
        .stop = slice->stop,
        .selfnoise_scale_factor = slice->selfnoise_scale_factor,
        .beam_kernel = upload(inputs.beam_kernel, beam.kernel),
        .beam_halfsize = beam_halfsize,
        .beam_kernel_sum = beam.kernel ? beam_kernel_sum(beam.kernel->data(), beam_halfsize) : 0.F,
        .accept_mask = group_inputs.band_masks.data() + i_band * plane.n_pixels(),
    };
    gpu_process_band(plane, band, slot.workspace, slot.result, Stream::local_stream());
    copy_band_result(slot.result, slot.host, Stream::local_stream());
    append_band_result(slot.host, {item.stokes_label, slice->label}, plane.max_to_std_ratio,
                       config.use_rms_noise_estimator, result);
  }

  // After the bands, as on the CPU: the single-channel bands have written their SNR into the cube.
  if (n_channels > 1)
  {
    const NvtxRange variance_range{"variance"};
    result.variance_stats = spectral_variance_stats(slot, plane, item);
  }
  return result;
}

ProcessPlaneResult gpu_process_plane(const PlaneBatchItem &item, const PlaneBatchGroup &group,
                                     const PlaneConfig &config)
{
  GpuSlot slot;
  GpuSharedInputs shared;
  shared.assign(std::span{&group, 1}, config);
  PlaneBatchItem single_group_item = item; // copies the cube: a convenience for small planes, not for the batch path
  single_group_item.group_index = 0;
  return gpu_process_plane(slot, shared, single_group_item, config);
}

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
  any_finite_flags.ensure(n_channels);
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

namespace
{
/**
 * \brief What the slices of a plane leave for the rest of the plane.
 */
struct GpuSpectronPlaneState
{
  std::vector<bool> modified_channels;   ///< [nfreq] the cube channels a slice wrote (mean subtraction, SNR)
  bool inv_var_added = false;            ///< a single-band slice added into slot.inv_var and slot.model_excess
  std::vector<double> band_coefficients; ///< a slice's band-model coefficients, kept until the copy to the device ends
};

/**
 * \brief The base noise and the median of a slice's noise map, read back from slot.result: the CPU SpectronNoise.
 */
struct GpuSpectronNoise
{
  float global_mad = 0.F; ///< 1.4826 * nanmedian(|plane|)
  float rms_floor = 0.F;  ///< median of the rms map; 0 in the MAD mode
  float median = 0.F;     ///< nanmedian of the noise map
};

/**
 * \brief Resizes `host` to `n` elements and enqueues their copy from `device` on the local stream.
 */
template <typename T> void download_into(std::vector<T> &host, const DeviceVector<T> &device, std::size_t n)
{
  host.resize(n);
  CHECK_GPU(cudaMemcpyAsync(host.data(), device.data(), n * sizeof(T), cudaMemcpyDeviceToHost, Stream::local_stream()));
}

/**
 * \brief Step a: the slice's image into slot.workspace.plane, its accept mask into slot.accept_mask: the CPU
 *        slice_image.
 *
 * \param slot    the plane's buffers and stream
 * \param group   the plane's group on the device
 * \param config  the run's settings
 * \param slice   the band slice
 * \param sumww   sum of the weights of the slice's usable channels
 * \param state   [in,out] a single-band slice's channel is marked modified with subtract_mean
 * \return false when the slice is skipped
 */
bool gpu_spectron_slice_image(GpuSpectronSlot &slot, const GpuSpectronGroup &group, const SpectronConfig &config,
                              const SpectronConfig::Slice &slice, float sumww, GpuSpectronPlaneState &state)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  GpuBandWorkspace &workspace = slot.workspace;
  gpu_slice_image(slot.cube.data(), n_pixels, slot.weights.data(), slot.usable.data(), n_pixels, slice.start,
                  slice.stop, 1.F / sumww, workspace.plane.data(), slot.image_any_nonzero.data(),
                  Stream::local_stream());
  gpu_mask_or(group.accept_mask.data.data(), group.accept_mask.band_stride, n_pixels, slice.start, slice.stop,
              slot.accept_mask.data(), slot.accept_any.data(), slot.usable.data(), Stream::local_stream());
  std::array<int, 2> flags{};
  CHECK_GPU(
      cudaMemcpyAsync(&flags[0], slot.accept_any.data(), sizeof(int), cudaMemcpyDeviceToHost, Stream::local_stream()));
  CHECK_GPU(cudaMemcpyAsync(&flags[1], slot.image_any_nonzero.data(), sizeof(int), cudaMemcpyDeviceToHost,
                            Stream::local_stream()));
  Stream::local_stream().synchronize();
  if (flags[0] == 0 || flags[1] == 0)
  {
    return false;
  }
  if (config.subtract_mean)
  {
    gpu_subtract_band_mean(group.mean_image.data.data(), group.mean_image.band_stride, slot.usable.data(), n_pixels,
                           slice.start, slice.stop, workspace.plane.data(), Stream::local_stream());
    if (slice.stop - slice.start == 1)
    {
      // in procres the single-band slice's image is the cube's channel
      const auto channel = static_cast<std::size_t>(slice.start);
      CHECK_GPU(cudaMemcpyAsync(slot.cube.data() + channel * n_pixels, workspace.plane.data(), n_pixels * sizeof(float),
                                cudaMemcpyDeviceToDevice, Stream::local_stream()));
      state.modified_channels[channel] = true;
    }
  }
  return true;
}

/**
 * \brief Step b: the noise map of the slice into slot.workspace.noise_map, the global MAD, rms floor and noise median
 *        into slot.result: the CPU spectron_noise_stage. Enqueued only; step c reads the values back.
 *
 * \param slot         the plane's buffers and stream
 * \param group        the plane's group on the device
 * \param config       the run's settings
 * \param in           the plane's host inputs (chanwidth, weights)
 * \param slice        the band slice
 * \param usable       [nfreq] host copy of the usable flags
 * \param add_inv_var  whether the slice adds into slot.inv_var, model_excess and group.pb_ivar
 * \param state        [in,out] holds the host copy of the band-model coefficients
 */
void gpu_spectron_noise_stage(GpuSpectronSlot &slot, const GpuSpectronGroup &group, const SpectronConfig &config,
                              const SpectronPlaneInputs &in, const SpectronConfig::Slice &slice,
                              std::span<const bool> usable, bool add_inv_var, GpuSpectronPlaneState &state)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  GpuBandWorkspace &workspace = slot.workspace;
  GpuBandResult &result = slot.result;
  gpu_nanmedian_abs(workspace.plane.data(), n_pixels, result.global_mad.data(), 1.4826F, workspace.median_scratch,
                    Stream::local_stream());
  const bool rms_estimator = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  if (rms_estimator)
  {
    gpu_rms_noise_map(workspace.plane.data(), config.ny, config.nx, config.boxsize, workspace.rms_scratch.data(),
                      workspace.rms_map.data(), result.rms_floor.data(), workspace.median_scratch,
                      Stream::local_stream());
  }

  const float bandwidth = plane_lot::detail::usable_band_sum(in.chanwidth, usable, slice.start, slice.stop);
  GpuNoiseTerms terms{
      .selfnoise_offset = group.selfnoise_offset.data(),
      .selfnoise_scale = config.selfnoise_bandwidth_scaling ? config.full_bandwidth / bandwidth : 1.F,
      .dde_noise = group.dde_noise.data(),
      .dde_scale = static_cast<float>(config.ddenoise_scaling_factor),
      .scale = group.noise_scale_sqrt.data(),
      .noise_floor_excess = config.noise_floor_excess,
  };
  if (in.nm_noise_band)
  {
    const std::int32_t n_bands = slice.stop - slice.start;
    state.band_coefficients.resize(static_cast<std::size_t>(n_bands));
    plane_lot::detail::band_model_coefficients(in.weights, usable, slice.start, slice.stop, state.band_coefficients);
    slot.band_coefficients.assign(state.band_coefficients.data(), state.band_coefficients.size());
    terms.band_models = group.nm_noise_band.plane(slice.start);
    terms.band_models_stride = group.nm_noise_band.band_stride;
    terms.n_bands = n_bands;
    terms.band_coefficients = slot.band_coefficients.data();
  }
  else
  {
    terms.model = group.nm_noise.data();
  }

  GpuInverseVarianceSums sums;
  if (add_inv_var)
  {
    sums.inverse_variance = slot.inv_var.data();
    sums.model_excess = slot.model_excess.data();
    if (group.pb_ivar != nullptr)
    {
      sums.channel_ivar = group.pb_ivar + static_cast<std::size_t>(slice.start) * n_pixels;
    }
  }
  gpu_spectron_noise_map(rms_estimator ? workspace.rms_map.data() : nullptr,
                         rms_estimator ? result.rms_floor.data() : result.global_mad.data(), terms,
                         add_inv_var ? &sums : nullptr, workspace.noise_map.data(), n_pixels,
                         result.median_noise.data(), workspace.median_scratch, Stream::local_stream());
}

/**
 * \brief Step c: the SNR and filter cascade of the slice, then the noise and the summary read back: the CPU
 *        spectron_snr_stage.
 *
 * \param slot       the plane's buffers and stream
 * \param group      the plane's group on the device
 * \param config     the run's settings
 * \param slice      the band slice
 * \param threshold  the final mask's threshold, min(config.threshold, slice threshold)
 * \param noise      [out] the slice's noise
 * \param out        [in,out] the plane's result; the histograms are added to
 * \return min and max SNR of the pixels that pass the cascade before the threshold
 */
common::SnrFilterSummary gpu_spectron_snr_stage(GpuSpectronSlot &slot, const GpuSpectronGroup &group,
                                                const SpectronConfig &config, const SpectronConfig::Slice &slice,
                                                float threshold, GpuSpectronNoise &noise, SpectronPlaneResult &out)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  GpuBandWorkspace &workspace = slot.workspace;
  GpuBandResult &result = slot.result;
  const auto histogram_bins = static_cast<std::size_t>(2 * config.max_sigma_bin);
  result.ensure(0, histogram_bins); // the island columns grow once the islands are counted

  const float *snr_cutoff = group.snr_cutoff.plane(0);
  const float *flux_cutoff = group.flux_cutoff.plane(0);
  // gpu_snr_and_filters takes one stride for both maps
  BREIFAST_CHECK(snr_cutoff == nullptr || flux_cutoff == nullptr ||
                     group.snr_cutoff.band_stride == group.flux_cutoff.band_stride,
                 "the SNR and flux cutoff maps are both per band or both shared");
  const std::size_t cutoff_stride =
      snr_cutoff != nullptr ? group.snr_cutoff.band_stride : group.flux_cutoff.band_stride;
  common::SnrFilterParams params;
  params.inv_band_size = 1.F / static_cast<float>(slice.stop - slice.start);
  params.band_start = slice.start;
  params.band_stop = slice.stop;
  params.max_sigma_bin = config.max_sigma_bin;
  params.histogram_detail = config.histogram_detail;
  params.reject_noise_threshold = static_cast<float>(config.reject_noise_threshold);
  params.threshold = threshold;
  // a single-band slice reads its channel: the mean of one channel is that channel
  const bool *usable = slice.stop - slice.start == 1 ? nullptr : slot.usable.data();
  gpu_snr_and_filters(workspace.plane.data(), workspace.noise_map.data(), snr_cutoff, flux_cutoff, cutoff_stride,
                      usable, result.median_noise.data(), n_pixels, params, workspace.snr.data(),
                      slot.accept_mask.data(), workspace.mask.data(), result.histogram0.data(),
                      result.histogram1.data(), result.histogram2.data(), result.min_sigma.data(),
                      result.max_sigma.data(), workspace.labels.data(), Stream::local_stream());

  // min_sigma, max_sigma, global_mad, rms_floor, median_noise
  const std::array<const DeviceVector<float> *, 5> device_values{
      &result.min_sigma, &result.max_sigma, &result.global_mad, &result.rms_floor, &result.median_noise};
  std::array<float, 5> values{};
  for (std::size_t i = 0; i < values.size(); ++i)
  {
    CHECK_GPU(cudaMemcpyAsync(&values[i], device_values[i]->data(), sizeof(float), cudaMemcpyDeviceToHost,
                              Stream::local_stream()));
  }
  const std::array<const DeviceVector<unsigned long long> *, 3> device_histograms{
      &result.histogram0, &result.histogram1, &result.histogram2};
  std::array<std::vector<unsigned long long>, 3> histograms;
  for (std::size_t level = 0; level < 3; ++level)
  {
    if (config.histogram_detail > (level == 2 ? 0 : 1))
    {
      download_into(histograms[level], *device_histograms[level], histogram_bins);
    }
  }
  Stream::local_stream().synchronize();

  // the histograms the detail level asks for, created by the first slice that reaches them
  for (std::size_t level = 0; level < 3; ++level)
  {
    if (histograms[level].empty())
    {
      continue;
    }
    if (!out.hist[level])
    {
      out.hist[level].emplace(histogram_bins, 0);
    }
    for (std::size_t bin = 0; bin < histogram_bins; ++bin)
    {
      (*out.hist[level])[bin] += static_cast<std::int64_t>(histograms[level][bin]);
    }
  }
  const bool rms_estimator = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  noise = {.global_mad = values[2], .rms_floor = rms_estimator ? values[3] : 0.F, .median = values[4]};
  return {.min_sigma = values[0], .max_sigma = values[1]};
}

/**
 * \brief Step d: the peak of each island above the nominal threshold: the CPU spectron_nominal_peaks.
 *
 * \param slot           the plane's buffers and stream; workspace.labels is overwritten
 * \param config         the run's settings
 * \param slice          the band slice
 * \param snr_threshold  the threshold of the SNR stage's mask
 * \param out            [in,out] the plane's result; one entry is appended when an island is found
 */
void gpu_spectron_nominal_peaks(GpuSpectronSlot &slot, const SpectronConfig &config, const SpectronConfig::Slice &slice,
                                float snr_threshold, SpectronPlaneResult &out)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  GpuBandWorkspace &workspace = slot.workspace;
  GpuBandResult &result = slot.result;
  // the SNR stage's mask and labels are at the nominal threshold when it is the smaller one; otherwise the mask is cut
  // into slot.accept_mask, which the SNR stage no longer needs
  const auto threshold = static_cast<float>(config.threshold);
  bool *mask = workspace.mask.data();
  if (threshold > snr_threshold)
  {
    gpu_init_labels(workspace.mask.data(), n_pixels, workspace.labels.data(), workspace.snr.data(), threshold,
                    slot.accept_mask.data(), Stream::local_stream());
    mask = slot.accept_mask.data();
  }
  gpu_label_islands(mask, config.ny, config.nx, workspace.labels.data(), workspace.label_count.data(),
                    workspace.label_scratch, Stream::local_stream());
  IslandLabel n_islands = 0;
  CHECK_GPU(cudaMemcpyAsync(&n_islands, workspace.label_count.data(), sizeof(IslandLabel), cudaMemcpyDeviceToHost,
                            Stream::local_stream()));
  Stream::local_stream().synchronize();
  if (n_islands == 0)
  {
    return;
  }

  workspace.island_scratch.ensure(n_islands);
  result.ensure(n_islands, result.histogram_bins);
  gpu_number_islands(mask, n_pixels, workspace.labels.data(), workspace.label_scratch, Stream::local_stream());
  gpu_label_stats(workspace.labels.data(), workspace.snr.data(), workspace.noise_map.data(), n_pixels, config.nx,
                  n_islands, result.islands.peak_value.data(), result.islands.peak_local_noise.data(),
                  result.islands.peak_y.data(), result.islands.peak_x.data(), result.islands.island_size.data(),
                  workspace.island_scratch, nullptr, Stream::local_stream());
  std::vector<float> value;
  std::vector<std::int64_t> y;
  std::vector<std::int64_t> x;
  download_into(value, result.islands.peak_value, n_islands);
  download_into(y, result.islands.peak_y, n_islands);
  download_into(x, result.islands.peak_x, n_islands);
  Stream::local_stream().synchronize();

  std::vector<SpectronPlaneResult::NominalPeak> slice_peaks;
  slice_peaks.reserve(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    slice_peaks.push_back({value[i], static_cast<std::size_t>(y[i]), static_cast<std::size_t>(x[i])});
  }
  out.nominal_peaks.emplace_back(slice.label, std::move(slice_peaks));
}

/**
 * \brief Step e on the device: the detection islands of the slice, and the measures that decide which are kept,
 *        copied to the host: the CPU spectron_detection_islands and the donut stats of spectron_keep_island.
 *
 * \param slot       the plane's buffers and stream; workspace.mask is cut at `threshold`, workspace.labels gets the
 *                   island labels, slot.result and slot.islands the per-island columns
 * \param group      the plane's group on the device (selfnoise)
 * \param config     the run's settings
 * \param threshold  the slice's detection threshold
 * \param relabel    whether workspace.labels lacks the initial labels of a mask at `threshold`
 * \param host       [out] the island columns, label_count entries each
 * \param peaks      [out] the islands as the CPU label_islands gives them, bounding boxes included
 */
void gpu_spectron_detection_islands(GpuSpectronSlot &slot, const GpuSpectronGroup &group, const SpectronConfig &config,
                                    float threshold, bool relabel, GpuBandHostResult &host,
                                    std::vector<islands::IslandLabels::PeakInfo> &peaks)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  GpuBandWorkspace &workspace = slot.workspace;
  GpuBandResult &result = slot.result;
  if (relabel)
  {
    gpu_init_labels(workspace.mask.data(), n_pixels, workspace.labels.data(), workspace.snr.data(), threshold,
                    workspace.mask.data(), Stream::local_stream());
  }
  gpu_label_islands(workspace.mask.data(), config.ny, config.nx, workspace.labels.data(), workspace.label_count.data(),
                    workspace.label_scratch, Stream::local_stream());
  IslandLabel n_islands = 0;
  CHECK_GPU(cudaMemcpyAsync(&n_islands, workspace.label_count.data(), sizeof(IslandLabel), cudaMemcpyDeviceToHost,
                            Stream::local_stream()));
  Stream::local_stream().synchronize();
  result.label_count = n_islands;
  peaks.clear();
  if (n_islands == 0)
  {
    return;
  }

  workspace.island_scratch.ensure(n_islands);
  result.ensure(n_islands, result.histogram_bins);
  slot.islands.ensure(n_islands);
  gpu_number_islands(workspace.mask.data(), n_pixels, workspace.labels.data(), workspace.label_scratch,
                     Stream::local_stream());
  const IslandBoxes boxes{.y_begin = slot.islands.y_begin.data(),
                          .y_end = slot.islands.y_end.data(),
                          .x_begin = slot.islands.x_begin.data(),
                          .x_end = slot.islands.x_end.data()};
  gpu_label_stats(workspace.labels.data(), workspace.snr.data(), workspace.noise_map.data(), n_pixels, config.nx,
                  n_islands, result.islands.peak_value.data(), result.islands.peak_local_noise.data(),
                  result.islands.peak_y.data(), result.islands.peak_x.data(), result.islands.island_size.data(),
                  workspace.island_scratch, &boxes, Stream::local_stream());

  // the donut around each peak: the boxsize stamp with its inner box zeroed
  const StampWindows donut{
      .plane = workspace.plane.data(),
      .n_y = config.ny,
      .n_x = config.nx,
      .peak_y = result.islands.peak_y.data(),
      .peak_x = result.islands.peak_x.data(),
      .radius = config.boxsize / 2,
      .inner_half = config.inner_boxsize,
  };
  gpu_stamp_abs_extreme(donut, n_islands, result.islands.stamp_extreme.data(), workspace.island_scratch,
                        Stream::local_stream());
  gpu_donut_std(donut, n_islands, result.islands.donut_std.data(), workspace.island_scratch, Stream::local_stream());
  gpu_donut_median_abs(donut, n_islands, 1.4826F, result.islands.donut_lmad.data(), workspace.island_scratch,
                       Stream::local_stream());
  const bool rms_estimator = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  gpu_gather_at_peaks(workspace.plane.data(), workspace.noise_map.data(),
                      rms_estimator ? workspace.rms_map.data() : nullptr, group.selfnoise.data(), config.nx,
                      result.islands.peak_y.data(), result.islands.peak_x.data(), n_islands, result.islands.flux.data(),
                      result.islands.noise_at_peak.data(), result.islands.rms_at_peak.data(),
                      result.islands.selfnoise_at_peak.data(), Stream::local_stream());

  std::vector<std::int32_t> y_begin;
  std::vector<std::int32_t> y_end;
  std::vector<std::int32_t> x_begin;
  std::vector<std::int32_t> x_end;
  download_into(y_begin, slot.islands.y_begin, n_islands);
  download_into(y_end, slot.islands.y_end, n_islands);
  download_into(x_begin, slot.islands.x_begin, n_islands);
  download_into(x_end, slot.islands.x_end, n_islands);
  copy_band_result(result, host, Stream::local_stream()); // waits for the stream

  peaks.resize(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    peaks[i] = {.value = host.islands.peak_value[i],
                .local_noise = host.islands.peak_local_noise[i],
                .coordinates = {static_cast<std::size_t>(host.islands.peak_y[i]),
                                static_cast<std::size_t>(host.islands.peak_x[i])},
                .island_size = host.islands.island_size[i],
                .y_begin = static_cast<std::size_t>(y_begin[i]),
                .y_end = static_cast<std::size_t>(y_end[i]),
                .x_begin = static_cast<std::size_t>(x_begin[i]),
                .x_end = static_cast<std::size_t>(x_end[i])};
  }
}

/**
 * \brief Steps e and f: the detections of the slice, kept and measured: the CPU spectron_detections.
 *
 * \param slot        the plane's buffers and stream
 * \param shared      what the planes of the lot share (the dipole sources)
 * \param group       the plane's group on the device
 * \param config      the run's settings
 * \param in          the plane's host inputs (beam axes, weights)
 * \param slice       the band slice
 * \param usable      [nfreq] host copy of the usable flags
 * \param n_used      number of usable channels in the slice
 * \param sumww       sum of the weights of the slice's usable channels
 * \param noise       the slice's noise, from step c
 * \param threshold   the slice's detection threshold
 * \param relabel     whether workspace.labels lacks the initial labels of a mask at `threshold`
 * \param max_to_std  max_to_std_ratio() of the donut box
 * \param out         [in,out] the plane's result; the detections and drop counters are added
 */
void gpu_spectron_detections(GpuSpectronSlot &slot, const GpuSpectronShared &shared, const GpuSpectronGroup &group,
                             const SpectronConfig &config, const SpectronPlaneInputs &in,
                             const SpectronConfig::Slice &slice, std::span<const bool> usable, std::int32_t n_used,
                             float sumww, const GpuSpectronNoise &noise, float threshold, bool relabel,
                             float max_to_std, SpectronPlaneResult &out)
{
  GpuBandHostResult host;
  std::vector<islands::IslandLabels::PeakInfo> peaks;
  gpu_spectron_detection_islands(slot, group, config, threshold, relabel, host, peaks);
  if (peaks.empty())
  {
    return;
  }
  const std::size_t n_islands = peaks.size();
  const auto n_y = static_cast<std::size_t>(config.ny);
  const auto n_x = static_cast<std::size_t>(config.nx);

  // the island count of each flood cell, as spectron_detection_islands
  std::vector<std::int32_t> cell_counts;
  const auto cell_size = static_cast<std::size_t>(config.flood_cell_size);
  if (config.flood_cell_max > 0 && config.flood_cell_size > 0 &&
      n_islands > static_cast<std::size_t>(config.flood_cell_max))
  {
    cell_counts.resize(((n_y + cell_size - 1) / cell_size) * ((n_x + cell_size - 1) / cell_size));
    out.flood_dropped_cells += static_cast<std::int32_t>(
        islands::count_islands_per_cell(peaks, n_x, cell_size, config.flood_cell_max, cell_counts));
  }

  // the tests of spectron_keep_island, and the donut extreme and snr_extended_box of spectron_measure_island
  std::vector<std::uint8_t> kept(n_islands, 0);
  std::vector<std::uint8_t> flooded(n_islands, 0);
  std::vector<float> extreme(n_islands);
  std::vector<float> extended_box(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    if (!cell_counts.empty())
    {
      const auto status = islands::island_flood_status(peaks[i], cell_counts, n_x, cell_size, config.flood_cell_max,
                                                       config.flood_cell_hard);
      if (status == islands::FloodStatus::dropped)
      {
        ++out.flood_dropped_islands;
        continue;
      }
      flooded[i] = status == islands::FloodStatus::tagged ? 1 : 0;
    }
    if (islands::peak_near_edge(peaks[i], n_y, n_x, config.edge_margin))
    {
      ++out.edge_dropped;
      continue;
    }
    const auto stddev = static_cast<double>(host.islands.donut_std[i]);
    const float flux = host.islands.flux[i];
    if (config.min_sigma_rms != 0. && stddev != 0. &&
        std::abs(static_cast<double>(flux)) / stddev < config.min_sigma_rms)
    {
      ++out.rms_dropped;
      continue;
    }
    kept[i] = 1;
    // the GPU std counts a NaN pixel, the extreme leaves it out
    const bool has_nan = std::isnan(host.islands.donut_std[i]) && std::isfinite(host.islands.stamp_extreme[i]);
    extreme[i] = has_nan ? std::numeric_limits<float>::quiet_NaN() : host.islands.stamp_extreme[i];
    const float adjacent_noise = extreme[i] / max_to_std;
    extended_box[i] = adjacent_noise != 0.F ? flux / adjacent_noise : 0.F;
  }

  // the slice's beam, as spectron_slice_beam; the host arrays stay alive until the copies end at the sync below
  GpuBandWorkspace &workspace = slot.workspace;
  GpuBandResult &result = slot.result;
  std::int32_t beam_halfsize = 0;
  float kernel_sum = 0.F;
  xt::xtensor<float, 2> kernel;
  std::optional<plane_lot::detail::PsfStampGeometry> geometry;
  PsfGeometry psf;
  double dipole_radius = 0.;
  if (config.beam_size)
  {
    const auto axes = spectron_beam_axes(config, in, slice, usable, n_used, sumww);
    std::span<const float> beam_kernel = config.fixed_kernel;
    beam_halfsize = config.fixed_halfsize;
    if (!config.fixed_beam)
    {
      beam_halfsize = static_cast<std::int32_t>(std::nearbyint(axes.bmaj * 3.F)) + 1;
      kernel = build_gaussian_beam_kernel(beam_halfsize, axes.sigma_major, axes.sigma_minor, axes.rotation);
      beam_kernel = {kernel.data(), kernel.size()};
    }
    slot.beam_kernel.assign(beam_kernel.data(), beam_kernel.size());
    kernel_sum = beam_kernel_sum(beam_kernel.data(), beam_halfsize);
    const std::int32_t pad = std::max(beam_halfsize, config.boxsize / 2 + 1);
    geometry = plane_lot::detail::build_psf_stamp_geometry(axes.sigma_major, axes.sigma_minor, axes.rotation, pad);
    static_assert(sizeof(plane_lot::detail::PsfRegion) == sizeof(std::uint8_t));
    slot.psf_region.assign(reinterpret_cast<const std::uint8_t *>(geometry->region.data()), geometry->region.size());
    slot.psf_core_template.assign(geometry->core_template.data(), geometry->core_template.size());
    psf = {.region = slot.psf_region.data(),
           .core_template = slot.psf_core_template.data(),
           .radius = geometry->radius,
           .dilation_steps = geometry->dilation_steps,
           .core_template_sum2 = geometry->core_template_sum2,
           .n_core = static_cast<std::uint32_t>(geometry->n_core)};
    if (!config.dip_x.empty())
    {
      dipole_radius = std::max(config.dipole_radius * axes.bmaj, 2.0);
    }
  }

  // the host's extremes (NaN for a donut with a NaN), keep flags and snr_extended_box
  result.islands.stamp_extreme.assign(extreme.data(), n_islands);
  slot.islands.extended_box.assign(extended_box.data(), n_islands);
  slot.islands.kept.assign(reinterpret_cast<const bool *>(kept.data()), n_islands);

  // the measures of spectron_measure_island, for every island; the host keeps the kept ones
  const auto n_labels = static_cast<IslandLabel>(n_islands);
  const StampWindows windows{
      .plane = workspace.plane.data(),
      .n_y = config.ny,
      .n_x = config.nx,
      .peak_y = result.islands.peak_y.data(),
      .peak_x = result.islands.peak_x.data(),
  };
  if (config.beam_size)
  {
    StampWindows beam = windows;
    beam.radius = beam_halfsize;
    gpu_stamp_beam_chi2(beam, slot.beam_kernel.data(), kernel_sum, n_labels, result.islands.stamp_extreme.data(),
                        1.F / max_to_std, result.islands.beam_chi2.data(), Stream::local_stream());
    StampWindows psf_stamps = windows;
    psf_stamps.radius = geometry->radius;
    gpu_stamp_psf_shape(psf_stamps, workspace.labels.data(), result.islands.flux.data(), n_labels, psf,
                        slot.islands.isolation.data(), slot.islands.isolation_without_others.data(),
                        slot.islands.core_correlation.data(), Stream::local_stream());
  }
  if (dipole_radius > 0.)
  {
    const GpuDipoleSources sources{
        .x = shared.dip_x.data(), .y = shared.dip_y.data(), .flux = shared.dip_flux.data(), .n = config.dip_x.size()};
    gpu_island_dipole(workspace.plane.data(), config.ny, config.nx, result.islands.peak_y.data(),
                      result.islands.peak_x.data(), result.islands.flux.data(), n_labels, sources, dipole_radius,
                      slot.islands.source_flux.data(), slot.islands.mirror_ratio.data(), slot.islands.separation.data(),
                      Stream::local_stream());
  }
  const std::size_t n_pixels = n_y * n_x;
  if (in.baseline_flux != nullptr)
  {
    gpu_island_boost(workspace.labels.data(), group.baseline_flux.data(), n_pixels, n_labels,
                     result.islands.flux.data(), result.islands.boost.data(), workspace.island_scratch,
                     Stream::local_stream());
  }
  if (slice.stop - slice.start == 1)
  {
    // the SNR a single-band slice writes into its cube channel
    gpu_fill_islands(workspace.labels.data(), n_pixels, slot.islands.extended_box.data(), slot.islands.kept.data(),
                     workspace.snr.data(), Stream::local_stream());
  }

  std::vector<float> beam_chi2;
  std::vector<double> isolation;
  std::vector<double> isolation_without_others;
  std::vector<double> core_correlation;
  if (config.beam_size)
  {
    download_into(beam_chi2, result.islands.beam_chi2, n_islands);
    download_into(isolation, slot.islands.isolation, n_islands);
    download_into(isolation_without_others, slot.islands.isolation_without_others, n_islands);
    download_into(core_correlation, slot.islands.core_correlation, n_islands);
  }
  std::vector<double> source_flux;
  std::vector<double> mirror_ratio;
  std::vector<double> separation;
  if (dipole_radius > 0.)
  {
    download_into(source_flux, slot.islands.source_flux, n_islands);
    download_into(mirror_ratio, slot.islands.mirror_ratio, n_islands);
    download_into(separation, slot.islands.separation, n_islands);
  }
  std::vector<float> boost;
  if (in.baseline_flux != nullptr)
  {
    download_into(boost, result.islands.boost, n_islands);
  }
  Stream::local_stream().synchronize();

  const bool rms_estimator = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    if (kept[i] == 0)
    {
      continue;
    }
    const float flux = host.islands.flux[i];
    const float donut_rms = host.islands.donut_std[i];
    const float donut_lmad = host.islands.donut_lmad[i];
    const float base_noise = rms_estimator ? host.islands.rms_at_peak[i] : noise.global_mad;
    islands::DipoleMeasure dipole;
    if (dipole_radius > 0.)
    {
      dipole = {.source_flux = source_flux[i], .mirror_ratio = mirror_ratio[i], .separation = separation[i]};
    }
    out.add({
        .y = host.islands.peak_y[i],
        .x = host.islands.peak_x[i],
        .size = static_cast<std::int64_t>(host.islands.island_size[i]),
        .flooded = flooded[i] != 0,
        .band = slice.label,
        .flux = flux,
        .abs_snr = host.islands.peak_value[i],
        .snr_extended_box = extended_box[i],
        .snr_donut_rms = donut_rms != 0.F && !std::isnan(donut_rms) ? flux / donut_rms : 0.F,
        .snr_donut_lmad = donut_lmad != 0.F ? flux / donut_lmad : 0.F,
        .snr_global_mad = flux / noise.global_mad,
        .noise_ratio = host.islands.noise_at_peak[i] / base_noise,
        .local_noise = host.islands.peak_local_noise[i],
        .selfnoise = host.islands.selfnoise_at_peak[i],
        .boost = boost.empty() ? 0.F : boost[i],
        .beam_chi2 = beam_chi2.empty() ? 0.F : beam_chi2[i],
        .psf = config.beam_size
                   ? plane_lot::detail::PsfShape{isolation[i], isolation_without_others[i], core_correlation[i]}
                   : plane_lot::detail::PsfShape{nan, nan, nan},
        .dipole = dipole,
    });
  }
}

/**
 * \brief One band slice of the plane on the GPU: the CPU spectron_slice, steps a to f of the plan.
 *
 * \param slot        the plane's buffers and stream, the cube and usable flags uploaded
 * \param shared      what the planes of the lot share
 * \param group       the plane's group on the device
 * \param config      the run's settings
 * \param in          the plane's host inputs
 * \param i_slice     index of the slice in config.band_slices, forward order
 * \param usable      [nfreq] host copy of the usable flags
 * \param max_to_std  max_to_std_ratio() of the donut box
 * \param state       [in,out] the channels the slice writes, and whether it adds into inv_var
 * \param out         [in,out] the plane's result
 */
void gpu_spectron_slice(GpuSpectronSlot &slot, const GpuSpectronShared &shared, const GpuSpectronGroup &group,
                        const SpectronConfig &config, const SpectronPlaneInputs &in, std::size_t i_slice,
                        std::span<const bool> usable, float max_to_std, GpuSpectronPlaneState &state,
                        SpectronPlaneResult &out)
{
  const auto &slice = config.band_slices[i_slice];
  const bool single = slice.stop - slice.start == 1;
  const auto n_used =
      static_cast<std::int32_t>(std::count(usable.begin() + slice.start, usable.begin() + slice.stop, true));
  if (n_used < (single ? 1 : 2))
  {
    return;
  }
  const float sumww = plane_lot::detail::usable_band_sum(in.weights, usable, slice.start, slice.stop);
  if (!gpu_spectron_slice_image(slot, group, config, slice, sumww, state))
  {
    return;
  }
  const bool add_inv_var = single && config.nfreq > 1;
  gpu_spectron_noise_stage(slot, group, config, in, slice, usable, add_inv_var, state);
  state.inv_var_added = state.inv_var_added || add_inv_var;
  const auto slice_threshold = static_cast<float>(in.slice_threshold[i_slice]);
  const float threshold = std::min(static_cast<float>(config.threshold), slice_threshold);
  GpuSpectronNoise noise;
  const auto summary = gpu_spectron_snr_stage(slot, group, config, slice, threshold, noise, out);
  out.mednoises[i_slice] = noise.median;
  out.last_mednoise = noise.median;
  if (summary.min_sigma > summary.max_sigma)
  {
    return; // no pixel passed the cascade
  }
  out.minsig = out.any_minsig ? std::min(out.minsig, static_cast<double>(summary.min_sigma)) : summary.min_sigma;
  out.maxsig = out.any_minsig ? std::max(out.maxsig, static_cast<double>(summary.max_sigma)) : summary.max_sigma;
  out.any_minsig = true;
  if (!config.skip_detection)
  {
    if (config.nominal_peaks)
    {
      gpu_spectron_nominal_peaks(slot, config, slice, threshold, out);
    }
    gpu_spectron_detections(slot, shared, group, config, in, slice, usable, n_used, sumww, noise, slice_threshold,
                            config.nominal_peaks || slice_threshold > threshold, max_to_std, out);
  }
  if (single)
  {
    // in procres the single-band slice's channel of the cube becomes its SNR
    const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
    const auto channel = static_cast<std::size_t>(slice.start);
    CHECK_GPU(cudaMemcpyAsync(slot.cube.data() + channel * n_pixels, slot.workspace.snr.data(),
                              n_pixels * sizeof(float), cudaMemcpyDeviceToDevice, Stream::local_stream()));
    state.modified_channels[channel] = true;
  }
}

/**
 * \brief The spectral variance of the plane on the GPU (stage 27): the CPU spectron_variance.
 *
 * \param slot             the plane's buffers and stream
 * \param group            the plane's group on the device, with its accumulators
 * \param config           the run's settings
 * \param in               the plane's host inputs; [in,out] pb_var_counts
 * \param usable           [nfreq] host copy of the usable flags
 * \param state            what the slices left: whether inv_var was added into
 * \param accumulate_lock  held while the plane adds into the run's accumulators
 * \param out              [in,out] the plane's result
 */
void gpu_spectron_variance(GpuSpectronSlot &slot, const GpuSpectronGroup &group, const SpectronConfig &config,
                           const SpectronPlaneInputs &in, std::span<const bool> usable,
                           const GpuSpectronPlaneState &state, std::mutex &accumulate_lock, SpectronPlaneResult &out)
{
  out.counts = static_cast<int32_t>(std::ranges::count(usable, true));

  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  if (!in.accumulate)
  {
    gpu_spectral_variance_moments(slot.cube.data(), slot.usable.data(), slot.sum2.data(), slot.sum3.data(),
                                  slot.sum4.data(), n_pixels, config.nfreq, slot.band_squares.data(), nullptr,
                                  Stream::local_stream());
    out.has_variance = true;
    download_into(out.spvar, slot.sum2, n_pixels);
    download_into(out.spskew, slot.sum3, n_pixels);
    download_into(out.spkurt, slot.sum4, n_pixels);
    download_into(out.pb_var, slot.band_squares, static_cast<std::size_t>(config.nfreq) * n_pixels);
    if (state.inv_var_added)
    {
      download_into(out.inv_var, slot.inv_var, n_pixels);
      download_into(out.model_excess, slot.model_excess, n_pixels);
    }
    return;
  }

  const GpuVarianceAccumulators accumulators{
      .sum2 = group.spvar_sum,
      .sum3 = group.spskew_sum,
      .sum4 = group.spkurt_sum,
      .counts = group.spvar_counts,
      .max2 = group.spvar_max,
      .max4 = group.spkurt_max,
      .n_slots = static_cast<std::size_t>(group.n_slots),
      .band_squares = group.pb_var_sum,
      .n_usable = out.counts,
      .inv_var = state.inv_var_added ? slot.inv_var.data() : nullptr,
      .model_excess = slot.model_excess.data(),
      .inv_var_sum = group.spinvvar_sum,
      .model_excess_sum = group.spmodel_sum,
  };
  const std::lock_guard lock(accumulate_lock);
  gpu_spectral_variance_moments(slot.cube.data(), slot.usable.data(), nullptr, nullptr, nullptr, n_pixels, config.nfreq,
                                nullptr, &accumulators, Stream::local_stream());
  for (std::size_t b = 0; b < usable.size(); ++b)
  {
    in.accumulate->pb_var_counts[b] += usable[b] ? 1 : 0;
  }
  Stream::local_stream().synchronize();
}

/**
 * \brief Copies channels of the plane's device cube back into its host cube, and waits for the copies.
 *
 * \param slot      the plane's buffers, with the cube
 * \param in        [in,out] the plane's host inputs, whose cube is written
 * \param config    the run's settings
 * \param channels  [nfreq] the channels to copy
 */
void download_cube(const GpuSpectronSlot &slot, SpectronPlaneInputs &in, const SpectronConfig &config,
                   const std::vector<bool> &channels)
{
  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  for (std::int32_t b = 0; b < config.nfreq; ++b)
  {
    if (channels[static_cast<std::size_t>(b)])
    {
      CHECK_GPU(cudaMemcpyAsync(in.cube + b * in.cube_band_stride,
                                slot.cube.data() + static_cast<std::size_t>(b) * n_pixels, n_pixels * sizeof(float),
                                cudaMemcpyDeviceToHost, Stream::local_stream()));
    }
  }
  Stream::local_stream().synchronize();
}

} // namespace

/**
 * \brief One plane on the GPU: the CPU process_spectron_plane.
 *
 * \param slot             buffers and stream to use
 * \param shared           what the planes of the lot share
 * \param group_index      the plane's group, in shared.groups
 * \param config           the run's settings
 * \param in               the plane's host inputs; [in,out] its cube and pb_var_counts
 * \param accumulate_lock  held while the plane adds into the run's accumulators
 * \param out              [out] the plane's result
 */
void gpu_spectron_plane(GpuSpectronSlot &slot, const GpuSpectronShared &shared, std::size_t group_index,
                        const SpectronConfig &config, SpectronPlaneInputs &in, std::mutex &accumulate_lock,
                        SpectronPlaneResult &out)
{
  const GpuSpectronGroup &group = shared.groups.at(group_index);
  const StreamScope scope(slot.stream);

  const std::size_t n_pixels = static_cast<std::size_t>(config.ny) * static_cast<std::size_t>(config.nx);
  const auto n_channels = static_cast<std::size_t>(config.nfreq);
  const bool polarized = in.cube_u != nullptr;

  slot.ensure(config, polarized, in.accumulate.has_value());
  CHECK_GPU(cudaMemcpy2DAsync(slot.cube.data(), n_pixels * sizeof(float), in.cube,
                              static_cast<std::size_t>(in.cube_band_stride) * sizeof(float), n_pixels * sizeof(float),
                              n_channels, cudaMemcpyHostToDevice, Stream::local_stream()));
  if (polarized)
  {
    CHECK_GPU(cudaMemcpy2DAsync(slot.cube_u.data(), n_pixels * sizeof(float), in.cube_u,
                                static_cast<std::size_t>(in.cube_u_band_stride) * sizeof(float),
                                n_pixels * sizeof(float), n_channels, cudaMemcpyHostToDevice, Stream::local_stream()));
  }
  slot.weights.assign(in.weights.data(), n_channels);

  if (polarized)
  {
    gpu_linear_polarized_intensity(slot.cube.data(), slot.cube_u.data(), slot.cube.data(), n_channels * n_pixels,
                                   Stream::local_stream());
  }

  gpu_any_finite_per_channel(slot.cube.data(), n_pixels, n_pixels, config.nfreq, slot.any_finite_flags.data(),
                             Stream::local_stream());

  out.mednoises.assign(config.band_slices.size(), 0.);
  std::vector<int> any_finite(n_channels);
  CHECK_GPU(cudaMemcpyAsync(any_finite.data(), slot.any_finite_flags.data(), n_channels * sizeof(int),
                            cudaMemcpyDeviceToHost, Stream::local_stream()));
  Stream::local_stream().synchronize();
  if (!spectron_usable_channels(config, in, any_finite, out))
  {
    if (polarized)
    {
      download_cube(slot, in, config, std::vector<bool>(n_channels, true));
    }
    out.returned_early = true;
    return;
  }

  const std::span<const bool> usable(reinterpret_cast<const bool *>(out.usable.data()), out.usable.size());
  slot.usable.assign(usable.data(), n_channels);
  if (config.nfreq > 1)
  {
    CHECK_GPU(cudaMemsetAsync(slot.inv_var.data(), 0, n_pixels * sizeof(double), Stream::local_stream()));
    CHECK_GPU(cudaMemsetAsync(slot.model_excess.data(), 0, n_pixels * sizeof(double), Stream::local_stream()));
  }

  const std::int32_t donut_width = 2 * (config.boxsize / 2) + 1;
  const float max_to_std = plane_lot::detail::max_to_std_ratio(static_cast<std::size_t>(donut_width * donut_width));
  GpuSpectronPlaneState state{.modified_channels = std::vector<bool>(n_channels, false)};
  // procres runs the slices in reverse
  for (std::size_t i_slice = config.band_slices.size(); i_slice-- > 0;)
  {
    gpu_spectron_slice(slot, shared, group, config, in, i_slice, usable, max_to_std, state, out);
  }

  if (config.nfreq > 1)
  {
    gpu_spectron_variance(slot, group, config, in, usable, state, accumulate_lock, out);
  }

  download_cube(slot, in, config, polarized ? std::vector<bool>(n_channels, true) : state.modified_channels);
}
SpectronPlaneResult run_spectron_plane_gpu(const SpectronConfig & /*config*/, SpectronPlaneInputs & /*in*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}
} // namespace breifast::gpu
