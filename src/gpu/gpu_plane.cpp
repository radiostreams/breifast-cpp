#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/core/xmath.hpp>

#include "common/check.hpp"
#include "gpu_band.hpp"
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

SpectronPlaneResult run_spectron_plane_gpu(const SpectronConfig & /*config*/, SpectronPlaneInputs & /*in*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}
} // namespace breifast::gpu
