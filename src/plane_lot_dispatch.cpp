#include <algorithm>
#include <span>
#include <type_traits>

#include <oneapi/tbb/concurrent_unordered_map.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/mutex.h>

#include <xsimd/xsimd.hpp>
#include <xtensor/core/xnoalias.hpp>
#include <xtensor/core/xtensor_forward.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/reducers/xreducer.hpp>

#include "common/check.hpp"
#include "cpu/island_stamps.hpp"
#include "cpu/islands.hpp"
#include "cpu/order_statistics.hpp"
#include "cpu/pointwise.hpp"
#include "cpu/snr_filters.hpp"
#include "cpu/windows.hpp"
#include "plane_lot_dispatch.hpp"
#include "cpu/channel_reductions.hpp"
#include "cpu/scalar_reductions.hpp"
#include "numa_parallel.hpp"

namespace breifast
{
const xt::xtensor<float, 2> &compute_rms_noise_map(ProcessBandScratch &scratch, const xt::xtensor<float, 2> &plane,
                                                   std::int32_t boxsize)
{
  const size_t n_y = plane.shape(0);
  const size_t n_x = plane.shape(1);
  scratch.windows_sums.resize({n_y, n_x});
  scratch.row_window_sums.resize(n_x);
  scratch.row_window_counts.resize(n_x);
  scratch.column_accumulators.resize(n_x);
  scratch.column_counts.resize(n_x);
  plane_lot::detail::rms_noise_map(
      {plane.data(), plane.size()}, static_cast<std::int32_t>(n_y), static_cast<std::int32_t>(n_x), boxsize,
      {scratch.row_window_sums.data(), scratch.row_window_sums.size()}, scratch.row_window_counts,
      scratch.column_accumulators, scratch.column_counts, {scratch.windows_sums.data(), scratch.windows_sums.size()});
  return scratch.windows_sums;
}

BandCutoffPlanes average_cutoffs_over_bands(const PlaneBatchGroup &group, const PlaneConfig &config)
{
  const auto average = [&](const std::optional<xt::xtensor<float, 3>> &cutoff)
  {
    std::vector<std::vector<float>> planes;
    if (!cutoff)
    {
      return planes;
    }
    const size_t n_pixels = cutoff->shape(1) * cutoff->shape(2);
    planes.resize(config.band_slices.size());
    for (size_t i_band = 0; i_band < config.band_slices.size(); ++i_band)
    {
      const auto &band = config.band_slices[i_band];
      planes[i_band].resize(n_pixels);
      plane_lot::detail::band_average({cutoff->data(), cutoff->size()}, n_pixels, band.start, band.stop,
                                      1.F / static_cast<float>(band.size()), planes[i_band]);
    }
    return planes;
  };
  return {average(group.snr_cutoff), average(group.flux_cutoff)};
}

void compute_snr_and_apply_filters(ProcessBandScratch &scratch, const xt::xtensor<float, 2> &plane,
                                   const xt::xtensor<float, 2> &noise_map, float median_noise,
                                   std::span<const float> snr_cutoff_plane, std::span<const float> flux_cutoff_plane,
                                   xt::xtensor<bool, 2> &image_mask, const PlaneConfig &config,
                                   ProcessPlaneResult &result)
{
  scratch.snr.resize(plane.shape());
  for (auto &histogram : scratch.histograms)
  {
    // snr_and_filters adds to the histograms: each band starts from zero
    histogram.assign(config.max_sigma_bin * 2, 0L);
  }

  plane_lot::detail::SnrFilterParams params;
  params.median_noise = median_noise;
  params.max_sigma_bin = config.max_sigma_bin;
  params.histogram_detail = config.histogram_detail;
  params.reject_noise_threshold = config.reject_noise_threshold;
  params.threshold = config.threshold;
  const auto summary = plane_lot::detail::snr_and_filters(
      {plane.data(), plane.size()}, {noise_map.data(), noise_map.size()}, snr_cutoff_plane, flux_cutoff_plane, params,
      {scratch.snr.data(), scratch.snr.size()}, {image_mask.data(), image_mask.size()},
      {std::span<std::int64_t>(scratch.histograms[0]), std::span<std::int64_t>(scratch.histograms[1]),
       std::span<std::int64_t>(scratch.histograms[2])});

  result.histograms = scratch.histograms;
  if (summary.min_sigma < std::numeric_limits<float>::infinity())
  {
    result.min_sigma = result.min_sigma ? std::min(*result.min_sigma, summary.min_sigma) : summary.min_sigma;
    result.max_sigma = result.max_sigma ? std::max(*result.max_sigma, summary.max_sigma) : summary.max_sigma;
  }
}

namespace
{
/**
 * \brief The weights of the band's channels and the scalars derived from them.
 */
struct BandScalars
{
  xt::xtensor<float, 1> weights_sliced;
  float inv_band_size;
  float weights_sum;
  float inv_weights_sum;
};

BandScalars band_scalars(const PlaneBatchItem &item, const BandSlice &band)
{
  BandScalars scalars;
  scalars.weights_sliced = xt::view(item.weights, band.xrange());
  scalars.inv_band_size = 1.F / static_cast<float>(band.size());
  scalars.weights_sum = std::accumulate(scalars.weights_sliced.cbegin(), scalars.weights_sliced.cend(), 0.F);
  scalars.inv_weights_sum = 1.F / scalars.weights_sum;
  return scalars;
}

/**
 * \brief Weighted image of the band's channels into `scratch.plane`, minus the mean image when the config asks for it.
 *
 * \param scratch  [out] `scratch.plane` receives the image
 * \param item     the plane, providing the cube and the weights
 * \param group    the plane's group, providing the mean image
 * \param band     the band whose channels are combined
 * \param config   the run-level configuration, saying whether to subtract the mean image
 * \param scalars  the band's weight scalars, from band_scalars()
 */
void band_plane(ProcessBandScratch &scratch, const PlaneBatchItem &item, const PlaneBatchGroup &group,
                const BandSlice &band, const PlaneConfig &config, const BandScalars &scalars)
{
  const size_t n_y = item.stokes_cube.shape(1);
  const size_t n_x = item.stokes_cube.shape(2);
  const auto n_pixels = n_y * n_x;
  const auto &weights = item.weights;
  const bool do_subtract_mean = config.subtract_mean && group.mean_image.has_value();

  auto &plane = scratch.plane;
  plane.resize({n_y, n_x});
  const auto &cube = item.stokes_cube;
  std::span<const float> mean_image_span;
  if (do_subtract_mean)
  {
    const auto &mean_image = *group.mean_image;
    BREIFAST_CHECK(mean_image.shape(1) == n_y && mean_image.shape(2) == n_x,
                   "the mean image has the plane shape (validate_plane_inputs)");
    mean_image_span = std::span<const float>(mean_image.data(), mean_image.size());
  }
  plane_lot::detail::weighted_band_image({cube.data(), cube.size()}, n_pixels, {weights.data(), weights.size()},
                                         mean_image_span, n_pixels, n_pixels, band.start, band.stop,
                                         scalars.inv_weights_sum, scalars.inv_band_size, {plane.data(), plane.size()});
}

struct NoiseStage
{
  float median_noise;
  float rms_floor; ///< 0 in the global MAD mode
};

/**
 * \brief Noise map of the band into `scratch.noise_map`, from the local RMS or from the global MAD, and its median.
 *
 * `noise_global_mad` returns the global MAD noise of the band's plane (1.4826 times the median of `abs(plane)`), which
 * process_band computes on first use and shares with the detection records.
 *
 * \param scratch           [in,out] `scratch.plane` is read, `scratch.noise_map` is written
 * \param group             the plane's group, providing the self-noise and DDE noise maps
 * \param band              the band, providing the self-noise scale factor
 * \param config            the run-level configuration
 * \param noise_global_mad  callable returning the global MAD noise of the band's plane
 * \return the median of the noise map, and the floor applied to the RMS noise (0 in the global MAD mode)
 */
template <typename GlobalMadFn>
NoiseStage noise_stage(ProcessBandScratch &scratch, const PlaneBatchGroup &group, const BandSlice &band,
                       const PlaneConfig &config, GlobalMadFn &noise_global_mad)
{
  const auto &plane = scratch.plane;
  const size_t n_y = plane.shape(0);
  const size_t n_x = plane.shape(1);

  // validate_plane_inputs() checked these shapes.
  const std::array<size_t, 2> plane_shape{n_y, n_x};
  BREIFAST_CHECK(group.selfnoise_offset.shape() == plane_shape && group.dde_noise.shape() == plane_shape,
                 "the selfnoise offset and DDE noise maps have the plane shape (validate_plane_inputs)");
  const std::span<const float> selfnoise_span(group.selfnoise_offset.data(), group.selfnoise_offset.size());
  const std::span<const float> dde_span(group.dde_noise.data(), group.dde_noise.size());

  auto &noise_map = scratch.noise_map;
  noise_map.resize({n_y, n_x});
  const std::span<float> noise_map_span(noise_map.data(), noise_map.size());
  float rms_floor = 0.F;
  const plane_lot::detail::NoiseTerms noise_terms{.selfnoise_offset = selfnoise_span,
                                                  .selfnoise_scale = band.selfnoise_scale_factor,
                                                  .dde_noise = dde_span,
                                                  .dde_scale = config.ddenoise_scaling_factor};
  if (config.use_rms_noise_estimator)
  {
    // make_noise_map(method='std'): pixels below the map's own median are raised to it.
    const auto &rms = compute_rms_noise_map(scratch, plane, config.boxsize);
    rms_floor = detail::median::radix_median_of({rms.data(), rms.size()}, scratch.radix_histogram);
    plane_lot::detail::combine_noise_map_rms({rms.data(), rms.size()}, rms_floor, noise_terms, noise_map_span);
  }
  else
  {
    plane_lot::detail::combine_noise_map_constant(noise_global_mad(), noise_terms, noise_map_span);
  }
  const float median_noise =
      detail::median::radix_median_of({noise_map.data(), noise_map.size()}, scratch.radix_histogram);
  return {median_noise, rms_floor};
}

/**
 * \brief The per-island quantities that the detection record needs besides the peak, the island size and the noise
 *        maps.
 */
struct IslandStatistics
{
  float flux;
  float signal_to_noise_extended_box;
  float beam_chi2;
  double rms; ///< standard deviation of the donut around the island, 0 when it is empty
  float lmad; ///< scaled median absolute value of the donut, 0 when it is empty
  float boost;
};

/**
 * \brief Stamp statistics of island `label` (1 based) of `scratch.islands`, around its peak pixel in `scratch.plane`.
 *
 * \param scratch  [in,out] holds the plane and the islands, and the stamp buffers
 * \param config   the run-level configuration
 * \param beam     the beam of the band
 * \param label    1-based label of the island
 * \return the island's statistics
 */
IslandStatistics island_statistics(ProcessBandScratch &scratch, const PlaneConfig &config, const BeamKernel &beam,
                                   islands::IslandLabel label)
{
  const auto &plane = scratch.plane;
  const auto &islands = scratch.islands;
  const size_t n_y = plane.shape(0);
  const size_t n_x = plane.shape(1);
  const std::int32_t radius = config.boxsize / 2;
  const std::int32_t beam_kernel_halfsize = beam.halfsize;

  const auto &island = islands.peak_per_label[label - 1];
  const auto peak_y = static_cast<std::int32_t>(island.coordinates.first);
  const auto peak_x = static_cast<std::int32_t>(island.coordinates.second);

  auto &sub_image = scratch.stamp;
  const auto width = static_cast<size_t>(2 * radius + 1);
  sub_image.resize({width, width});
  plane_lot::detail::stamp_extract({plane.data(), plane.size()}, n_y, n_x, peak_y, peak_x, radius,
                                   {sub_image.data(), sub_image.size()});
  plane_lot::detail::stamp_zero_inner_box({sub_image.data(), sub_image.size()}, radius, config.inner_boxsize);
  const float extreme = plane_lot::detail::stamp_abs_extreme({sub_image.data(), sub_image.size()});
  const auto adjacent_noise = extreme / config.max_to_std_ratio_value();

  const auto flux = plane(island.coordinates.first, island.coordinates.second);
  const auto signal_to_noise_extended_box = adjacent_noise != 0.F ? flux / adjacent_noise : 0.F;

  float beam_chi2_value = 0.F;
  if (beam.kernel.has_value())
  {
    auto &beam_sub_image = scratch.beam_stamp;
    const auto beam_width = static_cast<size_t>(2 * beam_kernel_halfsize + 1);
    beam_sub_image.resize({beam_width, beam_width});
    plane_lot::detail::stamp_extract({plane.data(), plane.size()}, n_y, n_x, peak_y, peak_x, beam_kernel_halfsize,
                                     {beam_sub_image.data(), beam_sub_image.size()});

    beam_chi2_value = plane_lot::detail::stamp_beam_chi2({beam_sub_image.data(), beam_sub_image.size()},
                                                         {beam.kernel->data(), beam.kernel->size()},
                                                         beam_kernel_halfsize, adjacent_noise);
  }

  const auto donut = plane_lot::detail::stamp_donut_stats({sub_image.data(), sub_image.size()}, radius, scratch.donut,
                                                          scratch.radix_histogram);
  const auto rms = donut.stddev;
  const auto lmad = donut.lmad;

  float boost_value = 0.F;
  if (config.baseline_flux.has_value())
  {
    boost_value = breifast::islands::island_boost({islands.labels.data(), islands.labels.size()},
                                                  {config.baseline_flux->data(), config.baseline_flux->size()}, n_x,
                                                  island, label, flux);
  }

  return {flux, signal_to_noise_extended_box, beam_chi2_value, rms, lmad, boost_value};
}
} // namespace

inline void process_band(ProcessBandScratch &scratch, PlaneBatchItem &item, const PlaneBatchGroup &group,
                         const BandSlice &band, const PlaneConfig &config, std::span<const float> snr_cutoff_plane,
                         std::span<const float> flux_cutoff_plane, ProcessPlaneResult &result)
{
  if (!xt::any(xt::view(item.nonzero_channels, band.xrange())))
  {
    return;
  }

  const size_t n_y = item.stokes_cube.shape(1);
  const size_t n_x = item.stokes_cube.shape(2);
  const auto n_pixels = n_y * n_x;
  BREIFAST_CHECK(band.start >= 0 && static_cast<size_t>(band.stop) <= item.stokes_cube.shape(0),
                 "the band is inside the channels of the cube (validate_plane_inputs)");

  // Masking
  auto &image_mask = scratch.image_mask;
  BREIFAST_CHECK(group.accept_mask.shape(1) == n_y && group.accept_mask.shape(2) == n_x,
                 "the accept mask has the plane shape (validate_plane_inputs)");
  image_mask.resize({n_y, n_x});
  if (!plane_lot::detail::or_accept_masks(std::span<const bool>(group.accept_mask.data(), group.accept_mask.size()),
                                          n_pixels, n_pixels, band.start, band.stop,
                                          std::span<bool>(image_mask.data(), image_mask.size())))
  {
    return;
  }

  const auto scalars = band_scalars(item, band);
  band_plane(scratch, item, group, band, config, scalars);
  auto &plane = scratch.plane;

  std::optional<float> global_mad_cache;
  const auto noise_global_mad = [&]()
  {
    if (!global_mad_cache)
    {
      global_mad_cache =
          detail::median::radix_median_of_abs({plane.data(), plane.size()}, scratch.radix_histogram) * 1.4826F;
    }
    return *global_mad_cache;
  };
  const auto noise = noise_stage(scratch, group, band, config, noise_global_mad);
  auto &noise_map = scratch.noise_map;
  const float median_noise = noise.median_noise;

  result.median_noises.push_back(median_noise);

  compute_snr_and_apply_filters(scratch, plane, noise_map, median_noise, snr_cutoff_plane, flux_cutoff_plane,
                                image_mask, config, result);
  if (band.size() == 1 && item.nonzero_channels.size() > 1)
  {
    std::copy_n(scratch.snr.data(), n_pixels, item.stokes_cube.data() + band.start * n_pixels);
  }
  if (!plane_lot::detail::any_true(image_mask.data(), image_mask.size()))
  {
    return;
  }

  const auto beam = beam_kernel_for_band(item, band, config);

  breifast::islands::label_islands(scratch.islands, image_mask, scratch.snr, noise_map);

  const auto &islands = scratch.islands;

  auto &detection_arrays = result.detections;
  detection_arrays.reserve(result.detections.size() + scratch.islands.peak_per_label.size());
  for (islands::IslandLabel label = 1; label <= islands.peak_per_label.size(); ++label)
  {
    const auto &island = islands.peak_per_label[label - 1];
    const auto statistics = island_statistics(scratch, config, beam, label);
    const auto flux = statistics.flux;
    const auto rms = statistics.rms;
    const auto lmad = statistics.lmad;

    const float noisemap0_at_peak =
        config.use_rms_noise_estimator
            ? std::max(scratch.windows_sums(island.coordinates.first, island.coordinates.second), noise.rms_floor)
            : noise_global_mad();

    detection_arrays.add(island.coordinates.first, island.coordinates.second, island.island_size, item.stokes_label,
                         band.label, flux, island.local_noise, island.local_noise / median_noise, island.value,
                         rms != 0.F ? static_cast<float>(flux / rms) : 0.F, statistics.signal_to_noise_extended_box,
                         lmad != 0.F ? flux / lmad : 0.F, flux / noise_global_mad(),
                         group.selfnoise_raw(island.coordinates.first, island.coordinates.second),
                         noise_map(island.coordinates.first, island.coordinates.second) / noisemap0_at_peak,
                         statistics.beam_chi2, statistics.boost);
  }
}

SpectralVarianceStats compute_spectral_variance_stats(const PlaneBatchItem &item, const PlaneBatchGroup &group,
                                                      const PlaneConfig &config)
{
  SpectralVarianceStats stats;
  const auto n_y = item.stokes_cube.shape(1);
  const auto n_x = item.stokes_cube.shape(2);

  stats.sum_pow2.resize({n_y, n_x});
  stats.sum_pow3.resize({n_y, n_x});
  stats.sum_pow4.resize({n_y, n_x});

  plane_lot::detail::spectral_variance_moments({item.stokes_cube.data(), item.stokes_cube.size()}, n_y * n_x,
                                               {item.nonzero_channels.data(), item.nonzero_channels.size()}, n_y * n_x,
                                               {stats.sum_pow2.data(), stats.sum_pow2.size()},
                                               {stats.sum_pow3.data(), stats.sum_pow3.size()},
                                               {stats.sum_pow4.data(), stats.sum_pow4.size()});

  stats.nonzero_channels_mask = item.nonzero_channels;

  return stats;
}

ProcessPlaneResult process_plane(ProcessBandScratch &scratch, const PlaneConfig &config, PlaneBatchItem &item,
                                 const PlaneBatchGroup &group, const BandCutoffPlanes &cutoffs)
{
  const auto band_plane_of = [](const std::vector<std::vector<float>> &planes, size_t i_band)
  { return planes.empty() ? std::span<const float>() : std::span<const float>(planes[i_band]); };

  ProcessPlaneResult result;
  // the bands in reverse order
  for (size_t i_band = config.band_slices.size(); i_band-- > 0;)
  {
    process_band(scratch, item, group, config.band_slices[i_band], config, band_plane_of(cutoffs.snr, i_band),
                 band_plane_of(cutoffs.flux, i_band), result);
  }
  if (item.nonzero_channels.size() > 1)
  {
    result.variance_stats = compute_spectral_variance_stats(item, group, config);
  }

  return result;
}

ProcessPlaneResult process_plane(ProcessBandScratch &scratch, const PlaneConfig &config, PlaneBatchItem &item,
                                 const PlaneBatchGroup &group)
{
  return process_plane(scratch, config, item, group, average_cutoffs_over_bands(group, config));
}

std::vector<ProcessPlaneResult> run_batch_core(std::vector<PlaneBatchItem> &items,
                                               const std::vector<PlaneBatchGroup> &groups, const PlaneConfig &config,
                                               int num_threads)
{
  validate_plane_inputs(items, groups, config);
  std::vector<ProcessPlaneResult> results(items.size());

  // The cutoff maps are the same for every plane of a group: averaged over each band once.
  std::vector<BandCutoffPlanes> cutoffs(groups.size());
  for (size_t i_group = 0; i_group < groups.size(); ++i_group)
  {
    cutoffs[i_group] = average_cutoffs_over_bands(groups[i_group], config);
  }

  // One scratch buffer set per worker thread, reused across every item that thread processes.
  static tbb::enumerable_thread_specific<ProcessBandScratch> scratches;

  numa_parallel_for(items.size(), num_threads,
                    [&](size_t begin, size_t end)
                    {
                      auto &scratch = scratches.local();
                      for (size_t index = begin; index != end; ++index)
                      {
                        auto &item = items[index];
                        results[index] =
                            process_plane(scratch, config, item, groups[item.group_index], cutoffs[item.group_index]);
                      }
                    });

  return results;
}

void SpectronPlaneResult::add(const Detection &detection)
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

namespace
{
/**
 * \brief All the elements of a (band, y, x) array of `n_bands` bands, `band_stride` apart (0 for one shared plane).
 */
template <typename T>
std::span<const T> band_span(const T *data, std::ptrdiff_t band_stride, std::int32_t n_bands, size_t n_pixels)
{
  return {data, static_cast<size_t>(n_bands - 1) * static_cast<size_t>(band_stride) + n_pixels};
}

/**
 * \brief The image of one band slice into `plane`, and the OR of its usable channels' accept masks into `mask`.
 *
 * A single-band slice is its channel; a multi-band one the weighted mean of its usable channels. The slice is skipped
 * when no pixel is accepted or the image is all zeros, checked before the mean subtraction as procres does. With
 * subtract_mean, the mean over the usable channels of the mean images is subtracted, and a single-band slice's
 * channel in the cube gets the result (in procres that image is the cube's channel).
 *
 * \param config   the run's settings (nfreq, subtract_mean)
 * \param in       the plane's inputs; [in,out] a single-band slice's channel gets the mean-subtracted image
 * \param slice    the band slice
 * \param usable   one flag per channel
 * \param n_used   number of usable channels in the slice
 * \param sumww    sum of their weights
 * \param plane    [out] `[n_pixels]` the slice's image
 * \param mask     [out] `[n_pixels]` the accept mask
 * \param mean     [out] `[n_pixels]` workspace for the mean image of a multi-band slice
 * \return false when the slice is skipped
 */
bool slice_image(const SpectronConfig &config, SpectronPlaneInputs &in, const SpectronConfig::Slice &slice,
                 std::span<const bool> usable, std::int32_t n_used, float sumww, std::span<float> plane,
                 std::span<bool> mask, std::span<float> mean)
{
  const size_t n_pixels = plane.size();
  const bool single = slice.stop - slice.start == 1;
  float *const channel = in.cube + slice.start * in.cube_band_stride;
  if (single)
  {
    std::copy_n(channel, n_pixels, plane.data());
  }
  else
  {
    plane_lot::detail::weighted_band_image(band_span<float>(in.cube, in.cube_band_stride, config.nfreq, n_pixels),
                                           in.cube_band_stride, in.weights, {}, 0, n_pixels, slice.start, slice.stop,
                                           1.F / sumww, 1.F / static_cast<float>(n_used), plane, usable);
  }
  const auto accept_mask = band_span(reinterpret_cast<const bool *>(in.accept_mask.data), in.accept_mask.band_stride,
                                     config.nfreq, n_pixels);
  const bool any_accepted = plane_lot::detail::or_accept_masks(accept_mask, in.accept_mask.band_stride, n_pixels,
                                                               slice.start, slice.stop, mask, usable);
  if (!any_accepted || std::ranges::all_of(plane, [](float v) { return v == 0.F; }))
  {
    return false;
  }
  if (config.subtract_mean && single)
  {
    // the mean of one channel is that channel
    plane_lot::detail::subtract_into({in.mean_image.plane(slice.start), n_pixels}, plane);
    std::copy_n(plane.data(), n_pixels, channel);
  }
  else if (config.subtract_mean)
  {
    plane_lot::detail::band_mean<float>(
        band_span(in.mean_image.data, in.mean_image.band_stride, config.nfreq, n_pixels), in.mean_image.band_stride,
        usable, n_pixels, slice.start, slice.stop, mean);
    plane_lot::detail::subtract_into(mean, plane);
  }
  return true;
}

/**
 * \brief Calls `add(begin, end)` on every chunk of the pixels, each under its own lock.
 *
 * The pixels `[0, n_pixels)` are cut into `locks.size()` chunks; chunk i is added to under `locks[i]`, so that planes
 * adding at the same time work on different chunks.
 *
 * \param locks     one lock per chunk; a single lock adds every pixel at once
 * \param n_pixels  number of pixels
 * \param add       `add(begin, end)` adds pixels `[begin, end)`; chunk 0 starts at `begin == 0`
 */
template <typename Add> void add_by_chunks(std::span<std::mutex> locks, const size_t n_pixels, Add add)
{
  const size_t n_chunks = locks.size();
  for (size_t chunk = 0; chunk < n_chunks; ++chunk)
  {
    const std::lock_guard<std::mutex> guard(locks[chunk]);
    add(chunk * n_pixels / n_chunks, (chunk + 1) * n_pixels / n_chunks);
  }
}

/**
 * \brief The base noise and the median of a spectron slice's noise map.
 */
struct SpectronNoise
{
  float global_mad = 0.F; ///< 1.4826 * nanmedian(|plane|): sigma_gmad's noise, and the base noise in the MAD mode
  float rms_floor = 0.F;  ///< median of the rms map, which raises its lower pixels; 0 in the MAD mode
  float median = 0.F;     ///< nanmedian of the noise map
};

/**
 * \brief The terms of the pixels [begin, end) of `terms`: each per-pixel map is cut to them, an empty map stays empty.
 */
plane_lot::detail::NoiseTerms noise_terms_of_chunk(const plane_lot::detail::NoiseTerms &terms, const size_t begin,
                                                   const size_t end)
{
  const auto cut = [&](std::span<const float> map) { return map.empty() ? map : map.subspan(begin, end - begin); };
  plane_lot::detail::NoiseTerms chunk = terms;
  chunk.selfnoise_offset = cut(terms.selfnoise_offset);
  chunk.dde_noise = cut(terms.dde_noise);
  chunk.model = cut(terms.model);
  chunk.scale = cut(terms.scale);
  if (!terms.band_models.empty())
  {
    chunk.band_models = terms.band_models.subspan(begin); // the bands stay band_models_stride apart
  }
  return chunk;
}

/**
 * \brief The noise map of one band slice into `scratch.noise_map`, from the slice's image in `scratch.plane`.
 *
 * \param scratch  [in,out] `scratch.plane` is read, `scratch.noise_map` is written
 * \param config   the run's settings
 * \param in       the plane's inputs; [in,out] pb_ivar
 * \param slice    the band slice
 * \param usable   one flag per channel
 * \param sums     [in,out] the plane's inverse-variance sums (single-band slices of a multi-band cube), or nullopt
 * \return the base noise and the median of the noise map
 */
SpectronNoise spectron_noise_stage(ProcessBandScratch &scratch, const SpectronConfig &config, SpectronPlaneInputs &in,
                                   const SpectronConfig::Slice &slice, std::span<const bool> usable,
                                   const std::optional<plane_lot::detail::InverseVarianceSums> &sums)
{
  const auto &plane = scratch.plane;
  const size_t n_pixels = plane.size();
  const std::int32_t n_bands = slice.stop - slice.start;

  const float bandwidth = plane_lot::detail::usable_band_sum(in.chanwidth, usable, slice.start, slice.stop);
  plane_lot::detail::NoiseTerms terms{.selfnoise_offset = {in.selfnoise_offset, n_pixels},
                                      .selfnoise_scale =
                                          config.selfnoise_bandwidth_scaling ? config.full_bandwidth / bandwidth : 1.F,
                                      .dde_noise = {in.dde_noise, n_pixels},
                                      .dde_scale = static_cast<float>(config.ddenoise_scaling_factor),
                                      .noise_floor_excess = config.noise_floor_excess};
  std::vector<double> band_coefficients;
  if (in.nm_noise_band)
  {
    band_coefficients.resize(static_cast<size_t>(n_bands));
    plane_lot::detail::band_model_coefficients(in.weights, usable, slice.start, slice.stop, band_coefficients);
    terms.band_models = band_span(in.nm_noise_band.plane(slice.start), in.nm_noise_band.band_stride, n_bands, n_pixels);
    terms.band_models_stride = static_cast<size_t>(in.nm_noise_band.band_stride);
    terms.band_coefficients = band_coefficients;
  }
  else
  {
    terms.model = {in.nm_noise, n_pixels};
  }
  if (in.noise_scale_sqrt != nullptr)
  {
    terms.scale = {in.noise_scale_sqrt, n_pixels};
  }

  SpectronNoise noise;
  noise.global_mad =
      detail::median::radix_nanmedian_of_abs({plane.data(), n_pixels}, scratch.radix_histogram) * 1.4826F;
  auto &noise_map = scratch.noise_map;
  noise_map.resize(plane.shape());
  const std::span<float> noise_map_span(noise_map.data(), n_pixels);
  const bool rms_estimator = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  std::span<const float> rms;
  if (rms_estimator)
  {
    const auto &rms_map = compute_rms_noise_map(scratch, plane, config.boxsize);
    rms = {rms_map.data(), rms_map.size()};
    noise.rms_floor = detail::median::radix_median_of(rms, scratch.radix_histogram);
  }
  // the noise map of the pixels [begin, end), adding to `chunk_sums`
  const auto combine =
      [&](size_t begin, size_t end, const std::optional<plane_lot::detail::InverseVarianceSums> &chunk_sums)
  {
    const size_t n = end - begin;
    const auto chunk_terms = noise_terms_of_chunk(terms, begin, end);
    if (rms_estimator)
    {
      plane_lot::detail::combine_noise_map_rms(rms.subspan(begin, n), noise.rms_floor, chunk_terms,
                                               noise_map_span.subspan(begin, n), chunk_sums);
    }
    else
    {
      plane_lot::detail::combine_noise_map_constant(noise.global_mad, chunk_terms, noise_map_span.subspan(begin, n),
                                                    chunk_sums);
    }
  };

  if (sums && in.pb_ivar != nullptr)
  {
    // each chunk's inverse variance is computed into scratch.band_iv, then added into pb_ivar under the chunk's lock
    double *const channel_ivar = in.pb_ivar + static_cast<size_t>(slice.start) * n_pixels;
    const size_t n_chunks = in.pb_ivar_locks.size();
    scratch.band_iv.resize((n_pixels + n_chunks - 1) / n_chunks);
    for (size_t chunk = 0; chunk < n_chunks; ++chunk)
    {
      const size_t begin = chunk * n_pixels / n_chunks;
      const size_t n = (chunk + 1) * n_pixels / n_chunks - begin;
      const std::span<double> band_iv(scratch.band_iv.data(), n);
      combine(begin, begin + n,
              plane_lot::detail::InverseVarianceSums{sums->inverse_variance.subspan(begin, n),
                                                     sums->model_excess.subspan(begin, n), band_iv});
      const std::lock_guard<std::mutex> guard(in.pb_ivar_locks[chunk]);
      plane_lot::detail::add_into(band_iv, {channel_ivar + begin, n});
    }
  }
  else
  {
    combine(0, n_pixels, sums);
  }

  noise.median = detail::median::radix_nanmedian_of({noise_map.data(), n_pixels}, scratch.radix_histogram);
  return noise;
}

/**
 * \brief The SNR of a slice into `scratch.snr`, and the filter cascade of snr_and_filters() on `scratch.image_mask`.
 *
 * The cutoff maps are averaged over the usable bands of the slice in double, then rounded to float. The final mask
 * keeps the pixels with `|snr| >= threshold`.
 *
 * \param scratch       [in,out] `plane` and `noise_map` are read, `image_mask` is refined, `snr` is written;
 *                      `snr_cutoff` and `flux_cutoff` are working buffers
 * \param config        the run's settings
 * \param in            the plane's inputs, providing the cutoff maps
 * \param slice         the band slice
 * \param usable        one flag per channel
 * \param median_noise  median of the noise map, which scales reject_noise_threshold
 * \param threshold     the final mask's threshold
 * \param histograms    [in,out] the plane's three histograms, added to
 * \return min and max SNR of the pixels that pass the cascade before the threshold; +inf and lowest when none does
 */
common::SnrFilterSummary spectron_snr_stage(ProcessBandScratch &scratch, const SpectronConfig &config,
                                            const SpectronPlaneInputs &in, const SpectronConfig::Slice &slice,
                                            std::span<const bool> usable, float median_noise, float threshold,
                                            std::array<std::span<std::int64_t>, 3> histograms)
{
  const size_t n_pixels = scratch.plane.size();

  // a cutoff map averaged over the usable bands of the slice, rounded to float; empty without the map. A single-band
  // slice reads its channel: the mean of one channel is that channel.
  const auto cutoff_plane = [&](const BandArray<float> &cutoff, std::vector<float> &out) -> std::span<const float>
  {
    if (!cutoff)
    {
      return {};
    }
    if (slice.stop - slice.start == 1)
    {
      return {cutoff.plane(slice.start), n_pixels};
    }
    out.resize(n_pixels);
    plane_lot::detail::band_mean<float>(band_span(cutoff.data, cutoff.band_stride, config.nfreq, n_pixels),
                                        cutoff.band_stride, usable, n_pixels, slice.start, slice.stop, out);
    return out;
  };
  const auto snr_cutoff = cutoff_plane(in.snr_cutoff, scratch.snr_cutoff);
  const auto flux_cutoff = cutoff_plane(in.flux_cutoff, scratch.flux_cutoff);

  const plane_lot::detail::SnrFilterParams params{.median_noise = median_noise,
                                                  .max_sigma_bin = config.max_sigma_bin,
                                                  .histogram_detail = config.histogram_detail,
                                                  .reject_noise_threshold =
                                                      static_cast<float>(config.reject_noise_threshold),
                                                  .threshold = threshold};
  scratch.snr.resize(scratch.plane.shape());
  return plane_lot::detail::snr_and_filters({scratch.plane.data(), n_pixels}, {scratch.noise_map.data(), n_pixels},
                                            snr_cutoff, flux_cutoff, params, {scratch.snr.data(), n_pixels},
                                            {scratch.image_mask.data(), n_pixels}, histograms);
}

/**
 * \brief The peak of each island above the nominal threshold, for the tail calibration, in label order under the
 *        slice's label.
 *
 * \param scratch  [in,out] `snr` and `image_mask` are read; `nominal_mask` and `islands` are overwritten
 * \param config   the run's settings, providing the nominal threshold
 * \param slice    the band slice
 * \param out      [in,out] the plane's result; one entry is appended when an island is found
 */
void spectron_nominal_peaks(ProcessBandScratch &scratch, const SpectronConfig &config,
                            const SpectronConfig::Slice &slice, SpectronPlaneResult &out)
{
  const size_t n_pixels = scratch.snr.size();
  scratch.nominal_mask.resize(scratch.snr.shape());
  plane_lot::detail::threshold_mask({scratch.snr.data(), n_pixels}, {scratch.image_mask.data(), n_pixels},
                                    static_cast<float>(config.threshold), {scratch.nominal_mask.data(), n_pixels});
  islands::label_islands(scratch.islands, scratch.nominal_mask, scratch.snr, scratch.noise_map);
  const auto &peaks = scratch.islands.peak_per_label;
  if (peaks.empty())
  {
    return;
  }
  std::vector<SpectronPlaneResult::NominalPeak> slice_peaks;
  slice_peaks.reserve(peaks.size());
  for (const auto &peak : peaks)
  {
    slice_peaks.push_back({peak.value, peak.coordinates.first, peak.coordinates.second});
  }
  out.nominal_peaks.emplace_back(slice.label, std::move(slice_peaks));
}

/**
 * \brief The detection islands of a slice into `scratch.islands`, and the island count of each flood cell.
 *
 * `scratch.image_mask` is cut at the slice threshold first, in place.
 *
 * \param scratch    [in,out] `snr` and `noise_map` are read; `image_mask` is cut, `islands` is overwritten
 * \param config     the run's settings
 * \param threshold  the slice's detection threshold
 * \param out        [in,out] the plane's result; flood_dropped_cells is added to
 * \return the island count of each `flood_cell_size` cell, row major; empty when the flood cap is off or the slice
 *         has at most `flood_cell_max` islands
 */
std::vector<std::int32_t> spectron_detection_islands(ProcessBandScratch &scratch, const SpectronConfig &config,
                                                     float threshold, SpectronPlaneResult &out)
{
  const size_t n_pixels = scratch.snr.size();
  plane_lot::detail::threshold_mask({scratch.snr.data(), n_pixels}, {scratch.image_mask.data(), n_pixels}, threshold,
                                    {scratch.image_mask.data(), n_pixels});
  islands::label_islands(scratch.islands, scratch.image_mask, scratch.snr, scratch.noise_map);

  const auto &peaks = scratch.islands.peak_per_label;
  std::vector<std::int32_t> cell_counts;
  if (config.flood_cell_max > 0 && config.flood_cell_size > 0 &&
      peaks.size() > static_cast<size_t>(config.flood_cell_max))
  {
    const auto cell_size = static_cast<size_t>(config.flood_cell_size);
    const auto n_y = static_cast<size_t>(config.ny);
    const auto n_x = static_cast<size_t>(config.nx);
    cell_counts.resize(((n_y + cell_size - 1) / cell_size) * ((n_x + cell_size - 1) / cell_size));
    out.flood_dropped_cells +=
        static_cast<std::int32_t>(islands::count_islands_per_cell(peaks, n_x, cell_size, config.flood_cell_max, cell_counts));
  }
  return cell_counts;
}

/**
 * \brief An island kept as a detection: its flooded tag and the spread of the donut around its peak.
 */
struct SpectronKeptIsland
{
  bool flooded = false;
  plane_lot::detail::DonutStats donut;
};

/**
 * \brief The `2 radius + 1` square stamp of `plane` around (y, x), into `buffer`.
 *
 * \param buffer  [out] resized to the stamp and filled with it
 * \param plane   the plane
 * \param y       row of the stamp centre
 * \param x       column of the stamp centre
 * \param radius  stamp half-width
 * \return a view of `buffer`
 */
std::span<float> plane_stamp(xt::xtensor<float, 2> &buffer, const xt::xtensor<float, 2> &plane, std::int32_t y,
                             std::int32_t x, std::int32_t radius)
{
  const auto width = static_cast<size_t>(2 * radius + 1);
  buffer.resize({width, width});
  const std::span<float> stamp(buffer.data(), buffer.size());
  plane_lot::detail::stamp_extract({plane.data(), plane.size()}, plane.shape(0), plane.shape(1), y, x, radius, stamp);
  return stamp;
}

/**
 * \brief Whether a detection island is kept, after the flood cap, the edge margin and the min_sigma_rms cut.
 *
 * - **Flood cap.** An island in a flooded cell is dropped. It is tagged instead when the cell holds at most
 *   `flood_cell_hard` islands.
 * - **Edge margin.** An island whose peak lies within `edge_margin` of the border is dropped.
 * - **min_sigma_rms.** The cut compares |peak flux| with the rms of the donut around the peak. The donut is the
 *   `boxsize` stamp around the peak with its inner box zeroed.
 *
 * \param scratch      [in,out] `plane` is read; `donut` and `radix_histogram` are overwritten
 * \param config       the run's settings
 * \param peak         the island, from label_islands()
 * \param cell_counts  the flood cells' island counts, from spectron_detection_islands()
 * \param out          [in,out] the plane's result; the drop counters are added to
 * \return the kept island, or nullopt when it is dropped
 */
std::optional<SpectronKeptIsland> spectron_keep_island(ProcessBandScratch &scratch, const SpectronConfig &config,
                                                       const islands::IslandLabels::PeakInfo &peak,
                                                       std::span<const std::int32_t> cell_counts,
                                                       SpectronPlaneResult &out)
{
  const auto n_y = static_cast<size_t>(config.ny);
  const auto n_x = static_cast<size_t>(config.nx);
  SpectronKeptIsland kept;

  if (!cell_counts.empty())
  {
    const auto status =
        islands::island_flood_status(peak, cell_counts, n_x, static_cast<size_t>(config.flood_cell_size),
                                     config.flood_cell_max, config.flood_cell_hard);
    if (status == islands::FloodStatus::dropped)
    {
      ++out.flood_dropped_islands;
      return std::nullopt;
    }
    kept.flooded = status == islands::FloodStatus::tagged;
  }

  if (islands::peak_near_edge(peak, n_y, n_x, config.edge_margin))
  {
    ++out.edge_dropped;
    return std::nullopt;
  }

  const size_t y = peak.coordinates.first;
  const size_t x = peak.coordinates.second;
  const std::int32_t radius = config.boxsize / 2;
  kept.donut = plane_lot::detail::window_donut_stats({scratch.plane.data(), scratch.plane.size()}, n_y, n_x,
                                                     static_cast<std::int32_t>(y), static_cast<std::int32_t>(x), radius,
                                                     config.inner_boxsize, scratch.donut, scratch.radix_histogram);

  const float peak_flux = scratch.plane(y, x);
  if (config.min_sigma_rms != 0. && kept.donut.stddev != 0. &&
      std::abs(static_cast<double>(peak_flux)) / kept.donut.stddev < config.min_sigma_rms)
  {
    ++out.rms_dropped;
    return std::nullopt;
  }
  return kept;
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
SpectronBeamAxes spectron_beam_axes(const SpectronConfig &config, const SpectronPlaneInputs &in,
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
 * \brief The beam of a band slice, the same for all its detections.
 */
struct SpectronSliceBeam
{
  std::int32_t halfsize = 0;                              ///< beam kernel half-width
  std::span<const float> kernel;                          ///< the fixed kernel, or scratch.beam_kernel
  std::optional<plane_lot::detail::PsfStampGeometry> psf; ///< nullopt without beam_size
  double dipole_radius = 0.;                              ///< max(dipole_radius * bmaj, 2); 0 without dipole test
};

/**
 * \brief The beam kernel, PSF-shape geometry and dipole radius of a band slice.
 *
 * \param scratch  [out] `beam_kernel` receives the slice's kernel when there is no fixed beam
 * \param config   the run's settings
 * \param in       the plane's inputs, providing the per-band beam axes and weights
 * \param slice    the band slice
 * \param usable   one flag per channel
 * \param n_used   number of usable channels in the slice
 * \param sumww    sum of the weights of the slice's usable channels
 * \return the slice's beam; empty without beam_size
 */
SpectronSliceBeam spectron_slice_beam(ProcessBandScratch &scratch, const SpectronConfig &config,
                                      const SpectronPlaneInputs &in, const SpectronConfig::Slice &slice,
                                      std::span<const bool> usable, std::int32_t n_used, float sumww)
{
  SpectronSliceBeam beam;
  if (!config.beam_size)
  {
    return beam;
  }
  const auto axes = spectron_beam_axes(config, in, slice, usable, n_used, sumww);
  if (config.fixed_beam)
  {
    beam.halfsize = config.fixed_halfsize;
    beam.kernel = config.fixed_kernel;
  }
  else
  {
    beam.halfsize = static_cast<std::int32_t>(std::nearbyint(axes.bmaj * 3.F)) + 1;
    scratch.beam_kernel = build_gaussian_beam_kernel(beam.halfsize, axes.sigma_major, axes.sigma_minor, axes.rotation);
    beam.kernel = {scratch.beam_kernel.data(), scratch.beam_kernel.size()};
  }
  const std::int32_t pad = std::max(beam.halfsize, config.boxsize / 2 + 1);
  beam.psf = plane_lot::detail::build_psf_stamp_geometry(axes.sigma_major, axes.sigma_minor, axes.rotation, pad);
  if (!config.dip_x.empty())
  {
    beam.dipole_radius = std::max(config.dipole_radius * axes.bmaj, 2.0);
  }
  return beam;
}

/**
 * \brief Reduced chi2 of the beam fit and PSF shape of one detection.
 */
struct SpectronBeamFit
{
  float chi2 = 0.F;
  plane_lot::detail::PsfShape psf{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::quiet_NaN()};
};

/**
 * \brief Fits the slice's beam to a detection and measures its PSF shape.
 *
 * \param scratch         [in,out] `plane` and `islands` are read; the beam and PSF stamps are overwritten
 * \param beam            the slice's beam, from spectron_slice_beam()
 * \param peak            the island, from label_islands()
 * \param label           the island's label, 1 based
 * \param flux            plane value at the peak
 * \param adjacent_noise  noise estimate of the donut, normalises the chi2
 * \return the fit; 0 and NaNs without beam_size
 */
SpectronBeamFit spectron_beam_fit(ProcessBandScratch &scratch, const SpectronSliceBeam &beam,
                                  const islands::IslandLabels::PeakInfo &peak, islands::IslandLabel label, float flux,
                                  float adjacent_noise)
{
  SpectronBeamFit fit;
  if (!beam.psf)
  {
    return fit;
  }
  const auto &plane = scratch.plane;
  const auto y = static_cast<std::int32_t>(peak.coordinates.first);
  const auto x = static_cast<std::int32_t>(peak.coordinates.second);
  const auto beam_stamp = plane_stamp(scratch.beam_stamp, plane, y, x, beam.halfsize);
  fit.chi2 = plane_lot::detail::stamp_beam_chi2(beam_stamp, beam.kernel, beam.halfsize, adjacent_noise);

  const auto psf_stamp = plane_stamp(scratch.psf_stamp, plane, y, x, beam.psf->radius);
  scratch.psf_distance.resize(psf_stamp.size());
  const auto &labels = scratch.islands.labels;
  fit.psf = plane_lot::detail::stamp_psf_shape(psf_stamp, {labels.data(), labels.size()}, plane.shape(0),
                                               plane.shape(1), y, x, label, flux, *beam.psf, scratch.psf_distance);
  return fit;
}

/**
 * \brief Measures a kept detection island into `out`, and sets its pixels of `scratch.snr` to its snr_extended_box.
 *
 * \param scratch     [in,out] `plane`, `islands`, `noise_map` and `windows_sums` (the rms) are read; `snr` is
 *                    written; the beam and PSF stamps are overwritten
 * \param config      the run's settings
 * \param in          the plane's inputs, providing selfnoise and baseline_flux
 * \param slice       the band slice
 * \param noise       the slice's noise, from spectron_noise_stage()
 * \param beam        the slice's beam, from spectron_slice_beam()
 * \param max_to_std  max_to_std_ratio() of the donut box
 * \param label       the island's label, 1 based
 * \param kept        the island's flood tag and donut stats, from spectron_keep_island()
 * \param out         [in,out] the plane's result; one detection is added
 */
void spectron_measure_island(ProcessBandScratch &scratch, const SpectronConfig &config, const SpectronPlaneInputs &in,
                             const SpectronConfig::Slice &slice, const SpectronNoise &noise,
                             const SpectronSliceBeam &beam, float max_to_std, islands::IslandLabel label,
                             const SpectronKeptIsland &kept, SpectronPlaneResult &out)
{
  const auto &plane = scratch.plane;
  const size_t n_y = plane.shape(0);
  const size_t n_x = plane.shape(1);
  const std::span<const islands::IslandLabel> labels(scratch.islands.labels.data(), scratch.islands.labels.size());
  const auto &peak = scratch.islands.peak_per_label[label - 1];
  const size_t y = peak.coordinates.first;
  const size_t x = peak.coordinates.second;
  const float flux = plane(y, x);

  // the donut's extreme, NaN when the donut has a NaN pixel
  const float extreme = kept.donut.has_nan ? std::numeric_limits<float>::quiet_NaN() : kept.donut.extreme;
  const float adjacent_noise = extreme / max_to_std;
  const float snr_extended_box = adjacent_noise != 0.F ? flux / adjacent_noise : 0.F;
  islands::fill_island(labels, n_x, peak, label, snr_extended_box, {scratch.snr.data(), scratch.snr.size()});

  const float donut_rms = static_cast<float>(kept.donut.stddev);
  const bool rms_mode = config.noise_estimator == SpectronConfig::NoiseEstimator::rms;
  const float base_noise = rms_mode ? scratch.windows_sums(y, x) : noise.global_mad;
  const auto beam_fit = spectron_beam_fit(scratch, beam, peak, label, flux, adjacent_noise);

  islands::DipoleMeasure dipole;
  if (beam.dipole_radius > 0.)
  {
    dipole = islands::island_dipole({plane.data(), plane.size()}, n_y, n_x, static_cast<std::int32_t>(y),
                                    static_cast<std::int32_t>(x), flux, {config.dip_x, config.dip_y, config.dip_flux},
                                    beam.dipole_radius);
  }
  float boost = 0.F;
  if (in.baseline_flux != nullptr)
  {
    boost = islands::island_boost(labels, {in.baseline_flux, plane.size()}, n_x, peak, label, flux);
  }

  out.add({
      .y = static_cast<std::int64_t>(y),
      .x = static_cast<std::int64_t>(x),
      .size = static_cast<std::int64_t>(peak.island_size),
      .flooded = kept.flooded,
      .band = slice.label,
      .flux = flux,
      .abs_snr = peak.value,
      .snr_extended_box = snr_extended_box,
      .snr_donut_rms = donut_rms != 0.F && !std::isnan(donut_rms) ? flux / donut_rms : 0.F,
      .snr_donut_lmad = kept.donut.lmad != 0.F ? flux / kept.donut.lmad : 0.F,
      .snr_global_mad = flux / noise.global_mad,
      .noise_ratio = scratch.noise_map(y, x) / base_noise,
      .local_noise = peak.local_noise,
      .selfnoise = in.selfnoise[y * n_x + x],
      .boost = boost,
      .beam_chi2 = beam_fit.chi2,
      .psf = beam_fit.psf,
      .dipole = dipole,
  });
}

/**
 * \brief Flags into `out.usable` the channels that are gated in and hold a finite value.
 *
 * \param config    the run's settings
 * \param in        the plane's inputs, providing the cube and the nonzero gate
 * \param n_pixels  number of pixels per channel
 * \param out       [in,out] the plane's result; `usable` is written, live_without_finite is added to
 * \return true when a channel is usable
 */
bool spectron_usable_channels(const SpectronConfig &config, const SpectronPlaneInputs &in, size_t n_pixels,
                              SpectronPlaneResult &out)
{
  out.usable.assign(static_cast<size_t>(config.nfreq), 0);
  for (std::int32_t b = 0; b < config.nfreq; ++b)
  {
    const bool finite = plane_lot::detail::any_finite({in.cube + b * in.cube_band_stride, n_pixels});
    const bool gated = in.nonzero_gate[static_cast<size_t>(b)] != 0;
    out.usable[static_cast<size_t>(b)] = finite && gated ? 1 : 0;
    out.live_without_finite += gated && !finite ? 1 : 0;
  }
  return std::ranges::any_of(out.usable, [](uint8_t flag) { return flag != 0; });
}

/**
 * \brief The detections of a slice: its islands above the slice threshold, kept and measured one by one.
 *
 * \param scratch     [in,out] the slice's working buffers, from the earlier stages
 * \param config      the run's settings
 * \param in          the plane's inputs
 * \param slice       the band slice
 * \param usable      one flag per channel
 * \param n_used      number of usable channels in the slice
 * \param sumww       sum of the weights of the slice's usable channels
 * \param noise       the slice's noise, from spectron_noise_stage()
 * \param threshold   the slice's detection threshold
 * \param max_to_std  max_to_std_ratio() of the donut box
 * \param out         [in,out] the plane's result; the detections and drop counters are added
 */
void spectron_detections(ProcessBandScratch &scratch, const SpectronConfig &config, const SpectronPlaneInputs &in,
                         const SpectronConfig::Slice &slice, std::span<const bool> usable, std::int32_t n_used,
                         float sumww, const SpectronNoise &noise, float threshold, float max_to_std,
                         SpectronPlaneResult &out)
{
  const auto cell_counts = spectron_detection_islands(scratch, config, threshold, out);
  const auto &peaks = scratch.islands.peak_per_label;
  if (peaks.empty())
  {
    return;
  }
  const auto beam = spectron_slice_beam(scratch, config, in, slice, usable, n_used, sumww);
  for (islands::IslandLabel label = 1; label <= peaks.size(); ++label)
  {
    const auto kept = spectron_keep_island(scratch, config, peaks[label - 1], cell_counts, out);
    if (kept)
    {
      spectron_measure_island(scratch, config, in, slice, noise, beam, max_to_std, label, *kept, out);
    }
  }
}

/**
 * \brief One band slice of the plane: image, noise, SNR, nominal peaks and detections.
 *
 * A single-band slice's channel in the cube is replaced by its SNR image once the SNR cascade keeps a pixel, as
 * procres' finally clause does.
 *
 * \param scratch     [in,out] the plane's working buffers
 * \param config      the run's settings
 * \param in          the plane's inputs; [in,out] a single-band slice's channel, and pb_ivar
 * \param i_slice     index of the slice in config.band_slices, forward order
 * \param usable      one flag per channel
 * \param max_to_std  max_to_std_ratio() of the donut box
 * \param out         [in,out] the plane's result
 */
void spectron_slice(ProcessBandScratch &scratch, const SpectronConfig &config, SpectronPlaneInputs &in,
                    size_t i_slice, std::span<const bool> usable, float max_to_std, SpectronPlaneResult &out)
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
  const auto n_y = static_cast<size_t>(config.ny);
  const auto n_x = static_cast<size_t>(config.nx);
  const size_t n_pixels = n_y * n_x;
  scratch.plane.resize({n_y, n_x});
  scratch.image_mask.resize({n_y, n_x});
  scratch.mean_image.resize(n_pixels);
  if (!slice_image(config, in, slice, usable, n_used, sumww, {scratch.plane.data(), n_pixels},
                   {scratch.image_mask.data(), n_pixels}, scratch.mean_image))
  {
    return;
  }

  std::optional<plane_lot::detail::InverseVarianceSums> sums;
  if (single && config.nfreq > 1)
  {
    if (out.inv_var.empty())
    {
      out.inv_var.assign(n_pixels, 0.);
      out.model_excess.assign(n_pixels, 0.);
    }
    sums = plane_lot::detail::InverseVarianceSums{out.inv_var, out.model_excess, {}};
  }
  const auto noise = spectron_noise_stage(scratch, config, in, slice, usable, sums);
  out.mednoises[i_slice] = noise.median;
  out.last_mednoise = noise.median;

  // the histograms the detail level asks for, created by the first slice that reaches them
  std::array<std::span<std::int64_t>, 3> histograms;
  for (size_t level = 0; level < 3; ++level)
  {
    if (config.histogram_detail > (level == 2 ? 0 : 1))
    {
      if (!out.hist[level])
      {
        out.hist[level].emplace(static_cast<size_t>(2 * config.max_sigma_bin), 0);
      }
      histograms[level] = *out.hist[level];
    }
  }
  const auto slice_threshold = static_cast<float>(in.slice_threshold[i_slice]);
  const float threshold = std::min(static_cast<float>(config.threshold), slice_threshold);
  const auto summary = spectron_snr_stage(scratch, config, in, slice, usable, noise.median, threshold, histograms);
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
      spectron_nominal_peaks(scratch, config, slice, out);
    }
    spectron_detections(scratch, config, in, slice, usable, n_used, sumww, noise, slice_threshold, max_to_std, out);
  }
  if (single)
  {
    std::ranges::copy(scratch.snr, in.cube + slice.start * in.cube_band_stride);
  }
}

/**
 * \brief The spectral-variance moments of the plane, added into the run's accumulators when the caller gives them.
 *
 * \param config    the run's settings
 * \param in        the plane's inputs, providing the cube and the accumulators
 * \param usable    one flag per channel
 * \param n_pixels  number of pixels per channel
 * \param out       [in,out] the plane's result; the moments are written, or added and cleared
 */
void spectron_variance(const SpectronConfig &config, const SpectronPlaneInputs &in, std::span<const bool> usable,
                       size_t n_pixels, SpectronPlaneResult &out)
{
  const auto cube = band_span<float>(in.cube, in.cube_band_stride, config.nfreq, n_pixels);
  const auto stride = static_cast<size_t>(in.cube_band_stride);
  out.counts = static_cast<std::int32_t>(std::ranges::count(usable, true));
  out.spvar.resize(n_pixels);
  out.spskew.resize(n_pixels);
  out.spkurt.resize(n_pixels);
  if (!in.accumulate)
  {
    out.has_variance = true;
    out.pb_var.resize(static_cast<size_t>(config.nfreq) * n_pixels);
    plane_lot::detail::spectral_variance_moments(cube, stride, usable, n_pixels, out.spvar, out.spskew, out.spkurt,
                                                 out.pb_var);
    return;
  }
  const auto &run = *in.accumulate;
  const auto n_slots = static_cast<size_t>(run.nslots);
  const plane_lot::detail::VarianceAccumulators accumulators{
      .sum2 = {run.spvar_sum, n_pixels},
      .sum3 = {run.spskew_sum, n_pixels},
      .sum4 = {run.spkurt_sum, n_pixels},
      .counts = {run.spvar_counts, n_pixels},
      .max2 = {run.spvar_max, n_slots * n_pixels},
      .max4 = {run.spkurt_max, n_slots * n_pixels},
      .n_slots = n_slots,
  };
  add_by_chunks(run.locks, n_pixels,
                [&](size_t begin, size_t end)
                {
                  const size_t n = end - begin;
                  // the plane's moments of the chunk, added while they are in cache
                  plane_lot::detail::spectral_variance_moments(
                      cube.subspan(begin), stride, usable, n, std::span<float>(out.spvar).subspan(begin, n),
                      std::span<float>(out.spskew).subspan(begin, n), std::span<float>(out.spkurt).subspan(begin, n));
                  for (std::int32_t b = 0; b < config.nfreq; ++b)
                  {
                    const auto channel = static_cast<size_t>(b);
                    if (usable[channel])
                    {
                      plane_lot::detail::add_squares_into(cube.subspan(channel * stride + begin, n),
                                                          {run.pb_var_sum + channel * n_pixels + begin, n});
                      if (begin == 0)
                      {
                        // every plane counts under the lock of chunk 0
                        run.pb_var_counts[channel] += 1;
                      }
                    }
                  }
                  plane_lot::detail::add_variance_moments_into(out.spvar, out.spskew, out.spkurt, out.counts,
                                                               accumulators, begin, end);
                  if (!out.inv_var.empty())
                  {
                    plane_lot::detail::add_into(std::span<const double>(out.inv_var).subspan(begin, n),
                                                {run.spinvvar_sum + begin, n});
                    plane_lot::detail::add_into(std::span<const double>(out.model_excess).subspan(begin, n),
                                                {run.spmodel_sum + begin, n});
                  }
                });
  out.spvar = {};
  out.spskew = {};
  out.spkurt = {};
  out.inv_var = {};
  out.model_excess = {};
}
} // namespace

void process_spectron_plane(const SpectronConfig &config, SpectronPlaneInputs &in, SpectronPlaneResult &out)
{
  // kept per thread from plane to plane: allocating the full-image buffers afresh for every plane costs more than the
  // plane itself at high thread counts
  thread_local ProcessBandScratch scratch;
  const size_t n_pixels = static_cast<size_t>(config.ny) * static_cast<size_t>(config.nx);

  if (in.cube_u != nullptr)
  {
    for (std::int32_t b = 0; b < config.nfreq; ++b)
    {
      const std::span<float> q(in.cube + b * in.cube_band_stride, n_pixels);
      plane_lot::detail::linear_polarized_intensity(q, {in.cube_u + b * in.cube_u_band_stride, n_pixels}, q);
    }
  }
  out.mednoises.assign(config.band_slices.size(), 0.);
  if (!spectron_usable_channels(config, in, n_pixels, out))
  {
    out.returned_early = true;
    return;
  }
  const std::span<const bool> usable(reinterpret_cast<const bool *>(out.usable.data()), out.usable.size());
  const std::int32_t donut_width = 2 * (config.boxsize / 2) + 1;
  const float max_to_std = plane_lot::detail::max_to_std_ratio(static_cast<size_t>(donut_width * donut_width));

  // procres runs the slices in reverse
  for (size_t i_slice = config.band_slices.size(); i_slice-- > 0;)
  {
    spectron_slice(scratch, config, in, i_slice, usable, max_to_std, out);
  }
  if (config.nfreq > 1)
  {
    spectron_variance(config, in, usable, n_pixels, out);
  }
}

std::vector<SpectronPlaneResult> run_spectron_lot(const SpectronConfig &config, SpectronLot &lot, int num_threads,
                                                  std::vector<std::exception_ptr> &errors)
{
  std::vector<SpectronPlaneResult> results(lot.planes.size());
  errors.assign(lot.planes.size(), nullptr);
  // one lock per chunk of the pixels of the accumulators
  constexpr size_t n_chunks = 256;
  std::vector<std::mutex> pb_ivar_locks(n_chunks);
  std::vector<std::mutex> accumulate_locks(n_chunks);

  const auto process_one = [&](size_t index)
  {
    SpectronLotPlane &plane = lot.planes[index];
    SpectronPlaneInputs in = lot.groups.at(plane.group_index);
    in.nonzero_gate = std::move(plane.nonzero_gate);
    in.weights = std::move(plane.weights);
    in.bmaj = std::move(plane.bmaj);
    in.bmin = std::move(plane.bmin);
    in.bpa = std::move(plane.bpa);
    if (in.pb_ivar)
    {
      in.pb_ivar_locks = pb_ivar_locks;
    }
    if (in.accumulate)
    {
      in.accumulate->locks = accumulate_locks;
    }
    in.cube = plane.cube;
    in.cube_band_stride = plane.cube_band_stride;
    in.cube_u = plane.cube_u;
    in.cube_u_band_stride = plane.cube_u_band_stride;
    process_spectron_plane(config, in, results[index]);
  };

  numa_parallel_for(lot.planes.size(), num_threads,
                    [&](size_t begin, size_t end)
                    {
                      for (size_t index = begin; index != end; ++index)
                      {
                        try
                        {
                          process_one(index);
                        }
                        catch (...)
                        {
                          results[index] = SpectronPlaneResult{};
                          errors[index] = std::current_exception();
                        }
                      }
                    });
  return results;
}

} // namespace breifast