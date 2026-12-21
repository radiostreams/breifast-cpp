#include "gpu_band.hpp"

#include <tuple>
#include <utility>
#include <vector>

#include "common/check.hpp"
#include "gpu_runtime.hpp"

namespace breifast::gpu
{
namespace
{
/**
 * \brief Resizes `host` to `count` and copies the first `count` entries of `device` into it, on `stream`.
 *
 * \param device  the device column, at least `count` entries
 * \param host    [out] the host column, resized to `count`
 * \param count   number of entries to copy
 * \param stream  stream of the asynchronous copy
 */
template <typename T>
void copy_column(const DeviceVector<T> &device, std::vector<T> &host, std::size_t count, cudaStream_t stream)
{
  BREIFAST_CHECK(count <= device.size(), "the device column holds the entries copied");
  host.resize(count);
  if (count > 0)
  {
    CHECK_GPU(cudaMemcpyAsync(host.data(), device.data(), count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  }
}

template <typename Device, typename Host, std::size_t... I>
void copy_columns(const Device &device, const Host &host, std::size_t count, cudaStream_t stream,
                  std::index_sequence<I...>)
{
  (copy_column(std::get<I>(device), std::get<I>(host), count, stream), ...);
}

template <typename T> void copy_scalar(const DeviceVector<T> &device, T &host, cudaStream_t stream)
{
  CHECK_GPU(cudaMemcpyAsync(&host, device.data(), sizeof(T), cudaMemcpyDeviceToHost, stream));
}
} // namespace

void GpuBandWorkspace::ensure(const GpuPlaneInput &input, const bool rms_estimator)
{
  const std::size_t n_pixels = input.n_pixels();
  plane.ensure(n_pixels);
  noise_map.ensure(n_pixels);
  snr.ensure(n_pixels);
  mask.ensure(n_pixels);
  if (rms_estimator)
  {
    rms_scratch.ensure(gpu_rms_noise_map_scratch_size(input.n_y, input.n_x, input.boxsize));
    rms_map.ensure(n_pixels);
  }

  labels.ensure(n_pixels);
  label_scratch.ensure(n_pixels);
  label_count.ensure(1);
  median_scratch.ensure();
}

void GpuBandResult::ensure(const std::size_t n_islands, const std::size_t histogram_bins)
{
  std::apply([n_islands](auto &...column) { (column.ensure(n_islands), ...); }, islands.tie());
  histogram0.ensure(histogram_bins);
  histogram1.ensure(histogram_bins);
  histogram2.ensure(histogram_bins);
  this->histogram_bins = histogram_bins;
}

void copy_band_result(const GpuBandResult &source, GpuBandHostResult &destination, cudaStream_t stream)
{
  const NvtxRange range{"copy result"};
  const std::size_t count = source.label_count;
  destination.label_count = count;
  const auto host_columns = destination.islands.tie();
  copy_columns(source.islands.tie(), host_columns, count, stream,
               std::make_index_sequence<std::tuple_size_v<decltype(host_columns)>>{});

  copy_column(source.histogram0, destination.histogram0, source.histogram_bins, stream);
  copy_column(source.histogram1, destination.histogram1, source.histogram_bins, stream);
  copy_column(source.histogram2, destination.histogram2, source.histogram_bins, stream);

  copy_scalar(source.min_sigma, destination.min_sigma, stream);
  copy_scalar(source.max_sigma, destination.max_sigma, stream);
  copy_scalar(source.median_noise, destination.median_noise, stream);
  copy_scalar(source.rms_floor, destination.rms_floor, stream);
  copy_scalar(source.global_mad, destination.global_mad, stream);

  CHECK_GPU(cudaStreamSynchronize(stream));
}
} // namespace breifast::gpu
