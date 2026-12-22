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
} // namespace

void GpuBandWorkspace::ensure(const std::int32_t n_y, const std::int32_t n_x, const std::int32_t boxsize,
                              const bool rms_estimator)
{
  const std::size_t n_pixels = static_cast<std::size_t>(n_y) * static_cast<std::size_t>(n_x);
  plane.ensure(n_pixels);
  noise_map.ensure(n_pixels);
  snr.ensure(n_pixels);
  mask.ensure(n_pixels);
  if (rms_estimator)
  {
    rms_scratch.ensure(gpu_rms_noise_map_scratch_size(n_y, n_x, boxsize));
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
  CHECK_GPU(cudaStreamSynchronize(stream));
}
} // namespace breifast::gpu
