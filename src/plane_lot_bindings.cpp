#include "plane_lot_bindings.hpp"
#include "plane_lot_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <oneapi/tbb/task_arena.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "host_copies.hpp"
#include "numa_parallel.hpp"

#ifdef BREIFAST_HAVE_GPU
#include "gpu/gpu_device.hpp"
#include "gpu/gpu_plane.hpp"
#include "gpu/gpu_runtime.hpp"
#endif

#define XTENSOR_USE_TBB
#define FORCE_IMPORT_ARRAY
#include <xtensor-python/pyarray.hpp>

namespace breifast
{
#ifdef BREIFAST_HAVE_GPU
using ProfileRange = gpu::NvtxRange;
#else
struct ProfileRange
{
  explicit ProfileRange(const char *)
  {
  }
};
#endif

/**
 * \brief Arrays that must outlive the registered copies.
 *
 * An input that is not C-contiguous or not of the expected dtype is first converted by numpy, into a temporary that
 * lives here.
 */
using KeepAlive = std::vector<pybind11::array>;

/**
 * \brief An xtensor with the shape of `object`, allocated but not filled.
 *
 * The copy of its elements is registered in `copies`, to run later in parallel without the GIL. Moving the result keeps
 * its buffer, which the copy targets.
 *
 * \param object      the Python array to copy from
 * \param key         name of the input, for the error messages
 * \param copies      [in,out] receives the registered copy of the elements
 * \param keep_alive  [in,out] receives the array when numpy had to convert it, to keep the source alive
 * \return the allocated, not yet filled, tensor
 */
template <typename T, size_t N, typename Tensor = xt::xtensor<T, N>>
Tensor to_xtensor(const pybind11::object &object, const char *key, HostCopies &copies, KeepAlive &keep_alive)
{
  auto array = pybind11::array_t<T, pybind11::array::c_style | pybind11::array::forcecast>::ensure(object);
  if (!array)
  {
    throw std::invalid_argument(std::string("'") + key + "' is not an array of the expected type");
  }
  if (static_cast<size_t>(array.ndim()) != N)
  {
    throw std::invalid_argument(std::string("'") + key + "' has " + std::to_string(array.ndim()) +
                                " dimensions, expected " + std::to_string(N));
  }
  std::array<size_t, N> shape{};
  for (size_t i = 0; i < N; ++i)
  {
    shape[i] = static_cast<size_t>(array.shape(static_cast<pybind11::ssize_t>(i)));
  }
  Tensor tensor(shape);
  copies.add(array.data(), tensor.data(), static_cast<size_t>(array.nbytes()));
  keep_alive.push_back(std::move(array));
  return tensor;
}

template <typename T, size_t N, typename Tensor = xt::xtensor<T, N>>
Tensor require_xtensor(const pybind11::dict &d, const char *key, HostCopies &copies, KeepAlive &keep_alive)
{
  return to_xtensor<T, N, Tensor>(d[key], key, copies, keep_alive);
}

template <typename T, size_t N>
std::optional<xt::xtensor<T, N>> optional_xtensor_key(const pybind11::dict &d, const char *key, HostCopies &copies,
                                                      KeepAlive &keep_alive)
{
  if (!d.contains(key))
  {
    return std::nullopt;
  }
  return to_xtensor<T, N>(d[key], key, copies, keep_alive);
}

BandSlice to_band_slice(const pybind11::dict &d)
{
  BandSlice band;
  band.start = d["start"].cast<std::int32_t>();
  band.stop = d["stop"].cast<std::int32_t>();
  band.selfnoise_scale_factor = d["selfnoise_scale_factor"].cast<float>();
  band.label = d["label"].cast<std::string>();
  return band;
}

PlaneBatchItem to_plane_batch_item(const pybind11::dict &plane_dict, HostCopies &copies, HostCopies &cube_copies,
                                   KeepAlive &keep_alive)
{
  PlaneBatchItem item;
  item.stokes_cube = require_xtensor<float, 3, HostCube>(plane_dict, "stokes_cube", cube_copies, keep_alive);
  item.weights = require_xtensor<float, 1>(plane_dict, "weights", copies, keep_alive);
  item.nonzero_channels = require_xtensor<bool, 1>(plane_dict, "nonzero_channels", copies, keep_alive);
  item.group_index = plane_dict["group_index"].cast<size_t>();
  item.stokes_label = plane_dict["stokes_label"].cast<std::string>();
  item.beam_major_axis = optional_xtensor_key<float, 1>(plane_dict, "beam_major_axis", copies, keep_alive);
  item.beam_minor_axis = optional_xtensor_key<float, 1>(plane_dict, "beam_minor_axis", copies, keep_alive);
  item.beam_position_angle = optional_xtensor_key<float, 1>(plane_dict, "beam_position_angle", copies, keep_alive);
  return item;
}

PlaneBatchGroup to_plane_batch_group(const pybind11::dict &group_dict, HostCopies &copies, KeepAlive &keep_alive)
{
  PlaneBatchGroup group;
  group.accept_mask = require_xtensor<bool, 3>(group_dict, "accept_mask", copies, keep_alive);
  group.mean_image = optional_xtensor_key<float, 3>(group_dict, "mean_image", copies, keep_alive);
  group.selfnoise_offset = require_xtensor<float, 2>(group_dict, "selfnoise_offset", copies, keep_alive);
  group.selfnoise_raw = require_xtensor<float, 2>(group_dict, "selfnoise_raw", copies, keep_alive);
  group.dde_noise = require_xtensor<float, 2>(group_dict, "dde_noise", copies, keep_alive);
  group.flux_cutoff = optional_xtensor_key<float, 3>(group_dict, "flux_cutoff", copies, keep_alive);
  group.snr_cutoff = optional_xtensor_key<float, 3>(group_dict, "snr_cutoff", copies, keep_alive);
  return group;
}

template <typename T, size_t N>
std::optional<xt::xtensor<T, N>> to_optional_xtensor(const pybind11::object &obj, const char *key, HostCopies &copies,
                                                     KeepAlive &keep_alive)
{
  if (obj.is_none())
  {
    return std::nullopt;
  }
  return to_xtensor<T, N>(obj, key, copies, keep_alive);
}

pybind11::object to_python_result(const ProcessPlaneResult &result)
{
  pybind11::dict out;
  out["any_data"] = result.any_data;
  out["min_sigma"] = result.min_sigma;
  out["max_sigma"] = result.max_sigma;
  out["histogram0"] = result.histograms[0];
  out["histogram1"] = result.histograms[1];
  out["histogram2"] = result.histograms[2];
  out["median_noises"] = result.median_noises;

  pybind11::dict detections;
  detections["peak_x"] = result.detections.peak_x();
  detections["peak_y"] = result.detections.peak_y();
  detections["island_size"] = result.detections.island_size();
  detections["stokes_label"] = result.detections.stokes_label();
  detections["band_label"] = result.detections.band_label();
  detections["flux"] = result.detections.flux();
  detections["local_noise"] = result.detections.local_noise();
  detections["local_noise_median_ratio"] = result.detections.local_noise_median_ratio();
  detections["signal_to_noise"] = result.detections.signal_to_noise();
  detections["signal_to_noise_rms"] = result.detections.signal_to_noise_rms();
  detections["signal_to_noise_extended_box"] = result.detections.signal_to_noise_extended_box();
  detections["signal_to_noise_local_mad"] = result.detections.signal_to_noise_local_mad();
  detections["signal_to_noise_global_mad"] = result.detections.signal_to_noise_global_mad();
  detections["self_noise"] = result.detections.self_noise();
  detections["excess_noise_factor"] = result.detections.excess_noise_factor();
  detections["beam_chi2"] = result.detections.beam_chi2();
  detections["boost"] = result.detections.boost();
  out["detections"] = detections;

  if (result.variance_stats)
  {
    const auto &vs = *result.variance_stats;
    pybind11::dict variance_stats;
    variance_stats["sum_pow2"] = xt::pyarray<float>(vs.sum_pow2);
    variance_stats["sum_pow3"] = xt::pyarray<float>(vs.sum_pow3);
    variance_stats["sum_pow4"] = xt::pyarray<float>(vs.sum_pow4);
    variance_stats["nonzero_channels_mask"] = xt::pyarray<bool>(vs.nonzero_channels_mask);
    if (vs.per_channels_squared)
    {
      variance_stats["per_channels_squared"] = xt::pyarray<float>(*vs.per_channels_squared);
    }
    out["variance_stats"] = variance_stats;
  }
  else
  {
    out["variance_stats"] = pybind11::none();
  }

  return out;
}

/**
 * \brief Replaces breifast.py:1173-1192 (minus the prefetch, see plane_lot_dispatch.hpp's header comment).
 *
 * `planes` is one entry per (interval, stokes) pair in the lot, `stokes_groups` is the shared per-Stokes arrays those
 * planes reference by index -- same two-level shape as process_plane_batch's existing `stokes_groups` contract, just
 * with the per-plane items pulled out to their own list.
 *
 * \param planes                    list of plane dicts, one per (interval, stokes) pair in the lot
 * \param stokes_groups             list of group dicts, the shared per-Stokes arrays the planes reference by index
 * \param band_slices               list of band dicts (`start`, `stop`, `selfnoise_scale_factor`, `label`)
 * \param baseline_flux_obj         2D baseline flux map the islands' boost is computed from; None means no boost
 * \param subtract_mean             whether the group's mean image is subtracted in the weighted band image; ignored
 *                                  when the group has none
 * \param use_rms_noise_estimator   local RMS noise estimate when true, global MAD noise otherwise
 * \param boxsize                   side of the local RMS noise box and of the postage-stamp window around each island
 *                                  (stamp radius boxsize / 2), in pixels
 * \param inner_boxsize             half-width of the block zeroed at the centre of each stamp, which is
 *                                  (2 * inner_boxsize + 1)^2 pixels
 * \param ddenoise_scaling_factor   factor on the DDE noise term added to the noise map
 * \param full_bandwidth            full bandwidth, for the self-noise scaling
 * \param reject_noise_threshold    pixels whose noise is above this multiple of the median noise are left out of the
 *                                  image mask; 0 disables the filter
 * \param histogram_detail          how many SNR histograms are filled: 0 none, 1 histogram 2 only, 2 or more all three
 * \param max_sigma_bin             the SNR histograms cover -max_sigma_bin to +max_sigma_bin sigma in bins of 1 sigma
 *                                  (2 * max_sigma_bin bins each)
 * \param threshold                 detection threshold: a pixel is detected when abs(SNR) >= threshold
 * \param save_stat_cubes           accepted for compatibility with the Python call; not used by the C++ code
 * \param beam_size_enabled         whether each band gets a beam kernel, for the stamps' beam chi2
 * \param fixed_beam_kernel_obj     2D array: a beam kernel used for every band; None builds a Gaussian one per band from
 *                                  the weighted beam axes and position angle
 * \param fixed_beam_halfsize       half-size of `fixed_beam_kernel_obj`
 * \param num_threads               number of threads of the CPU path, `<= 0` means automatic
 * \param use_gpu                   run on the GPU instead of the CPU
 * \return one result dict per plane, in the order of `planes`
 */
pybind11::list process_lot(pybind11::list planes, pybind11::list stokes_groups, pybind11::list band_slices,
                           pybind11::object baseline_flux_obj, bool subtract_mean, bool use_rms_noise_estimator,
                           int boxsize, int inner_boxsize, float ddenoise_scaling_factor, float full_bandwidth,
                           float reject_noise_threshold, int histogram_detail, int max_sigma_bin, float threshold,
                           bool save_stat_cubes, bool beam_size_enabled, pybind11::object fixed_beam_kernel_obj,
                           int fixed_beam_halfsize, int num_threads, bool use_gpu)
{
  const ProfileRange range{"process_lot"};
  std::optional<ProfileRange> convert_range{std::in_place, "convert inputs"};
  // The arrays are copied into the lot in parallel, after the GIL is released: the conversions below only allocate and
  // register the copies. The vectors are reserved and their elements nothrow-movable, so that the buffers the copies
  // target never move.
  static_assert(std::is_nothrow_move_constructible_v<PlaneBatchItem> &&
                std::is_nothrow_move_constructible_v<PlaneBatchGroup>);
  HostCopies copies;
  KeepAlive keep_alive;
  LotBatch lot;
  lot.planes.reserve(planes.size());
  lot.groups.reserve(stokes_groups.size());
  // On the GPU, each plane's cube is copied by the slot that processes it, behind the other planes' GPU work.
  std::vector<HostCopies> cube_copies(use_gpu ? planes.size() : 0);
  for (std::size_t i = 0; i < planes.size(); ++i)
  {
    lot.planes.push_back(to_plane_batch_item(planes[i].cast<pybind11::dict>(), copies,
                                             use_gpu ? cube_copies[i] : copies, keep_alive));
  }
  for (auto group_handle : stokes_groups)
  {
    lot.groups.push_back(to_plane_batch_group(group_handle.cast<pybind11::dict>(), copies, keep_alive));
  }

  PlaneConfig config;
  config.subtract_mean = subtract_mean;
  config.use_rms_noise_estimator = use_rms_noise_estimator;
  config.boxsize = boxsize;
  config.inner_boxsize = inner_boxsize;
  config.ddenoise_scaling_factor = ddenoise_scaling_factor;
  config.full_bandwidth = full_bandwidth;
  config.reject_noise_threshold = reject_noise_threshold;
  config.histogram_detail = histogram_detail;
  config.max_sigma_bin = max_sigma_bin;
  config.threshold = threshold;
  config.save_stat_cubes = save_stat_cubes;
  config.beam_size_enabled = beam_size_enabled;
  config.fixed_beam_kernel =
      to_optional_xtensor<double, 2>(fixed_beam_kernel_obj, "fixed_beam_kernel", copies, keep_alive);
  config.fixed_beam_halfsize = fixed_beam_halfsize;
  config.baseline_flux = to_optional_xtensor<float, 2>(baseline_flux_obj, "baseline_flux", copies, keep_alive);
  for (auto band_slice_handle : band_slices)
  {
    config.band_slices.push_back(to_band_slice(band_slice_handle.cast<pybind11::dict>()));
  }
  convert_range.reset();

#ifndef BREIFAST_HAVE_GPU
  if (use_gpu)
  {
    throw std::runtime_error("breifast_helpers built without GPU support");
  }
#endif

  std::vector<ProcessPlaneResult> results;
  {
    pybind11::gil_scoped_release release;
    {
      const ProfileRange copy_range{"copy inputs"};
      copies.run();
    }
#ifdef BREIFAST_HAVE_GPU
    if (use_gpu)
    {
      results = gpu::run_batch_core_gpu(lot.planes, lot.groups, config,
                                        [&](const std::size_t index)
                                        {
                                          const ProfileRange cube_range{"copy cube"};
                                          tbb::this_task_arena::isolate([&] { cube_copies[index].run(); });
                                        });
    }
    else
    {
      results = run_lot_core(lot, config, num_threads);
    }
#else
    results = run_lot_core(lot, config, num_threads);
#endif
  }

  pybind11::list out;
  {
    const ProfileRange results_range{"convert results"};
    for (const ProcessPlaneResult &result : results)
    {
      out.append(to_python_result(result));
    }
  }
  return out;
}

namespace py = pybind11;

/**
 * \brief C-contiguous copies of per-run input images that came with planes in another memory order.
 *
 * The current forward-difference and convolution stores keep (l, m) last; procres reads them by name as (m, l), which
 * gives a transposed view. Keyed by buffer address, shape and strides; each entry holds a reference to its source
 * array, so the address cannot be reused by another array while the run lasts.
 */
struct InputCache
{
  struct Entry
  {
    py::object source;
    std::vector<char> data;
  };
  std::mutex lock;
  std::map<std::string, std::shared_ptr<Entry>> entries;
};

namespace
{
std::mutex pb_ivar_mutex;
std::mutex accumulate_mutex;

template <typename T> bool is_dtype(const py::array &a)
{
  return a.dtype().equal(py::dtype::of<T>());
}

std::string where(const char *name)
{
  return std::string("process_plane_spectron: ") + name;
}

/**
 * \brief Checks that the last two axes of `a` are (ny, nx).
 *
 * \param a     the array to check
 * \param ny    expected size of the second to last axis
 * \param nx    expected size of the last axis
 * \param name  the argument's name, for the error message
 */
void check_shape(const py::array &a, py::ssize_t ny, py::ssize_t nx, const char *name)
{
  const auto nd = a.ndim();
  if (nd < 2 || a.shape(nd - 2) != ny || a.shape(nd - 1) != nx)
    throw std::invalid_argument(where(name) + ": planes must be (ny, nx)");
}

/**
 * \brief Whether the last two axes of `a` are a C-contiguous (ny, nx) plane.
 *
 * \param a  the array to test
 * \return true when its planes are C-contiguous
 */
bool contiguous_planes(const py::array &a)
{
  const auto nd = a.ndim();
  return a.strides(nd - 1) == a.itemsize() && a.strides(nd - 2) == a.shape(nd - 1) * a.itemsize();
}

/**
 * \brief Checks that the last two axes of `a` are a C-contiguous (ny, nx) plane.
 *
 * For caller-owned arrays the kernel writes into (the accumulators), which procres allocates in C order.
 *
 * \param a     the array to check
 * \param ny    expected size of the second to last axis
 * \param nx    expected size of the last axis
 * \param name  the argument's name, for the error message
 */
void check_planes(const py::array &a, py::ssize_t ny, py::ssize_t nx, const char *name)
{
  check_shape(a, ny, nx, name);
  if (!contiguous_planes(a))
    throw std::invalid_argument(where(name) + ": planes must be C-contiguous");
}

/**
 * \brief Checks the settings the kernels take as given: a plane of at most 2^31 - 1 pixels, which they index with
 *        32-bit signed integers, sizes that are not negative, a positive max_sigma_bin, band slices inside the
 *        channels and as many dipole y, x and flux values.
 *
 * \param config  the run's settings
 */
void check_config(const SpectronConfig &config)
{
  if (config.ny <= 0 || config.nx <= 0 ||
      static_cast<std::int64_t>(config.ny) * config.nx > std::numeric_limits<std::int32_t>::max())
  {
    throw std::invalid_argument(where("config") + ": ny * nx must be between 1 and 2^31 - 1 pixels");
  }
  if (config.boxsize < 0 || config.inner_boxsize < 0 || config.edge_margin < 0 || config.fixed_halfsize < 0 ||
      config.flood_cell_size < 0 || config.flood_cell_max < 0 || config.flood_cell_hard < 0)
  {
    throw std::invalid_argument(where("config") +
                                ": boxsize, inner_boxsize, edge_margin, fixed_halfsize, flood_cell_size, "
                                "flood_cell_max and flood_cell_hard must be non-negative");
  }
  if (config.max_sigma_bin <= 0)
  {
    throw std::invalid_argument(where("config") + ": max_sigma_bin must be positive");
  }
  for (const auto &slice : config.band_slices)
  {
    if (slice.start < 0 || slice.stop <= slice.start || slice.stop > config.nfreq)
    {
      throw std::invalid_argument(where("config") + ": band slice " + slice.label + " has the channel range [" +
                                  std::to_string(slice.start) + ", " + std::to_string(slice.stop) +
                                  "), empty or outside the " + std::to_string(config.nfreq) + " channels");
    }
  }
  if (config.dip_y.size() != config.dip_x.size() || config.dip_flux.size() != config.dip_x.size())
  {
    throw std::invalid_argument(where("config") + ": dip_x, dip_y and dip_flux must have the same length");
  }
}

/**
 * \brief The C-contiguous data of a per-run (nb, ny, nx) or (ny, nx) image.
 *
 * Its own buffer when its planes are C-contiguous, else a copy made once per run and kept on the config.
 *
 * \param config       the run's settings, which hold the copies
 * \param a            the image
 * \param band_stride  [out] stride between bands in elements; 0 for a single or broadcast band
 * \return the C-contiguous data
 */
template <typename T> const T *run_image(const SpectronConfig &config, const py::array &a, std::ptrdiff_t &band_stride)
{
  const py::ssize_t nd = a.ndim();
  const py::ssize_t nb = nd == 3 ? a.shape(0) : 1;
  const bool broadcast = nd == 3 && (nb == 1 || a.strides(0) == 0);
  if (contiguous_planes(a))
  {
    band_stride = broadcast || nd == 2 ? 0 : a.strides(0) / a.itemsize();
    return static_cast<const T *>(a.data());
  }
  std::string key = std::to_string(reinterpret_cast<uintptr_t>(a.data())) + ":" + std::string(1, a.dtype().kind()) + std::to_string(a.itemsize());
  for (py::ssize_t i = 0; i < nd; ++i)
    key += ":" + std::to_string(a.shape(i)) + "/" + std::to_string(a.strides(i));
  if (!config.input_cache)
    config.input_cache = std::make_shared<InputCache>();
  auto &cache = *config.input_cache;
  std::lock_guard<std::mutex> guard(cache.lock);
  auto &entry = cache.entries[key];
  const py::ssize_t ny = a.shape(nd - 2);
  const py::ssize_t nx = a.shape(nd - 1);
  const py::ssize_t ncopy = broadcast ? 1 : nb;
  if (!entry)
  {
    entry = std::make_shared<InputCache::Entry>();
    entry->source = a;
    entry->data.resize(static_cast<size_t>(ncopy) * ny * nx * sizeof(T));
    gather_planes<T>(static_cast<const char *>(a.data()), ncopy, nd == 3 ? a.strides(0) : 0, a.strides(nd - 2),
                     a.strides(nd - 1), ny, nx, reinterpret_cast<T *>(entry->data.data()));
  }
  band_stride = ncopy > 1 ? ny * nx : 0;
  return reinterpret_cast<const T *>(entry->data.data());
}

template <typename T>
const T *plane2(const SpectronConfig &config, const py::object &o, py::ssize_t ny, py::ssize_t nx, const char *name)
{
  if (o.is_none())
    return nullptr;
  py::array a = o;
  if (a.ndim() != 2 || !is_dtype<T>(a))
    throw std::invalid_argument(where(name) + ": expected a 2D array of the right dtype");
  check_shape(a, ny, nx, name);
  std::ptrdiff_t unused;
  return run_image<T>(config, a, unused);
}

template <typename T>
BandArray<T> band3(const SpectronConfig &config, const py::object &o, py::ssize_t nfreq, py::ssize_t ny, py::ssize_t nx,
                   const char *name)
{
  BandArray<T> b;
  if (o.is_none())
    return b;
  py::array a = o;
  if (a.ndim() != 3 || !is_dtype<T>(a) || (a.shape(0) != nfreq && a.shape(0) != 1))
    throw std::invalid_argument(where(name) + ": expected a (nfreq, ny, nx) array of the right dtype");
  check_shape(a, ny, nx, name);
  b.data = run_image<T>(config, a, b.band_stride);
  return b;
}

template <typename T> std::vector<T> vec1(const py::object &o, py::ssize_t n, const char *name)
{
  if (o.is_none())
    return {};
  auto a = py::array_t<T, py::array::forcecast>::ensure(o);
  if (!a || a.ndim() != 1 || a.shape(0) != n)
    throw std::invalid_argument(where(name) + ": expected a 1D array of length nfreq");
  std::vector<T> v(static_cast<size_t>(n));
  for (py::ssize_t i = 0; i < n; ++i)
    v[i] = a.at(i);
  return v;
}

/**
 * \brief vec1() for an argument the kernels read for every channel: None is refused.
 */
template <typename T> std::vector<T> required_vec1(const py::object &o, py::ssize_t n, const char *name)
{
  if (o.is_none())
    throw std::invalid_argument(where(name) + ": required, got None");
  return vec1<T>(o, n, name);
}

/**
 * \brief Hands a vector over to numpy without a copy.
 *
 * \param v      the vector, moved from; numpy owns it from then on
 * \param shape  the shape of the array
 * \return the array viewing the vector's data
 */
template <typename T> py::array to_numpy(std::vector<T> &&v, std::vector<py::ssize_t> shape)
{
  auto *heap = new std::vector<T>(std::move(v));
  py::capsule owner(heap, [](void *p) { delete static_cast<std::vector<T> *>(p); });
  return py::array_t<T>(shape, heap->data(), owner);
}

/**
 * \brief The dict process_plane_spectron returns for one plane.
 *
 * \param config  the run's settings
 * \param out     the plane's result, moved from
 * \return the dict cpp_kernel.py reads
 */
py::dict result_dict(const SpectronConfig &config, SpectronPlaneResult &&out)
{
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  py::dict r;
  r["usable"] = to_numpy(std::move(out.usable), {nfreq}).attr("astype")("bool");
  r["live_without_finite"] = out.live_without_finite;
  r["returned_early"] = out.returned_early;
  r["minsig"] = out.any_minsig ? py::object(py::float_(out.minsig)) : py::none();
  r["maxsig"] = out.any_minsig ? py::object(py::float_(out.maxsig)) : py::none();
  py::list hists;
  for (auto &h : out.hist)
    hists.append(h ? py::object(to_numpy(std::move(*h), {static_cast<py::ssize_t>(2 * config.max_sigma_bin)}))
                   : py::none());
  r["hist"] = py::tuple(hists);
  r["mednoises"] = to_numpy(std::move(out.mednoises), {static_cast<py::ssize_t>(config.band_slices.size())});
  r["last_mednoise"] = out.last_mednoise;

  const py::ssize_t nd = static_cast<py::ssize_t>(out.x.size());
  py::dict det;
  det["x"] = to_numpy(std::move(out.x), {nd});
  det["y"] = to_numpy(std::move(out.y), {nd});
  det["band"] = out.band;
  det["peak_flux"] = to_numpy(std::move(out.flux), {nd});
  det["sigma"] = to_numpy(std::move(out.sigma), {nd});
  det["sigma_ext"] = to_numpy(std::move(out.sigma_ext), {nd});
  det["sigma_rms"] = to_numpy(std::move(out.sigma_rms), {nd});
  det["flooded"] = to_numpy(std::move(out.flooded), {nd});
  det["sigma_lmad"] = to_numpy(std::move(out.sigma_lmad), {nd});
  det["sigma_gmad"] = to_numpy(std::move(out.sigma_gmad), {nd});
  det["selfnoise"] = to_numpy(std::move(out.selfnoise), {nd});
  det["enf"] = to_numpy(std::move(out.enf), {nd});
  det["beamchi2"] = to_numpy(std::move(out.beamchi2), {nd});
  det["psf_iso"] = to_numpy(std::move(out.psf_iso), {nd});
  det["psf_iso_x"] = to_numpy(std::move(out.psf_iso_x), {nd});
  det["psf_corr"] = to_numpy(std::move(out.psf_corr), {nd});
  det["dip_src"] = to_numpy(std::move(out.dip_src), {nd});
  det["dip_mirror"] = to_numpy(std::move(out.dip_mirror), {nd});
  det["dip_sep"] = to_numpy(std::move(out.dip_sep), {nd});
  det["boost"] = to_numpy(std::move(out.boost), {nd});
  det["size"] = to_numpy(std::move(out.size), {nd});
  det["ln"] = to_numpy(std::move(out.localnoise), {nd});
  r["detections"] = det;

  py::dict peaks;
  for (const auto &[label, slice_peaks] : out.nominal_peaks)
  {
    py::array_t<double> rows({static_cast<py::ssize_t>(slice_peaks.size()), py::ssize_t{3}});
    auto view = rows.mutable_unchecked<2>();
    for (py::ssize_t i = 0; i < view.shape(0); ++i)
    {
      const auto &peak = slice_peaks[static_cast<size_t>(i)];
      view(i, 0) = peak.abs_snr;
      view(i, 1) = static_cast<double>(peak.y);
      view(i, 2) = static_cast<double>(peak.x);
    }
    peaks[py::str(label)] = rows;
  }
  r["nominal_peaks"] = peaks;
  r["flood_dropped_islands"] = out.flood_dropped_islands;
  r["flood_dropped_cells"] = out.flood_dropped_cells;
  r["edge_dropped"] = out.edge_dropped;
  r["rms_dropped"] = out.rms_dropped;
  r["flood_tagged"] = out.flood_tagged;

  if (out.has_variance)
  {
    py::dict v;
    v["spvar"] = to_numpy(std::move(out.spvar), {ny, nx});
    v["spskew"] = to_numpy(std::move(out.spskew), {ny, nx});
    v["spkurt"] = to_numpy(std::move(out.spkurt), {ny, nx});
    v["counts"] = out.counts;
    v["pb_var"] = to_numpy(std::move(out.pb_var), {nfreq, ny, nx});
    v["inv_var"] = out.inv_var.empty() ? py::object(py::float_(0.)) : py::object(to_numpy(std::move(out.inv_var), {ny, nx}));
    v["model_excess"] = out.model_excess.empty() ? py::object(py::float_(0.))
                                                 : py::object(to_numpy(std::move(out.model_excess), {ny, nx}));
    r["variance"] = v;
  }
  else
    r["variance"] = py::none();
  return r;
}

/**
 * \brief The inputs every plane of a Stokes slot shares, checked and viewed without copies.
 *
 * Leaves the per-plane fields (cube slots, nonzero gate, weights, beam) and the two locks to the caller.
 */
SpectronPlaneInputs shared_inputs(const SpectronConfig &config, py::object chanwidth, py::object accept_mask,
                                  py::object mean_image, py::object snr_cutoff, py::object flux_cutoff,
                                  py::object selfnoise_offset, py::object dde_noise, py::object nm_noise,
                                  py::object nm_noise_band, py::object noise_scale_sqrt, py::object selfnoise,
                                  py::object baseline_flux, std::vector<double> slice_threshold, py::object pb_ivar,
                                  py::object accumulators)
{
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  if (slice_threshold.size() != config.band_slices.size())
    throw std::invalid_argument(where("slice_threshold") + ": one threshold per band slice");
  SpectronPlaneInputs in;
  in.chanwidth = required_vec1<float>(chanwidth, nfreq, "chanwidth");
  in.accept_mask = band3<uint8_t>(config, py::array(accept_mask).view("uint8"), nfreq, ny, nx, "accept_mask");
  in.mean_image = band3<float>(config, mean_image, nfreq, ny, nx, "mean_image");
  if (config.subtract_mean && !in.mean_image)
    throw std::invalid_argument(where("mean_image") + ": needed with subtract_mean");
  in.snr_cutoff = band3<float>(config, snr_cutoff, nfreq, ny, nx, "snr_cutoff");
  in.flux_cutoff = band3<float>(config, flux_cutoff, nfreq, ny, nx, "flux_cutoff");
  in.selfnoise_offset = plane2<float>(config, selfnoise_offset, ny, nx, "selfnoise_offset");
  in.dde_noise = plane2<float>(config, dde_noise, ny, nx, "dde_noise");
  in.nm_noise = plane2<float>(config, nm_noise, ny, nx, "nm_noise");
  in.selfnoise = plane2<float>(config, selfnoise, ny, nx, "selfnoise");
  if (!in.selfnoise_offset || !in.dde_noise || !in.nm_noise || !in.selfnoise)
    throw std::invalid_argument(where("noise terms") + ": selfnoise_offset, dde_noise, nm_noise and selfnoise are required");
  in.nm_noise_band = band3<float>(config, nm_noise_band, nfreq, ny, nx, "nm_noise_band");
  in.noise_scale_sqrt = plane2<float>(config, noise_scale_sqrt, ny, nx, "noise_scale_sqrt");
  in.baseline_flux = plane2<float>(config, baseline_flux, ny, nx, "baseline_flux");
  in.slice_threshold = std::move(slice_threshold);
  if (!pb_ivar.is_none())
  {
    py::array a = pb_ivar;
    if (!is_dtype<double>(a) || a.ndim() != 3 || a.shape(0) != nfreq || !a.writeable() || a.strides(0) != ny * nx * 8)
      throw std::invalid_argument(where("pb_ivar") + ": expected a writeable contiguous float64 (nfreq, ny, nx)");
    check_planes(a, ny, nx, "pb_ivar");
    in.pb_ivar = static_cast<double *>(a.mutable_data());
  }

  if (!accumulators.is_none())
  {
    // procres' variance accumulators, as a dict of the arrays process_plane_result folds into
    const py::dict d = accumulators;
    const auto f64 = [&](const char *key, py::ssize_t lead) -> py::array
    {
      py::array a = d[key];
      if (!is_dtype<double>(a) || !a.writeable() || a.ndim() != (lead ? 3 : 2) || (lead && a.shape(0) != lead) ||
          a.strides(0) != (lead ? ny * nx : nx) * 8)
        throw std::invalid_argument(where(key) + ": expected a writeable contiguous float64 array");
      check_planes(a, ny, nx, key);
      return a;
    };
    SpectronPlaneInputs::Accumulators A;
    A.spvar_sum = static_cast<double *>(f64("spvar_sum", 0).mutable_data());
    A.spskew_sum = static_cast<double *>(f64("spskew_sum", 0).mutable_data());
    A.spkurt_sum = static_cast<double *>(f64("spkurt_sum", 0).mutable_data());
    A.spinvvar_sum = static_cast<double *>(f64("spinvvar_sum", 0).mutable_data());
    A.spmodel_sum = static_cast<double *>(f64("spmodel_sum", 0).mutable_data());
    py::array vmax = d["spvar_max"];
    A.nslots = vmax.ndim() == 3 ? static_cast<std::int32_t>(vmax.shape(0)) : 0;
    A.spvar_max = static_cast<double *>(f64("spvar_max", A.nslots).mutable_data());
    A.spkurt_max = static_cast<double *>(f64("spkurt_max", A.nslots).mutable_data());
    A.pb_var_sum = static_cast<double *>(f64("pb_var_sum", nfreq).mutable_data());
    py::array cnt = d["spvar_counts"], pbc = d["pb_var_counts"];
    if (!is_dtype<int64_t>(cnt) || cnt.ndim() != 2 || !cnt.writeable() || !is_dtype<int64_t>(pbc) ||
        pbc.ndim() != 1 || pbc.shape(0) != nfreq || !pbc.writeable() || pbc.strides(0) != 8)
      throw std::invalid_argument(where("counts") + ": expected writeable int64 spvar_counts (ny, nx), pb_var_counts (nfreq)");
    check_planes(cnt, ny, nx, "spvar_counts");
    A.spvar_counts = static_cast<int64_t *>(cnt.mutable_data());
    A.pb_var_counts = static_cast<int64_t *>(pbc.mutable_data());
    in.accumulate = A;
  }

  return in;
}

/**
 * \brief The per-plane beam, when beam_size and no fixed beam.
 */
void plane_beam(const SpectronConfig &config, py::object bmaj, py::object bmin, py::object bpa,
                std::vector<float> &out_bmaj, std::vector<float> &out_bmin, std::vector<float> &out_bpa)
{
  const py::ssize_t nfreq = config.nfreq;
  if (config.beam_size && !config.fixed_beam)
  {
    out_bmaj = vec1<float>(bmaj, nfreq, "bmaj");
    out_bmin = vec1<float>(bmin, nfreq, "bmin");
    out_bpa = vec1<float>(bpa, nfreq, "bpa");
    if (out_bmaj.empty() || out_bmin.empty() || out_bpa.empty())
      throw std::invalid_argument(where("beam") + ": per-band bmaj/bmin/bpa needed for the per-plane beam");
  }
}

py::dict process_plane_spectron(const SpectronConfig &config, py::array cube, std::int32_t stokes_index,
                                py::object u_index, py::object nonzero_gate, py::object weights, py::object chanwidth,
                                py::object accept_mask, py::object mean_image, py::object snr_cutoff,
                                py::object flux_cutoff, py::object selfnoise_offset, py::object dde_noise,
                                py::object nm_noise, py::object nm_noise_band, py::object noise_scale_sqrt,
                                py::object selfnoise, py::object baseline_flux, py::object bmaj, py::object bmin,
                                py::object bpa, std::vector<double> slice_threshold, py::object pb_ivar,
                                py::object accumulators, bool use_gpu)
{
  check_config(config);
#ifndef BREIFAST_HAVE_GPU
  if (use_gpu)
    throw std::runtime_error("breifast_helpers built without GPU support");
#endif
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  if (!is_dtype<float>(cube) || cube.ndim() != 4 || cube.shape(1) != nfreq || !cube.writeable())
    throw std::invalid_argument(where("cube") + ": expected a writeable float32 (stokes, nfreq, ny, nx) array");
  check_shape(cube, ny, nx, "cube");
  const auto in_cube = [&](const std::int32_t index) { return index >= 0 && index < cube.shape(0); };
  if (!in_cube(stokes_index) || (!u_index.is_none() && !in_cube(u_index.cast<std::int32_t>())))
    throw std::invalid_argument(where("stokes_index") + ": stokes_index or u_index outside the cube");
  // planes in another memory order (a store kept in (l, m) order, read as (m, l)) are copied into C-contiguous
  // buffers for the plane, and the slot the kernel changes is written back after it; on the GPU always, as the
  // buffers are page-locked and the GPU copies from them at full speed
  const bool copy_cube = use_gpu || !contiguous_planes(cube);
  SpectronPlaneInputs in = shared_inputs(config, chanwidth, accept_mask, mean_image, snr_cutoff, flux_cutoff,
                                         selfnoise_offset, dde_noise, nm_noise, nm_noise_band, noise_scale_sqrt,
                                         selfnoise, baseline_flux, std::move(slice_threshold), pb_ivar, accumulators);
  // a single chunk: each accumulator is added to under one lock
  if (in.pb_ivar)
    in.pb_ivar_locks = {&pb_ivar_mutex, 1};
  if (in.accumulate)
    in.accumulate->locks = {&accumulate_mutex, 1};
  auto *base = static_cast<char *>(cube.mutable_data());
  char *slot = base + stokes_index * cube.strides(0);
  char *slot_u = u_index.is_none() ? nullptr : base + u_index.cast<std::int32_t>() * cube.strides(0);
  const py::ssize_t sb = cube.strides(1);
  const py::ssize_t sy = cube.strides(2);
  const py::ssize_t sx = cube.strides(3);
  thread_local xt::uvector<float, HostAllocator<float>> slot_buf;
  thread_local xt::uvector<float, HostAllocator<float>> slot_u_buf;
  if (!copy_cube)
  {
    in.cube = reinterpret_cast<float *>(slot);
    in.cube_band_stride = sb / 4;
    if (slot_u)
    {
      in.cube_u = reinterpret_cast<float *>(slot_u);
      in.cube_u_band_stride = in.cube_band_stride;
    }
  }
  in.nonzero_gate = required_vec1<uint8_t>(nonzero_gate, nfreq, "nonzero_gate");
  in.weights = required_vec1<float>(weights, nfreq, "weights");
  plane_beam(config, bmaj, bmin, bpa, in.bmaj, in.bmin, in.bpa);

  SpectronPlaneResult out;
  {
    py::gil_scoped_release release;
    if (copy_cube)
    {
      const size_t n = static_cast<size_t>(nfreq) * ny * nx;
      slot_buf.resize(n);
      gather_planes<float>(slot, nfreq, sb, sy, sx, ny, nx, slot_buf.data());
      in.cube = slot_buf.data();
      in.cube_band_stride = ny * nx;
      if (slot_u)
      {
        slot_u_buf.resize(n);
        gather_planes<float>(slot_u, nfreq, sb, sy, sx, ny, nx, slot_u_buf.data());
        in.cube_u = slot_u_buf.data();
        in.cube_u_band_stride = ny * nx;
      }
    }
#ifdef BREIFAST_HAVE_GPU
    if (use_gpu)
      out = gpu::run_spectron_plane_gpu(config, in);
    else
      process_spectron_plane(config, in, out);
#else
    process_spectron_plane(config, in, out);
#endif
    if (copy_cube) // the kernel changes only the detection slot (P formed in it, single-band SNR planes)
      scatter_planes<float>(slot_buf.data(), nfreq, slot, sb, sy, sx, ny, nx);
  }

  return result_dict(config, std::move(out));
}

/**
 * \brief `d[key]`, or None when the dict has no such key.
 */
py::object get(const py::dict &d, const char *key)
{
  return d.contains(key) ? py::object(d[key]) : py::object(py::none());
}

/**
 * \brief run_spectron_lot for one lot: every (interval, Stokes) plane of `cube`, in parallel, GIL released.
 *
 * \param config         the run's settings
 * \param cube           writeable float32 (polarization, nfreq, time, ny, nx) lot, modified in place as procres does
 * \param planes         one dict per plane: time_index, stokes_index, u_index (None but for P), nonzero_gate, weights,
 *                       bmaj, bmin, bpa (None without a per-plane beam), group
 * \param groups         one dict per Stokes slot with process_plane_spectron's shared arguments: accept_mask,
 *                       mean_image, snr_cutoff, flux_cutoff, selfnoise_offset, dde_noise, nm_noise, nm_noise_band,
 *                       noise_scale_sqrt, selfnoise, slice_threshold, pb_ivar, accumulators
 * \param chanwidth      nfreq channel widths
 * \param baseline_flux  (ny, nx) float32 baseline image, or None
 * \param num_threads    total number of threads; `<= 0` uses every core
 * \param use_gpu        run on the GPU instead of the CPU
 * \return one dict per plane, as process_plane_spectron returns, or {"error": message} for a plane that failed
 */
py::list process_lot_spectron(const SpectronConfig &config, py::array cube, const py::list &planes,
                              const py::list &groups, py::object chanwidth, py::object baseline_flux, int num_threads,
                              bool use_gpu)
{
  check_config(config);
#ifndef BREIFAST_HAVE_GPU
  if (use_gpu)
    throw std::runtime_error("breifast_helpers built without GPU support");
#endif
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  if (!is_dtype<float>(cube) || cube.ndim() != 5 || cube.shape(1) != nfreq || !cube.writeable())
    throw std::invalid_argument(where("cube") +
                                ": expected a writeable float32 (polarization, nfreq, time, ny, nx) array");
  check_shape(cube, ny, nx, "cube");
  const bool copy_cube = use_gpu || !contiguous_planes(cube);

  SpectronLot lot;
  for (const auto &item : groups)
  {
    const py::dict d = py::reinterpret_borrow<py::dict>(item);
    lot.groups.push_back(shared_inputs(config, chanwidth, get(d, "accept_mask"), get(d, "mean_image"),
                                       get(d, "snr_cutoff"), get(d, "flux_cutoff"), get(d, "selfnoise_offset"),
                                       get(d, "dde_noise"), get(d, "nm_noise"), get(d, "nm_noise_band"),
                                       get(d, "noise_scale_sqrt"), get(d, "selfnoise"), baseline_flux,
                                       d["slice_threshold"].cast<std::vector<double>>(), get(d, "pb_ivar"),
                                       get(d, "accumulators")));
  }

  // A cube whose (ny, nx) planes are not C-contiguous ((l, m) stores read as (m, l)) is run on a C-contiguous copy of
  // the (stokes, time) slots its planes use; the detection slots are written back after the lot. On the GPU the cube
  // is always copied: the copy is page-locked and the GPU copies from it at full speed.
  auto *base = static_cast<char *>(cube.mutable_data());
  const py::ssize_t sb = cube.strides(1);
  const py::ssize_t sy = cube.strides(3);
  const py::ssize_t sx = cube.strides(4);
  const size_t slot_size = static_cast<size_t>(nfreq) * ny * nx;
  std::vector<char *> copied_slots;          // source of each slot of the copy
  std::map<char *, size_t> copy_index;       // slot source -> its index in the copy
  std::vector<size_t> detection_slots;       // copy indices of the slots the kernel writes into
  const auto slot_of = [&](std::int32_t stokes_index, std::int32_t time_index) -> char *
  {
    if (time_index < 0 || time_index >= cube.shape(2) || stokes_index < 0 || stokes_index >= cube.shape(0))
      throw std::invalid_argument(where("planes") + ": time_index, stokes_index or u_index outside the cube");
    return base + stokes_index * cube.strides(0) + time_index * cube.strides(2);
  };
  const auto copy_of = [&](char *slot)
  {
    const auto [it, inserted] = copy_index.emplace(slot, copied_slots.size());
    if (inserted)
      copied_slots.push_back(slot);
    return it->second;
  };

  std::vector<std::pair<size_t, size_t>> plane_copies; // per plane: copy index of its slot and of U's (or SIZE_MAX)
  for (const auto &item : planes)
  {
    const py::dict d = py::reinterpret_borrow<py::dict>(item);
    SpectronLotPlane plane;
    const auto time_index = d["time_index"].cast<std::int32_t>();
    char *slot = slot_of(d["stokes_index"].cast<std::int32_t>(), time_index);
    const py::object u_index = get(d, "u_index");
    char *slot_u = u_index.is_none() ? nullptr : slot_of(u_index.cast<std::int32_t>(), time_index);
    if (copy_cube)
    {
      const size_t i_slot = copy_of(slot);
      detection_slots.push_back(i_slot);
      plane_copies.emplace_back(i_slot, slot_u ? copy_of(slot_u) : SIZE_MAX);
    }
    else
    {
      plane.cube = reinterpret_cast<float *>(slot);
      plane.cube_band_stride = sb / 4;
      plane.cube_u = reinterpret_cast<float *>(slot_u);
      plane.cube_u_band_stride = slot_u ? plane.cube_band_stride : 0;
    }
    plane.nonzero_gate = required_vec1<uint8_t>(d["nonzero_gate"], nfreq, "nonzero_gate");
    plane.weights = required_vec1<float>(d["weights"], nfreq, "weights");
    plane_beam(config, get(d, "bmaj"), get(d, "bmin"), get(d, "bpa"), plane.bmaj, plane.bmin, plane.bpa);
    plane.group_index = d["group"].cast<size_t>();
    if (plane.group_index >= lot.groups.size())
      throw std::invalid_argument(where("planes") + ": group outside the groups");
    lot.planes.push_back(std::move(plane));
  }

  xt::uvector<float, HostAllocator<float>> copy;
  if (copy_cube)
  {
    copy.resize(copied_slots.size() * slot_size);
    for (size_t i = 0; i < lot.planes.size(); ++i)
    {
      auto &plane = lot.planes[i];
      const auto [i_slot, i_slot_u] = plane_copies[i];
      plane.cube = copy.data() + i_slot * slot_size;
      plane.cube_band_stride = ny * nx;
      if (i_slot_u != SIZE_MAX)
      {
        plane.cube_u = copy.data() + i_slot_u * slot_size;
        plane.cube_u_band_stride = ny * nx;
      }
    }
    std::sort(detection_slots.begin(), detection_slots.end());
    detection_slots.erase(std::unique(detection_slots.begin(), detection_slots.end()), detection_slots.end());
  }

  std::vector<SpectronPlaneResult> results;
  std::vector<std::exception_ptr> errors;
  {
    py::gil_scoped_release release;
    if (copy_cube)
      numa_parallel_for(copied_slots.size(), num_threads,
                        [&](size_t begin, size_t end)
                        {
                          for (size_t i = begin; i < end; ++i)
                            gather_planes<float>(copied_slots[i], nfreq, sb, sy, sx, ny, nx,
                                                 copy.data() + i * slot_size);
                        });
#ifdef BREIFAST_HAVE_GPU
    if (use_gpu)
      results = gpu::run_spectron_lot_gpu(config, lot, errors);
    else
      results = run_spectron_lot(config, lot, num_threads, errors);
#else
    results = run_spectron_lot(config, lot, num_threads, errors);
#endif
    // the kernel changes only the detection slots (P formed in them, single-band SNR planes)
    if (copy_cube)
      numa_parallel_for(detection_slots.size(), num_threads,
                        [&](size_t begin, size_t end)
                        {
                          for (size_t i = begin; i < end; ++i)
                            scatter_planes<float>(copy.data() + detection_slots[i] * slot_size, nfreq,
                                                  copied_slots[detection_slots[i]], sb, sy, sx, ny, nx);
                        });
  }

  py::list out;
  for (size_t i = 0; i < results.size(); ++i)
  {
    if (errors[i])
    {
      py::dict failed;
      try
      {
        std::rethrow_exception(errors[i]);
      }
      catch (const std::exception &exc)
      {
        failed["error"] = std::string(exc.what());
      }
      catch (...)
      {
        failed["error"] = std::string("unknown error");
      }
      out.append(failed);
    }
    else
      out.append(result_dict(config, std::move(results[i])));
  }
  return out;
}

/**
 * \brief Registers the spectron bindings (SpectronConfig, process_plane_spectron, process_lot_spectron,
 *        max_to_std_ratio) on `m`.
 *
 * \param m  the extension module to add them to
 */
void init_spectron_bindings(py::module_ &m)
{
  py::class_<SpectronConfig> cfg(m, "SpectronConfig", "Per-run settings of the spectron path");
  cfg.def(py::init<>())
      .def_readwrite("ny", &SpectronConfig::ny)
      .def_readwrite("nx", &SpectronConfig::nx)
      .def_readwrite("nfreq", &SpectronConfig::nfreq)
      .def(
          "set_band_slices",
          [](SpectronConfig &c, const std::vector<std::tuple<std::int32_t, std::int32_t, std::string>> &slices)
          {
            c.band_slices.clear();
            for (const auto &[a, b, l] : slices)
              c.band_slices.push_back({a, b, l});
          },
          "Band slices as (start, stop, label), in procres' (forward) order")
      .def_readwrite("subtract_mean", &SpectronConfig::subtract_mean)
      .def_property(
          "noise_estimator", [](const SpectronConfig &c)
          { return c.noise_estimator == SpectronConfig::NoiseEstimator::rms ? "rms" : "mad"; },
          [](SpectronConfig &c, const std::string &s)
          {
            if (s == "rms")
              c.noise_estimator = SpectronConfig::NoiseEstimator::rms;
            else if (s == "thermal")
              throw std::invalid_argument("the thermal noise estimator is not supported");
            else
              c.noise_estimator = SpectronConfig::NoiseEstimator::mad;
          })
      .def_readwrite("boxsize", &SpectronConfig::boxsize)
      .def_readwrite("inner_boxsize", &SpectronConfig::inner_boxsize)
      .def_readwrite("noise_floor_excess", &SpectronConfig::noise_floor_excess)
      .def_readwrite("selfnoise_bandwidth_scaling", &SpectronConfig::selfnoise_bandwidth_scaling)
      .def_readwrite("ddenoise_scaling_factor", &SpectronConfig::ddenoise_scaling_factor)
      .def_readwrite("full_bandwidth", &SpectronConfig::full_bandwidth)
      .def_readwrite("reject_noise_threshold", &SpectronConfig::reject_noise_threshold)
      .def_readwrite("histogram_detail", &SpectronConfig::histogram_detail)
      .def_readwrite("max_sigma_bin", &SpectronConfig::max_sigma_bin)
      .def_readwrite("skip_detection", &SpectronConfig::skip_detection)
      .def_readwrite("nominal_peaks", &SpectronConfig::nominal_peaks)
      .def_readwrite("threshold", &SpectronConfig::threshold)
      .def_readwrite("flood_cell_max", &SpectronConfig::flood_cell_max)
      .def_readwrite("flood_cell_size", &SpectronConfig::flood_cell_size)
      .def_readwrite("flood_cell_hard", &SpectronConfig::flood_cell_hard)
      .def_readwrite("edge_margin", &SpectronConfig::edge_margin)
      .def_readwrite("min_sigma_rms", &SpectronConfig::min_sigma_rms)
      .def_readwrite("beam_size", &SpectronConfig::beam_size)
      .def_readwrite("fixed_beam", &SpectronConfig::fixed_beam)
      .def_readwrite("fixed_kernel", &SpectronConfig::fixed_kernel)
      .def_readwrite("fixed_halfsize", &SpectronConfig::fixed_halfsize)
      .def_readwrite("fixed_bmaj", &SpectronConfig::fixed_bmaj)
      .def_readwrite("dip_x", &SpectronConfig::dip_x)
      .def_readwrite("dip_y", &SpectronConfig::dip_y)
      .def_readwrite("dip_flux", &SpectronConfig::dip_flux)
      .def_readwrite("dipole_radius", &SpectronConfig::dipole_radius);

  m.def("process_plane_spectron", &process_plane_spectron, py::arg("config"), py::arg("cube"),
        py::arg("stokes_index"), py::arg("u_index"), py::arg("nonzero_gate"), py::arg("weights"),
        py::arg("chanwidth"), py::arg("accept_mask"), py::arg("mean_image"), py::arg("snr_cutoff"),
        py::arg("flux_cutoff"), py::arg("selfnoise_offset"), py::arg("dde_noise"), py::arg("nm_noise"),
        py::arg("nm_noise_band"), py::arg("noise_scale_sqrt"), py::arg("selfnoise"), py::arg("baseline_flux"),
        py::arg("bmaj"), py::arg("bmin"), py::arg("bpa"), py::arg("slice_threshold"), py::arg("pb_ivar"),
        py::arg("accumulators") = py::none(), py::arg("use_gpu") = false,
        "spectron's process_plane for one (interval, Stokes) plane; modifies `cube` in place as procres does");
  m.def("process_lot_spectron", &process_lot_spectron, py::arg("config"), py::arg("cube"), py::arg("planes"),
        py::arg("groups"), py::arg("chanwidth"), py::arg("baseline_flux"), py::arg("num_threads") = 0,
        py::arg("use_gpu") = false,
        "spectron's process_plane for every (interval, Stokes) plane of one lot, in parallel; modifies `cube` in place");
  m.def("max_to_std_ratio", [](size_t n) { return plane_lot::detail::max_to_std_ratio(n); });
  m.attr("SPECTRON_KERNEL_VERSION") = 7;
}
} // namespace
} // namespace breifast

void init_plane_lot_bindings(pybind11::module_ &m)
{
  m.def("process_lot", &breifast::process_lot, pybind11::arg("planes"), pybind11::arg("stokes_groups"),
        pybind11::arg("band_slices"), pybind11::arg("baseline_flux") = pybind11::none(), pybind11::arg("subtract_mean"),
        pybind11::arg("use_rms_noise_estimator") = true, pybind11::arg("boxsize"), pybind11::arg("inner_boxsize") = 10,
        pybind11::arg("ddenoise_scaling_factor") = 1.0f, pybind11::arg("full_bandwidth"),
        pybind11::arg("reject_noise_threshold") = 0.0f, pybind11::arg("histogram_detail") = 0,
        pybind11::arg("max_sigma_bin") = 200, pybind11::arg("threshold"), pybind11::arg("save_stat_cubes") = false,
        pybind11::arg("beam_size_enabled") = false, pybind11::arg("fixed_beam_kernel") = pybind11::none(),
        pybind11::arg("fixed_beam_halfsize") = 0, pybind11::arg("num_threads") = 0,
        pybind11::arg("use_gpu") = false);
}

PYBIND11_MODULE(breifast_helpers, m)
{
#ifdef BREIFAST_HAVE_GPU
  m.attr("has_gpu") = true;
  breifast::gpu::require_cuda_device();
  breifast::gpu::use_pinned_host_memory();
#else
  m.attr("has_gpu") = false;
#endif

  xt::import_numpy();
  init_plane_lot_bindings(m);
  breifast::init_spectron_bindings(m);
}