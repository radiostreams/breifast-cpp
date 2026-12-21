#include "plane_lot_dispatch.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "host_copies.hpp"
#include "numa_parallel.hpp"

#ifdef BREIFAST_HAVE_GPU
#include "gpu/gpu_device.hpp"
#include "gpu/gpu_plane.hpp"
#endif

namespace breifast
{
namespace py = pybind11;

namespace
{
template <typename T> bool is_dtype(const py::array &a)
{
  return a.dtype().equal(py::dtype::of<T>());
}

std::string where(const char *name)
{
  return std::string("spectron: ") + name;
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
  {
    throw std::invalid_argument(where(name) + ": planes must be (ny, nx)");
  }
}

/**
 * \brief Checks that the data of `a` is aligned to its dtype: the kernels read and write it through typed pointers,
 *        and aligning it is the caller's job (np.require(a, requirements="A")).
 *
 * \param a     the array to check
 * \param name  the argument's name, for the error message
 */
void check_aligned(const py::array &a, const char *name)
{
  if ((a.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) == 0)
  {
    throw std::invalid_argument(where(name) + ": the array's data is not aligned to its dtype");
  }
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
 * \brief Whether the kernel can work in `cube` itself: C-contiguous planes, and channels a whole number of floats apart,
 *        in increasing order and not overlapping.
 *
 * Anything else (a reversed channel axis, a band stride of 0, overlapping bands) goes through a C-contiguous copy.
 *
 * \param cube  the (..., nfreq, [time,] ny, nx) cube, channels on axis 1
 * \return true when the kernel can take pointers into it
 */
bool direct_cube(const py::array &cube)
{
  const auto nd = cube.ndim();
  const py::ssize_t plane_bytes = cube.shape(nd - 2) * cube.shape(nd - 1) * cube.itemsize();
  return contiguous_planes(cube) && cube.strides(1) % cube.itemsize() == 0 && cube.strides(1) >= plane_bytes;
}

/**
 * \brief Checks that the last two axes of `a` are a C-contiguous, aligned (ny, nx) plane.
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
  check_aligned(a, name);
  if (!contiguous_planes(a))
  {
    throw std::invalid_argument(where(name) + ": planes must be C-contiguous");
  }
}

/**
 * \brief Checks the settings the kernels take as given: a plane of at most 2^31 - 1 pixels, which they index with
 *        32-bit signed integers, sizes that are not negative, a fixed beam kernel of (2 fixed_halfsize + 1)^2 values, a
 *        max_sigma_bin between 1 and 1536, band slices inside the channels and as many dipole y, x and flux values.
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
  if (config.boxsize > std::numeric_limits<std::uint16_t>::max())
  {
    throw std::invalid_argument(where("config") + ": boxsize must be at most 65535");
  }
  if (config.fixed_beam)
  {
    const std::uint64_t side = 2 * static_cast<std::uint64_t>(config.fixed_halfsize) + 1;
    if (config.fixed_kernel.size() != side * side)
    {
      throw std::invalid_argument(where("config") + ": fixed_kernel must hold (2 * fixed_halfsize + 1)^2 values");
    }
  }
  if (config.max_sigma_bin <= 0 || config.max_sigma_bin > 1536)
  {
    throw std::invalid_argument(where("config") + ": max_sigma_bin must be between 1 and 1536");
  }
  std::set<std::string> labels;
  for (const auto &slice : config.band_slices)
  {
    if (slice.start < 0 || slice.stop <= slice.start || slice.stop > config.nfreq)
    {
      throw std::invalid_argument(where("config") + ": band slice " + slice.label + " has the channel range [" +
                                  std::to_string(slice.start) + ", " + std::to_string(slice.stop) +
                                  "), empty or outside the " + std::to_string(config.nfreq) + " channels");
    }
    if (!labels.insert(slice.label).second)
    {
      throw std::invalid_argument(where("config") + ": band slice label " + slice.label + " is used twice");
    }
  }
  if (config.dipole_source_y.size() != config.dipole_source_x.size() ||
      config.dipole_source_flux.size() != config.dipole_source_x.size())
  {
    throw std::invalid_argument(where("config") +
                                ": dipole_source_x, dipole_source_y and dipole_source_flux must have the same length");
  }
}

/**
 * \brief Copies a per-run (ny, nx) image into `out` as a C-contiguous plane.
 *
 * \return the copy's data, or nullptr for None
 */
template <typename T>
const T *copy_plane(const py::object &o, HostVector<T> &out, py::ssize_t ny, py::ssize_t nx, const char *name)
{
  if (o.is_none())
  {
    return nullptr;
  }
  py::array a = o;
  if (a.ndim() != 2 || !is_dtype<T>(a))
  {
    throw std::invalid_argument(where(name) + ": expected a 2D array of the right dtype");
  }
  check_shape(a, ny, nx, name);
  check_aligned(a, name);
  out.resize(static_cast<size_t>(ny * nx));
  gather_planes<T>(static_cast<const char *>(a.data()), 1, 0, a.strides(0), a.strides(1), ny, nx, out.data());
  return out.data();
}

/**
 * \brief Copies a per-run (nfreq, ny, nx) image into `out` as C-contiguous planes.
 *
 * An image with one band, or with a band axis of stride 0, is copied as one plane that every band reads.
 *
 * \return the copy, or an empty BandArray for None
 */
template <typename T>
BandArray<T> copy_bands(const py::object &o, HostVector<T> &out, py::ssize_t nfreq, py::ssize_t ny, py::ssize_t nx,
                        const char *name)
{
  BandArray<T> b;
  if (o.is_none())
  {
    return b;
  }
  py::array a = o;
  if (a.ndim() != 3 || !is_dtype<T>(a) || (a.shape(0) != nfreq && a.shape(0) != 1))
  {
    throw std::invalid_argument(where(name) + ": expected a (nfreq, ny, nx) array of the right dtype");
  }
  check_shape(a, ny, nx, name);
  check_aligned(a, name);
  const py::ssize_t nb = a.shape(0) == 1 || a.strides(0) == 0 ? 1 : nfreq;
  out.resize(static_cast<size_t>(nb * ny * nx));
  gather_planes<T>(static_cast<const char *>(a.data()), nb, a.strides(0), a.strides(1), a.strides(2), ny, nx,
                   out.data());
  b.data = out.data();
  b.band_stride = nb == 1 ? 0 : ny * nx;
  return b;
}

template <typename T> std::vector<T> vec1(const py::object &o, py::ssize_t n, const char *name)
{
  if (o.is_none())
  {
    return {};
  }
  auto a = py::array_t<T, py::array::forcecast>::ensure(o);
  if (!a || a.ndim() != 1 || a.shape(0) != n)
  {
    throw std::invalid_argument(where(name) + ": expected a 1D array of length nfreq");
  }
  check_aligned(a, name);
  std::vector<T> v(static_cast<size_t>(n));
  for (py::ssize_t i = 0; i < n; ++i)
  {
    v[i] = a.at(i);
  }
  return v;
}

/**
 * \brief vec1() for an argument the kernels read for every channel: None is refused.
 */
template <typename T> std::vector<T> required_vec1(const py::object &o, py::ssize_t n, const char *name)
{
  if (o.is_none())
  {
    throw std::invalid_argument(where(name) + ": required, got None");
  }
  return vec1<T>(o, n, name);
}

/**
 * \brief The plane's nfreq channel weights: required_vec1(), with no negative weight.
 */
std::vector<float> plane_weights(const py::object &o, py::ssize_t nfreq)
{
  std::vector<float> weights = required_vec1<float>(o, nfreq, "weights");
  if (std::any_of(weights.begin(), weights.end(), [](const float w) { return w < 0.F; }))
  {
    throw std::invalid_argument(where("weights") + ": the weights must not be negative");
  }
  return weights;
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
  {
    hists.append(h ? py::object(to_numpy(std::move(*h), {static_cast<py::ssize_t>(2 * config.max_sigma_bin)}))
                   : py::none());
  }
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
  {
    r["variance"] = py::none();
  }
  return r;
}

/**
 * \brief `d[key]`, or None when the dict has no such key.
 */
py::object get(const py::dict &d, const char *key)
{
  return d.contains(key) ? py::object(d[key]) : py::object(py::none());
}

/**
 * \brief Checks that every key of `d` is one of `keys`.
 *
 * \param d     the dict
 * \param keys  the keys it may have
 * \param name  the dict's name, for the error message
 */
void check_keys(const py::dict &d, const std::vector<std::string> &keys, const char *name)
{
  for (const auto &item : d)
  {
    const auto key = item.first.cast<std::string>();
    if (std::find(keys.begin(), keys.end(), key) == keys.end())
    {
      throw std::invalid_argument(where(name) + ": unknown key " + key);
    }
  }
}

/**
 * \brief Checks an array the planes add into: a writeable, C-contiguous float64 numpy array, (ny, nx) or
 *        (lead, ny, nx).
 *
 * finish copies into the array after the run is built: anything else, such as a list, would be turned into a numpy
 * copy that is gone by then.
 *
 * \param o     the array
 * \param lead  the size of the first axis of a 3D array, or 0 for a 2D one
 * \param ny    rows per plane
 * \param nx    columns per plane
 * \param name  the array's name, for the error message
 * \return the array
 */
py::array checked_sum(const py::object &o, py::ssize_t lead, py::ssize_t ny, py::ssize_t nx, const char *name)
{
  if (!py::isinstance<py::array>(o))
  {
    throw std::invalid_argument(where(name) + ": expected a numpy array");
  }
  py::array a = o;
  if (!is_dtype<double>(a) || !a.writeable() || a.ndim() != (lead ? 3 : 2) || (lead && a.shape(0) != lead) ||
      a.strides(0) != (lead ? ny * nx : nx) * 8)
  {
    throw std::invalid_argument(where(name) + ": expected a writeable contiguous float64 array");
  }
  check_planes(a, ny, nx, name);
  return a;
}

/**
 * \brief Copies the arrays every plane of a Stokes slot shares into a group, and points the group's inputs at them.
 *
 * Leaves the per-plane fields (cube slots, nonzero gate, weights, beam) and slice_threshold to the caller. pb_ivar and
 * the accumulators are copied too; the group keeps where they came from, for finish.
 *
 * \param run            [in,out] the run: its settings, and the maxima and locks the group points to
 * \param d              the group's arrays by name: accept_mask, mean_image, snr_cutoff, flux_cutoff,
 *                       selfnoise_offset, dde_noise, nm_noise, nm_noise_band, noise_scale_sqrt, selfnoise, pb_ivar,
 *                       accumulators (the names of SpectronPlaneInputs::Accumulators, which defines them)
 * \param chanwidth      the run's nfreq channel widths
 * \param baseline_flux  the run's copy of the baseline image, or nullptr
 * \return the group
 */
SpectronGroup make_group(SpectronRun &run, const py::dict &d, const std::vector<float> &chanwidth,
                         const float *baseline_flux)
{
  check_keys(d,
             {"accept_mask", "mean_image", "nm_noise_band", "snr_cutoff", "flux_cutoff", "selfnoise_offset",
              "dde_noise", "nm_noise", "noise_scale_sqrt", "selfnoise", "pb_ivar", "accumulators"},
             "groups");
  const SpectronConfig &config = run.config;
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  SpectronGroup group;
  SpectronPlaneInputs &in = group.inputs;
  in.chanwidth = chanwidth;
  in.accept_mask = copy_bands<uint8_t>(py::array(get(d, "accept_mask")).view("uint8"), group.accept_mask, nfreq, ny,
                                       nx, "accept_mask");
  in.mean_image = copy_bands<float>(get(d, "mean_image"), group.mean_image, nfreq, ny, nx, "mean_image");
  if (config.subtract_mean && !in.mean_image)
  {
    throw std::invalid_argument(where("mean_image") + ": needed with subtract_mean");
  }
  in.snr_cutoff = copy_bands<float>(get(d, "snr_cutoff"), group.snr_cutoff, nfreq, ny, nx, "snr_cutoff");
  in.flux_cutoff = copy_bands<float>(get(d, "flux_cutoff"), group.flux_cutoff, nfreq, ny, nx, "flux_cutoff");
  in.selfnoise_offset =
      copy_plane<float>(get(d, "selfnoise_offset"), group.selfnoise_offset, ny, nx, "selfnoise_offset");
  in.dde_noise = copy_plane<float>(get(d, "dde_noise"), group.dde_noise, ny, nx, "dde_noise");
  in.nm_noise = copy_plane<float>(get(d, "nm_noise"), group.nm_noise, ny, nx, "nm_noise");
  in.selfnoise = copy_plane<float>(get(d, "selfnoise"), group.selfnoise, ny, nx, "selfnoise");
  if (!in.selfnoise_offset || !in.dde_noise || !in.nm_noise || !in.selfnoise)
  {
    throw std::invalid_argument(where("noise terms") + ": selfnoise_offset, dde_noise, nm_noise and selfnoise are required");
  }
  in.nm_noise_band = copy_bands<float>(get(d, "nm_noise_band"), group.nm_noise_band, nfreq, ny, nx, "nm_noise_band");
  in.noise_scale_sqrt =
      copy_plane<float>(get(d, "noise_scale_sqrt"), group.noise_scale_sqrt, ny, nx, "noise_scale_sqrt");
  in.baseline_flux = baseline_flux;
  const py::object pb_ivar = get(d, "pb_ivar");
  if (!pb_ivar.is_none())
  {
    py::array pb_ivar_array = checked_sum(pb_ivar, nfreq, ny, nx, "pb_ivar");
    group.caller_pb_ivar = static_cast<double *>(pb_ivar_array.mutable_data());
    group.pb_ivar = HostVector<double>(group.caller_pb_ivar, group.caller_pb_ivar + pb_ivar_array.size());
    in.pb_ivar = group.pb_ivar.data();
    in.pb_ivar_locks = run.pb_ivar_locks;
  }

  const py::object accumulators = get(d, "accumulators");
  if (!accumulators.is_none())
  {
    // procres' variance accumulators, as a dict of the arrays process_plane_result adds into
    const py::dict acc = accumulators;
    check_keys(acc,
               {"spvar_sum", "spskew_sum", "spkurt_sum", "spinvvar_sum", "spmodel_sum", "spvar_counts", "pb_var_sum",
                "pb_var_counts"},
               "accumulators");
    if (run.spvar_max.empty())
    {
      throw std::invalid_argument(where("accumulators") + ": need the run's spvar_max and spkurt_max");
    }
    for (const char *key : {"spvar_counts", "pb_var_counts"})
    {
      if (!py::isinstance<py::array>(py::object(acc[key])))
      {
        throw std::invalid_argument(where(key) + ": expected a numpy array"); // as in checked_sum
      }
    }
    py::array cnt = acc["spvar_counts"];
    py::array pbc = acc["pb_var_counts"];
    if (!is_dtype<int64_t>(cnt) || cnt.ndim() != 2 || !cnt.writeable() || !is_dtype<int64_t>(pbc) ||
        pbc.ndim() != 1 || pbc.shape(0) != nfreq || !pbc.writeable() || pbc.strides(0) != 8)
    {
      throw std::invalid_argument(where("counts") + ": expected writeable int64 spvar_counts (ny, nx), pb_var_counts (nfreq)");
    }
    check_planes(cnt, ny, nx, "spvar_counts");
    check_aligned(pbc, "pb_var_counts");
    SpectronPlaneInputs::Accumulators &sums = in.accumulate.emplace();
    SpectronPlaneInputs::Accumulators &caller_sums = group.caller_sums.emplace();

    py::array spvar_sum = checked_sum(acc["spvar_sum"], 0, ny, nx, "spvar_sum");
    caller_sums.spvar_sum = static_cast<double *>(spvar_sum.mutable_data());
    group.spvar_sum = HostVector<double>(caller_sums.spvar_sum, caller_sums.spvar_sum + spvar_sum.size());
    sums.spvar_sum = group.spvar_sum.data();

    py::array spskew_sum = checked_sum(acc["spskew_sum"], 0, ny, nx, "spskew_sum");
    caller_sums.spskew_sum = static_cast<double *>(spskew_sum.mutable_data());
    group.spskew_sum = HostVector<double>(caller_sums.spskew_sum, caller_sums.spskew_sum + spskew_sum.size());
    sums.spskew_sum = group.spskew_sum.data();

    py::array spkurt_sum = checked_sum(acc["spkurt_sum"], 0, ny, nx, "spkurt_sum");
    caller_sums.spkurt_sum = static_cast<double *>(spkurt_sum.mutable_data());
    group.spkurt_sum = HostVector<double>(caller_sums.spkurt_sum, caller_sums.spkurt_sum + spkurt_sum.size());
    sums.spkurt_sum = group.spkurt_sum.data();

    py::array spinvvar_sum = checked_sum(acc["spinvvar_sum"], 0, ny, nx, "spinvvar_sum");
    caller_sums.spinvvar_sum = static_cast<double *>(spinvvar_sum.mutable_data());
    group.spinvvar_sum =
        HostVector<double>(caller_sums.spinvvar_sum, caller_sums.spinvvar_sum + spinvvar_sum.size());
    sums.spinvvar_sum = group.spinvvar_sum.data();

    py::array spmodel_sum = checked_sum(acc["spmodel_sum"], 0, ny, nx, "spmodel_sum");
    caller_sums.spmodel_sum = static_cast<double *>(spmodel_sum.mutable_data());
    group.spmodel_sum = HostVector<double>(caller_sums.spmodel_sum, caller_sums.spmodel_sum + spmodel_sum.size());
    sums.spmodel_sum = group.spmodel_sum.data();

    caller_sums.spvar_counts = static_cast<int64_t *>(cnt.mutable_data());
    group.spvar_counts = HostVector<int64_t>(caller_sums.spvar_counts, caller_sums.spvar_counts + cnt.size());
    sums.spvar_counts = group.spvar_counts.data();

    py::array pb_var_sum = checked_sum(acc["pb_var_sum"], nfreq, ny, nx, "pb_var_sum");
    caller_sums.pb_var_sum = static_cast<double *>(pb_var_sum.mutable_data());
    group.pb_var_sum = HostVector<double>(caller_sums.pb_var_sum, caller_sums.pb_var_sum + pb_var_sum.size());
    sums.pb_var_sum = group.pb_var_sum.data();

    caller_sums.pb_var_counts = static_cast<int64_t *>(pbc.mutable_data());
    group.pb_var_counts = HostVector<int64_t>(caller_sums.pb_var_counts, caller_sums.pb_var_counts + pbc.size());
    sums.pb_var_counts = group.pb_var_counts.data();

    sums.spvar_max = run.spvar_max.data();
    sums.spkurt_max = run.spkurt_max.data();
    sums.nslots = static_cast<std::int32_t>(run.spvar_max.size() / static_cast<size_t>(ny * nx));
    sums.locks = run.sum_locks;
  }

  return group;
}

/**
 * \brief Checks that `slice_threshold` has one threshold per band slice.
 *
 * \param config           the run's settings
 * \param slice_threshold  the thresholds
 * \return `slice_threshold`
 */
std::vector<double> checked_thresholds(const SpectronConfig &config, std::vector<double> slice_threshold)
{
  if (slice_threshold.size() != config.band_slices.size())
  {
    throw std::invalid_argument(where("slice_threshold") + ": one threshold per band slice");
  }
  return slice_threshold;
}

/**
 * \brief Builds a run: checks its settings and copies the baseline image and every group's arrays into memory the run
 *        owns.
 *
 * The arrays the planes add into (pb_ivar, the accumulators and the maxima) are copied too; finish copies them back.
 *
 * \param config         the run's settings, copied
 * \param groups         one dict per Stokes slot, as make_group takes
 * \param chanwidth      nfreq channel widths
 * \param baseline_flux  (ny, nx) float32 baseline image, or None
 * \param spvar_max      (nslots, ny, nx) float64 maxima every plane of a group with accumulators takes the max into,
 *                       or None
 * \param spkurt_max     the same for the fourth powers, or None
 * \param use_gpu        run the planes on the GPU instead of the CPU
 * \return the run
 */
std::unique_ptr<SpectronRun> make_run(const SpectronConfig &config, const py::list &groups, py::object chanwidth,
                                      py::object baseline_flux, py::object spvar_max, py::object spkurt_max,
                                      bool use_gpu)
{
  check_config(config);
  if (use_gpu)
  {
#ifdef BREIFAST_HAVE_GPU
    gpu::require_cuda_device();
#else
    throw std::runtime_error("breifast_helpers built without GPU support");
#endif
  }
  auto run = std::make_unique<SpectronRun>();
  run->config = config;
  run->use_gpu = use_gpu;
  const std::vector<float> widths = required_vec1<float>(chanwidth, config.nfreq, "chanwidth");
  const float *baseline = copy_plane<float>(baseline_flux, run->baseline_flux, config.ny, config.nx, "baseline_flux");
  if (spvar_max.is_none() != spkurt_max.is_none())
  {
    throw std::invalid_argument(where("spvar_max") + ": spvar_max and spkurt_max go together");
  }
  if (!spvar_max.is_none())
  {
    const py::array spvar_max_dims = spvar_max;
    if (spvar_max_dims.ndim() != 3)
    {
      throw std::invalid_argument(where("spvar_max") + ": expected a (nslots, ny, nx) array");
    }
    const py::ssize_t n_slots = spvar_max_dims.shape(0);

    py::array spvar_max_array = checked_sum(spvar_max, n_slots, config.ny, config.nx, "spvar_max");
    run->caller_spvar_max = static_cast<double *>(spvar_max_array.mutable_data());
    run->spvar_max = HostVector<double>(run->caller_spvar_max, run->caller_spvar_max + spvar_max_array.size());

    py::array spkurt_max_array = checked_sum(spkurt_max, n_slots, config.ny, config.nx, "spkurt_max");
    run->caller_spkurt_max = static_cast<double *>(spkurt_max_array.mutable_data());
    run->spkurt_max = HostVector<double>(run->caller_spkurt_max, run->caller_spkurt_max + spkurt_max_array.size());
  }
  for (const auto &item : groups)
  {
    run->groups.push_back(make_group(*run, py::reinterpret_borrow<py::dict>(item), widths, baseline));
  }
#ifdef BREIFAST_HAVE_GPU
  if (use_gpu)
  {
    run->gpu_run = gpu::upload_run(*run);
  }
#endif
  return run;
}

/**
 * \brief Copies the run's pb_ivar, accumulators and maxima back into the caller's arrays, once the planes are done;
 *        on the GPU, from the device into the run's buffers first.
 *
 * \param run  [in,out] the run
 */
void finish_run(SpectronRun &run)
{
  py::gil_scoped_release release;
#ifdef BREIFAST_HAVE_GPU
  if (run.gpu_run)
  {
    gpu::download_run(*run.gpu_run, run);
  }
#endif
  std::copy(run.spvar_max.begin(), run.spvar_max.end(), run.caller_spvar_max);
  std::copy(run.spkurt_max.begin(), run.spkurt_max.end(), run.caller_spkurt_max);
  for (const SpectronGroup &group : run.groups)
  {
    std::copy(group.pb_ivar.begin(), group.pb_ivar.end(), group.caller_pb_ivar);
    if (group.caller_sums)
    {
      const SpectronPlaneInputs::Accumulators &caller_sums = *group.caller_sums;
      std::copy(group.spvar_sum.begin(), group.spvar_sum.end(), caller_sums.spvar_sum);
      std::copy(group.spskew_sum.begin(), group.spskew_sum.end(), caller_sums.spskew_sum);
      std::copy(group.spkurt_sum.begin(), group.spkurt_sum.end(), caller_sums.spkurt_sum);
      std::copy(group.spinvvar_sum.begin(), group.spinvvar_sum.end(), caller_sums.spinvvar_sum);
      std::copy(group.spmodel_sum.begin(), group.spmodel_sum.end(), caller_sums.spmodel_sum);
      std::copy(group.spvar_counts.begin(), group.spvar_counts.end(), caller_sums.spvar_counts);
      std::copy(group.pb_var_sum.begin(), group.pb_var_sum.end(), caller_sums.pb_var_sum);
      std::copy(group.pb_var_counts.begin(), group.pb_var_counts.end(), caller_sums.pb_var_counts);
    }
  }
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
    {
      throw std::invalid_argument(where("beam") + ": per-band bmaj/bmin/bpa needed for the per-plane beam");
    }
  }
}

/**
 * \brief spectron's process_plane for one (interval, Stokes) plane.
 *
 * \param run              the run
 * \param cube             writeable float32 (stokes, nfreq, ny, nx) array, modified in place as procres does
 * \param group            the run's group of the plane's Stokes slot
 * \param stokes_index     the plane's slot in `cube`
 * \param u_index          U's slot in `cube` for P, else None
 * \param nonzero_gate     nfreq flags of the channels with data
 * \param weights          nfreq channel weights, not negative
 * \param bmaj             nfreq beam major axes, or None without a per-plane beam
 * \param bmin             nfreq beam minor axes, or None
 * \param bpa              nfreq beam position angles, or None
 * \param slice_threshold  one detection threshold per band slice
 * \return the dict cpp_kernel.py reads
 */
py::dict process_plane_spectron(const SpectronRun &run, py::array cube, std::size_t group, std::int32_t stokes_index,
                                py::object u_index, py::object nonzero_gate, py::object weights, py::object bmaj,
                                py::object bmin, py::object bpa, std::vector<double> slice_threshold)
{
  const SpectronConfig &config = run.config;
  if (group >= run.groups.size())
  {
    throw std::invalid_argument(where("group") + ": outside the run's groups");
  }
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  if (!is_dtype<float>(cube) || cube.ndim() != 4 || cube.shape(1) != nfreq || !cube.writeable())
  {
    throw std::invalid_argument(where("cube") + ": expected a writeable float32 (stokes, nfreq, ny, nx) array");
  }
  check_shape(cube, ny, nx, "cube");
  check_aligned(cube, "cube");
  const auto in_cube = [&](const std::int32_t index) { return index >= 0 && index < cube.shape(0); };
  if (!in_cube(stokes_index) || (!u_index.is_none() && !in_cube(u_index.cast<std::int32_t>())))
  {
    throw std::invalid_argument(where("stokes_index") + ": stokes_index or u_index outside the cube");
  }
  if (!u_index.is_none() && u_index.cast<std::int32_t>() == stokes_index)
  {
    throw std::invalid_argument(where("u_index") + ": u_index is the slot P is formed in");
  }
  // planes in another memory order (a store kept in (l, m) order, read as (m, l)), or channels the kernel cannot step
  // through (a reversed channel axis), are copied into C-contiguous buffers for the plane, and the slot the kernel
  // changes is written back after it
  const bool copy_cube = !direct_cube(cube);
  SpectronPlaneInputs in = run.groups[group].inputs;
  in.slice_threshold = checked_thresholds(config, std::move(slice_threshold));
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
  in.weights = plane_weights(weights, nfreq);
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
    if (run.use_gpu)
    {
      out = gpu::run_spectron_plane_gpu(*run.gpu_run, config, in, group);
    }
    else
    {
      process_spectron_plane(config, in, out);
    }
#else
    process_spectron_plane(config, in, out);
#endif
    if (copy_cube) // the kernel changes only the detection slot (P formed in it, single-band SNR planes)
    {
      scatter_planes<float>(slot_buf.data(), nfreq, slot, sb, sy, sx, ny, nx);
    }
  }

  return result_dict(config, std::move(out));
}

/**
 * \brief run_spectron_lot for one lot: every (interval, Stokes) plane of `cube`, in parallel, GIL released.
 *
 * \param run              the run
 * \param cube             writeable float32 (polarization, nfreq, time, ny, nx) lot, modified in place as procres does
 * \param planes           one dict per plane: time_index, stokes_index, u_index (None but for P), nonzero_gate,
 *                         weights, bmaj, bmin, bpa (None without a per-plane beam), group
 * \param slice_threshold  one list per group of the run, with one detection threshold per band slice
 * \param num_threads      threads of the CPU planes and of the cube copies; `<= 0` uses every core. The planes of a
 *                         GPU run run on its GPU slots, as many as the GPU memory allows, up to 16
 * \return one dict per plane, as process_plane_spectron returns, or {"error": message} for a plane that failed
 */
py::list process_lot_spectron(const SpectronRun &run, py::array cube, const py::list &planes,
                              std::vector<std::vector<double>> slice_threshold, int num_threads)
{
  const SpectronConfig &config = run.config;
  const py::ssize_t ny = config.ny;
  const py::ssize_t nx = config.nx;
  const py::ssize_t nfreq = config.nfreq;
  if (!is_dtype<float>(cube) || cube.ndim() != 5 || cube.shape(1) != nfreq || !cube.writeable())
  {
    throw std::invalid_argument(where("cube") +
                                ": expected a writeable float32 (polarization, nfreq, time, ny, nx) array");
  }
  check_shape(cube, ny, nx, "cube");
  check_aligned(cube, "cube");
  const bool copy_cube = !direct_cube(cube);
  if (slice_threshold.size() != run.groups.size())
  {
    throw std::invalid_argument(where("slice_threshold") + ": one list per group");
  }

  SpectronLot lot;
  for (size_t i = 0; i < run.groups.size(); ++i)
  {
    lot.groups.push_back(run.groups[i].inputs);
    lot.groups.back().slice_threshold = checked_thresholds(config, std::move(slice_threshold[i]));
  }

  // A cube whose (ny, nx) planes are not C-contiguous ((l, m) stores read as (m, l)) is run on a C-contiguous copy of
  // the (stokes, time) slots its planes use; the detection slots are written back after the lot.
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
    {
      throw std::invalid_argument(where("planes") + ": time_index, stokes_index or u_index outside the cube");
    }
    return base + stokes_index * cube.strides(0) + time_index * cube.strides(2);
  };
  const auto copy_of = [&](char *slot)
  {
    const auto [it, inserted] = copy_index.emplace(slot, copied_slots.size());
    if (inserted)
    {
      copied_slots.push_back(slot);
    }
    return it->second;
  };

  std::vector<std::pair<size_t, size_t>> plane_copies; // per plane: copy index of its slot and of U's (or SIZE_MAX)
  std::set<char *> written; // the slots the planes write into: their own, P formed in Q's
  std::set<char *> read_u;  // the U slots, which P planes only read
  for (const auto &item : planes)
  {
    const py::dict d = py::reinterpret_borrow<py::dict>(item);
    SpectronLotPlane plane;
    const auto time_index = d["time_index"].cast<std::int32_t>();
    char *slot = slot_of(d["stokes_index"].cast<std::int32_t>(), time_index);
    const py::object u_index = get(d, "u_index");
    char *slot_u = u_index.is_none() ? nullptr : slot_of(u_index.cast<std::int32_t>(), time_index);
    if (!written.insert(slot).second)
    {
      throw std::invalid_argument(where("planes") + ": two planes have the same stokes_index and time_index");
    }
    if (slot_u != nullptr)
    {
      read_u.insert(slot_u);
    }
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
    plane.weights = plane_weights(d["weights"], nfreq);
    plane_beam(config, get(d, "bmaj"), get(d, "bmin"), get(d, "bpa"), plane.bmaj, plane.bmin, plane.bpa);
    plane.group_index = d["group"].cast<size_t>();
    if (plane.group_index >= lot.groups.size())
    {
      throw std::invalid_argument(where("planes") + ": group outside the groups");
    }
    lot.planes.push_back(std::move(plane));
  }
  if (std::ranges::any_of(read_u, [&](char *slot_u) { return written.contains(slot_u); }))
  {
    throw std::invalid_argument(where("planes") + ": a P plane reads a U slot that a plane writes into");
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
    {
      numa_parallel_for(copied_slots.size(), num_threads,
                        [&](size_t begin, size_t end)
                        {
                          for (size_t i = begin; i < end; ++i)
                          {
                            gather_planes<float>(copied_slots[i], nfreq, sb, sy, sx, ny, nx,
                                                 copy.data() + i * slot_size);
                          }
                        });
    }
#ifdef BREIFAST_HAVE_GPU
    if (run.use_gpu)
    {
      results = gpu::run_spectron_lot_gpu(*run.gpu_run, config, lot, errors);
    }
    else
    {
      results = run_spectron_lot(config, lot, num_threads, errors);
    }
#else
    results = run_spectron_lot(config, lot, num_threads, errors);
#endif
    // the kernel changes only the detection slots (P formed in them, single-band SNR planes)
    if (copy_cube)
    {
      numa_parallel_for(detection_slots.size(), num_threads,
                        [&](size_t begin, size_t end)
                        {
                          for (size_t i = begin; i < end; ++i)
                          {
                            scatter_planes<float>(copy.data() + detection_slots[i] * slot_size, nfreq,
                                                  copied_slots[detection_slots[i]], sb, sy, sx, ny, nx);
                          }
                        });
    }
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
    {
      out.append(result_dict(config, std::move(results[i])));
    }
  }
  return out;
}

/**
 * \brief Registers the spectron bindings (SpectronConfig, SpectronRun, process_plane_spectron, process_lot_spectron,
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
            {
              c.band_slices.push_back({a, b, l});
            }
          },
          "Band slices as (start, stop, label), in procres' (forward) order")
      .def_readwrite("subtract_mean", &SpectronConfig::subtract_mean)
      .def_property(
          "noise_estimator", [](const SpectronConfig &c)
          { return c.noise_estimator == SpectronConfig::NoiseEstimator::rms ? "rms" : "mad"; },
          [](SpectronConfig &c, const std::string &s)
          {
            if (s == "rms")
            {
              c.noise_estimator = SpectronConfig::NoiseEstimator::rms;
            }
            else if (s == "mad")
            {
              c.noise_estimator = SpectronConfig::NoiseEstimator::mad;
            }
            else
            {
              throw std::invalid_argument("noise_estimator must be \"rms\" or \"mad\", not \"" + s + "\"");
            }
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
      .def_readwrite("dipole_source_x", &SpectronConfig::dipole_source_x)
      .def_readwrite("dipole_source_y", &SpectronConfig::dipole_source_y)
      .def_readwrite("dipole_source_flux", &SpectronConfig::dipole_source_flux)
      .def_readwrite("dipole_radius", &SpectronConfig::dipole_radius);

  // the run keeps `groups`, `spvar_max` and `spkurt_max` alive: finish copies into their arrays
  py::class_<SpectronRun>(m, "SpectronRun",
                          "One run of the spectron path: its settings and a copy of the arrays the planes read and add "
                          "into")
      .def(py::init(&make_run), py::arg("config"), py::arg("groups"), py::arg("chanwidth"), py::arg("baseline_flux"),
           py::arg("spvar_max") = py::none(), py::arg("spkurt_max") = py::none(), py::arg("use_gpu") = false,
           py::keep_alive<1, 3>(), py::keep_alive<1, 6>(), py::keep_alive<1, 7>())
      .def("finish", &finish_run, "Copies what the planes added back into the caller's arrays");

  m.def("process_plane_spectron", &process_plane_spectron, py::arg("run"), py::arg("cube"), py::arg("group"),
        py::arg("stokes_index"), py::arg("u_index"), py::arg("nonzero_gate"), py::arg("weights"), py::arg("bmaj"),
        py::arg("bmin"), py::arg("bpa"), py::arg("slice_threshold"),
        "spectron's process_plane for one (interval, Stokes) plane; modifies `cube` in place as procres does");
  m.def("process_lot_spectron", &process_lot_spectron, py::arg("run"), py::arg("cube"), py::arg("planes"),
        py::arg("slice_threshold"), py::arg("num_threads") = 0,
        "spectron's process_plane for every (interval, Stokes) plane of one lot, in parallel; modifies `cube` in place");
  m.def("max_to_std_ratio", [](size_t n) { return plane_lot::detail::max_to_std_ratio(n); });
  m.attr("SPECTRON_KERNEL_VERSION") = 8;
}
} // namespace
} // namespace breifast

PYBIND11_MODULE(breifast_helpers, m)
{
#ifdef BREIFAST_HAVE_GPU
  // a GPU build imports without a device too, and its runs use the CPU there
  const bool has_gpu = breifast::gpu::cuda_device_visible();
  m.attr("has_gpu") = has_gpu;
  if (has_gpu)
  {
    breifast::gpu::use_pinned_host_memory();
  }
#else
  m.attr("has_gpu") = false;
#endif

  breifast::init_spectron_bindings(m);
}