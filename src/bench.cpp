/**
 * \file bench.cpp
 * \brief Standalone executable that replays a spectron lot without Python, for timing and profiling (nsys, ncu).
 *
 * Reads a lot that scripts/convert_spectron_dump.py wrote from a cpp_kernel dump: manifest.json and one raw file per
 * array. Each repeat does what spectron_bench.py --dump does: builds the run (the groups' arrays copied, and uploaded
 * on the GPU), runs the lot on a fresh copy of the cube, then finishes the run (downloaded from the GPU).
 *
 * Usage: bench \<lot_dir\> [num_threads] [repeat] [warmup] [gpu]
 *   num_threads: threads of the CPU path, <= 0 for every core. Default 0.
 *   repeat: timed repeats. Default 5.
 *   warmup: repeats before them, not timed. Default 1.
 *   gpu: run the lot on the GPU (bench_gpu only).
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "plane_lot_dispatch.hpp"
#ifdef BREIFAST_BENCH_GPU
#include "gpu/gpu_device.hpp"
#include "gpu/gpu_plane.hpp"
#endif

namespace
{
using breifast::BandArray;
using breifast::HostVector;
using breifast::SpectronConfig;
using breifast::SpectronGroup;
using breifast::SpectronLot;
using breifast::SpectronLotPlane;
using breifast::SpectronPlaneInputs;
using breifast::SpectronPlaneResult;
using breifast::SpectronRun;
using nlohmann::json;

/**
 * \brief Reads the raw file of an array entry of the manifest.
 *
 * \param entry  the entry: {file, dtype, shape}
 * \param dir    the lot directory
 * \param dtype  the dtype the entry must have
 * \param out    [out] the values, in C order
 */
template <typename Vector> void read_array(const json &entry, const std::string &dir, const char *dtype, Vector &out)
{
  const std::string path = dir + "/" + entry.at("file").get<std::string>();
  if (entry.at("dtype").get<std::string>() != dtype)
  {
    throw std::runtime_error(path + ": expected " + dtype);
  }
  const auto shape = entry.at("shape").get<std::vector<size_t>>();
  out.resize(std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>()));
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char *>(out.data()),
          static_cast<std::streamsize>(out.size() * sizeof(typename Vector::value_type)));
  if (!in)
  {
    throw std::runtime_error("failed to read " + path);
  }
}

/**
 * \brief The run's settings, as spectron_bench.py sets them from the dump; a key the manifest leaves out keeps its
 *        default.
 */
SpectronConfig read_config(const json &j)
{
  SpectronConfig config;
  config.ny = j.at("ny").get<std::int32_t>();
  config.nx = j.at("nx").get<std::int32_t>();
  config.nfreq = j.at("nfreq").get<std::int32_t>();
  for (const auto &slice : j.at("band_slices"))
  {
    config.band_slices.push_back(
        {slice.at(0).get<std::int32_t>(), slice.at(1).get<std::int32_t>(), slice.at(2).get<std::string>()});
  }
  config.subtract_mean = j.value("subtract_mean", config.subtract_mean);
  const std::string estimator = j.value("noise_estimator", std::string("rms"));
  if (estimator != "rms" && estimator != "mad")
  {
    throw std::invalid_argument("noise_estimator must be \"rms\" or \"mad\", not \"" + estimator + "\"");
  }
  config.noise_estimator =
      estimator == "rms" ? SpectronConfig::NoiseEstimator::rms : SpectronConfig::NoiseEstimator::mad;
  config.boxsize = j.value("boxsize", config.boxsize);
  config.inner_boxsize = j.value("inner_boxsize", config.inner_boxsize);
  config.noise_floor_excess = j.value("noise_floor_excess", config.noise_floor_excess);
  config.selfnoise_bandwidth_scaling = j.value("selfnoise_bandwidth_scaling", config.selfnoise_bandwidth_scaling);
  config.ddenoise_scaling_factor = j.value("ddenoise_scaling_factor", config.ddenoise_scaling_factor);
  config.full_bandwidth = j.value("full_bandwidth", config.full_bandwidth);
  config.reject_noise_threshold = j.value("reject_noise_threshold", config.reject_noise_threshold);
  config.histogram_detail = j.value("histogram_detail", config.histogram_detail);
  config.max_sigma_bin = j.value("max_sigma_bin", config.max_sigma_bin);
  config.skip_detection = j.value("skip_detection", config.skip_detection);
  config.nominal_peaks = j.value("nominal_peaks", config.nominal_peaks);
  config.threshold = j.value("threshold", config.threshold);
  config.flood_cell_max = j.value("flood_cell_max", config.flood_cell_max);
  config.flood_cell_size = j.value("flood_cell_size", config.flood_cell_size);
  config.flood_cell_hard = j.value("flood_cell_hard", config.flood_cell_hard);
  config.edge_margin = j.value("edge_margin", config.edge_margin);
  config.min_sigma_rms = j.value("min_sigma_rms", config.min_sigma_rms);
  config.beam_size = j.value("beam_size", config.beam_size);
  config.fixed_beam = j.value("fixed_beam", config.fixed_beam);
  config.fixed_kernel = j.value("fixed_kernel", config.fixed_kernel);
  config.fixed_halfsize = j.value("fixed_halfsize", config.fixed_halfsize);
  config.fixed_bmaj = j.value("fixed_bmaj", config.fixed_bmaj);
  config.dipole_source_x = j.value("dipole_source_x", config.dipole_source_x);
  config.dipole_source_y = j.value("dipole_source_y", config.dipole_source_y);
  config.dipole_source_flux = j.value("dipole_source_flux", config.dipole_source_flux);
  config.dipole_radius = j.value("dipole_radius", config.dipole_radius);
  return config;
}

/**
 * \brief A group's arrays as the manifest gives them, in pageable memory: the dict procres passes to SpectronRun. An
 *        array the manifest leaves out is empty.
 */
struct GroupArrays
{
  std::vector<double> slice_threshold;
  bool pb_ivar = false;
  std::vector<std::uint8_t> accept_mask;
  std::vector<float> mean_image;
  std::vector<float> snr_cutoff;
  std::vector<float> flux_cutoff;
  std::vector<float> nm_noise_band;
  std::vector<float> selfnoise_offset;
  std::vector<float> dde_noise;
  std::vector<float> nm_noise;
  std::vector<float> noise_scale_sqrt;
  std::vector<float> selfnoise;
};

GroupArrays read_group(const json &j, const std::string &dir)
{
  GroupArrays arrays;
  arrays.slice_threshold = j.at("slice_threshold").get<std::vector<double>>();
  arrays.pb_ivar = j.at("pb_ivar").get<bool>();
  const auto read = [&](const char *name, const char *dtype, auto &out)
  {
    if (j.contains(name))
    {
      read_array(j.at(name), dir, dtype, out);
    }
  };
  read("accept_mask", "uint8", arrays.accept_mask);
  read("mean_image", "float32", arrays.mean_image);
  read("snr_cutoff", "float32", arrays.snr_cutoff);
  read("flux_cutoff", "float32", arrays.flux_cutoff);
  read("nm_noise_band", "float32", arrays.nm_noise_band);
  read("selfnoise_offset", "float32", arrays.selfnoise_offset);
  read("dde_noise", "float32", arrays.dde_noise);
  read("nm_noise", "float32", arrays.nm_noise);
  read("noise_scale_sqrt", "float32", arrays.noise_scale_sqrt);
  read("selfnoise", "float32", arrays.selfnoise);
  return arrays;
}

/**
 * \brief Copies a per-run (ny, nx) image into memory the group owns, as the bindings' copy_plane.
 *
 * \return the copy's data, or nullptr for an empty image
 */
template <typename T> const T *copy_plane(const std::vector<T> &image, HostVector<T> &out)
{
  if (image.empty())
  {
    return nullptr;
  }
  out = HostVector<T>(image.begin(), image.end());
  return out.data();
}

/**
 * \brief Copies a per-run (nfreq, ny, nx) or (1, ny, nx) image into memory the group owns, as the bindings'
 *        copy_bands: one plane is read by every band.
 *
 * \return the copy, or an empty BandArray for an empty image
 */
template <typename T> BandArray<T> copy_bands(const std::vector<T> &image, HostVector<T> &out, size_t plane_size)
{
  BandArray<T> bands;
  if (image.empty())
  {
    return bands;
  }
  out = HostVector<T>(image.begin(), image.end());
  bands.data = out.data();
  bands.band_stride = out.size() == plane_size ? 0 : static_cast<std::ptrdiff_t>(plane_size);
  return bands;
}

/**
 * \brief A group of the run, as the bindings' make_group builds it; pb_ivar and the accumulators start at zero.
 */
SpectronGroup make_group(SpectronRun &run, const GroupArrays &arrays, const std::vector<float> &chanwidth,
                         const float *baseline_flux)
{
  const SpectronConfig &config = run.config;
  const auto plane_size = static_cast<size_t>(config.ny) * static_cast<size_t>(config.nx);
  const auto nfreq = static_cast<size_t>(config.nfreq);
  SpectronGroup group;
  SpectronPlaneInputs &in = group.inputs;
  in.chanwidth = chanwidth;
  in.accept_mask = copy_bands(arrays.accept_mask, group.accept_mask, plane_size);
  in.mean_image = copy_bands(arrays.mean_image, group.mean_image, plane_size);
  in.snr_cutoff = copy_bands(arrays.snr_cutoff, group.snr_cutoff, plane_size);
  in.flux_cutoff = copy_bands(arrays.flux_cutoff, group.flux_cutoff, plane_size);
  in.nm_noise_band = copy_bands(arrays.nm_noise_band, group.nm_noise_band, plane_size);
  in.selfnoise_offset = copy_plane(arrays.selfnoise_offset, group.selfnoise_offset);
  in.dde_noise = copy_plane(arrays.dde_noise, group.dde_noise);
  in.nm_noise = copy_plane(arrays.nm_noise, group.nm_noise);
  in.noise_scale_sqrt = copy_plane(arrays.noise_scale_sqrt, group.noise_scale_sqrt);
  in.selfnoise = copy_plane(arrays.selfnoise, group.selfnoise);
  in.baseline_flux = baseline_flux;
  if (arrays.pb_ivar)
  {
    group.pb_ivar = HostVector<double>(nfreq * plane_size, 0.);
    in.pb_ivar = group.pb_ivar.data();
    in.pb_ivar_locks = run.pb_ivar_locks;
  }
  if (!run.spvar_max.empty())
  {
    group.spvar_sum = HostVector<double>(plane_size, 0.);
    group.spskew_sum = HostVector<double>(plane_size, 0.);
    group.spkurt_sum = HostVector<double>(plane_size, 0.);
    group.spinvvar_sum = HostVector<double>(plane_size, 0.);
    group.spmodel_sum = HostVector<double>(plane_size, 0.);
    group.spvar_counts = HostVector<std::int64_t>(plane_size, 0);
    group.pb_var_sum = HostVector<double>(nfreq * plane_size, 0.);
    group.pb_var_counts = HostVector<std::int64_t>(nfreq, 0);
    SpectronPlaneInputs::Accumulators &sums = in.accumulate.emplace();
    sums.spvar_sum = group.spvar_sum.data();
    sums.spskew_sum = group.spskew_sum.data();
    sums.spkurt_sum = group.spkurt_sum.data();
    sums.spinvvar_sum = group.spinvvar_sum.data();
    sums.spmodel_sum = group.spmodel_sum.data();
    sums.spvar_counts = group.spvar_counts.data();
    sums.pb_var_sum = group.pb_var_sum.data();
    sums.pb_var_counts = group.pb_var_counts.data();
    sums.spvar_max = run.spvar_max.data();
    sums.spkurt_max = run.spkurt_max.data();
    sums.nslots = static_cast<std::int32_t>(run.spvar_max.size() / plane_size);
    sums.locks = run.sum_locks;
  }
  return group;
}

/**
 * \brief A run, as the bindings' make_run builds it; with more than one channel, with the variance accumulators and
 *        the maxima of spectron_bench.py, at zero.
 */
std::unique_ptr<SpectronRun> make_run(const SpectronConfig &config, const std::vector<GroupArrays> &groups,
                                      const std::vector<float> &chanwidth, const std::vector<float> &baseline_flux,
                                      size_t n_slots, bool use_gpu)
{
  auto run = std::make_unique<SpectronRun>();
  run->config = config;
  run->use_gpu = use_gpu;
  const float *baseline = copy_plane(baseline_flux, run->baseline_flux);
  if (config.nfreq > 1)
  {
    const size_t size = n_slots * static_cast<size_t>(config.ny) * static_cast<size_t>(config.nx);
    run->spvar_max = HostVector<double>(size, 0.);
    run->spkurt_max = HostVector<double>(size, 0.);
  }
  for (const GroupArrays &arrays : groups)
  {
    run->groups.push_back(make_group(*run, arrays, chanwidth, baseline));
  }
#ifdef BREIFAST_BENCH_GPU
  if (use_gpu)
  {
    run->gpu_run = breifast::gpu::upload_run(*run);
  }
#endif
  return run;
}

/**
 * \brief The lot of the manifest's planes, as the bindings' process_lot_spectron builds it, on `cube`: (polarization,
 *        nfreq, time, ny, nx), C order.
 */
SpectronLot make_lot(const SpectronRun &run, const std::vector<GroupArrays> &groups, const json &planes,
                     std::vector<float> &cube, const std::vector<size_t> &cube_shape)
{
  const SpectronConfig &config = run.config;
  const size_t n_times = cube_shape.at(2);
  const auto plane_size = static_cast<size_t>(config.ny) * static_cast<size_t>(config.nx);
  SpectronLot lot;
  for (size_t i = 0; i < run.groups.size(); ++i)
  {
    lot.groups.push_back(run.groups[i].inputs);
    lot.groups.back().slice_threshold = groups[i].slice_threshold;
  }
  for (const auto &p : planes)
  {
    const auto time_index = p.at("time_index").get<size_t>();
    const auto slot = [&](size_t stokes_index)
    { return cube.data() + (stokes_index * static_cast<size_t>(config.nfreq) * n_times + time_index) * plane_size; };
    SpectronLotPlane plane;
    plane.cube = slot(p.at("stokes_index").get<size_t>());
    plane.cube_band_stride = static_cast<std::ptrdiff_t>(n_times * plane_size);
    if (!p.at("u_index").is_null())
    {
      plane.cube_u = slot(p.at("u_index").get<size_t>());
      plane.cube_u_band_stride = plane.cube_band_stride;
    }
    plane.nonzero_gate = p.at("nonzero_gate").get<std::vector<std::uint8_t>>();
    plane.weights = p.at("weights").get<std::vector<float>>();
    if (config.beam_size && !config.fixed_beam)
    {
      plane.bmaj = p.at("bmaj").get<std::vector<float>>();
      plane.bmin = p.at("bmin").get<std::vector<float>>();
      plane.bpa = p.at("bpa").get<std::vector<float>>();
    }
    plane.group_index = p.at("group").get<size_t>();
    lot.planes.push_back(std::move(plane));
  }
  return lot;
}

double median(std::vector<double> values)
{
  std::sort(values.begin(), values.end());
  return values.empty() ? 0. : values[values.size() / 2];
}
} // namespace

int main(int argc, char **argv)
{
  try
  {
    if (argc < 2)
    {
      std::fprintf(stderr, "usage: %s <lot_dir> [num_threads] [repeat] [warmup] [gpu]\n", argv[0]);
      return 1;
    }
    const std::string dir = argv[1];
    const int num_threads = argc > 2 ? std::stoi(argv[2]) : 0;
    const int repeat = argc > 3 ? std::stoi(argv[3]) : 5;
    const int warmup = argc > 4 ? std::stoi(argv[4]) : 1;
    const bool use_gpu = argc > 5 && std::string(argv[5]) == "gpu";
#ifdef BREIFAST_BENCH_GPU
    breifast::gpu::require_cuda_device();
    breifast::gpu::use_pinned_host_memory();
#else
    if (use_gpu)
    {
      throw std::runtime_error("gpu needs bench_gpu");
    }
#endif

    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    std::ifstream manifest_file(dir + "/manifest.json");
    if (!manifest_file)
    {
      throw std::runtime_error("failed to open " + dir + "/manifest.json");
    }
    const json manifest = json::parse(manifest_file);
    const SpectronConfig config = read_config(manifest.at("config"));
    const auto chanwidth = manifest.at("chanwidth").get<std::vector<float>>();
    std::vector<float> baseline_flux;
    if (!manifest.at("baseline_flux").is_null())
    {
      read_array(manifest.at("baseline_flux"), dir, "float32", baseline_flux);
    }
    std::vector<GroupArrays> groups;
    for (const auto &g : manifest.at("groups"))
    {
      groups.push_back(read_group(g, dir));
    }
    std::vector<float> cube;
    read_array(manifest.at("cube"), dir, "float32", cube);
    const auto cube_shape = manifest.at("cube").at("shape").get<std::vector<size_t>>();
    const json &planes = manifest.at("planes");
    std::vector<float> work(cube.size());
    std::printf(">> %zu planes of %d x %d x %d, %zu slices, %s, loaded in %.1fs\n", planes.size(), config.nfreq,
                config.ny, config.nx, config.band_slices.size(), use_gpu ? "GPU" : "CPU",
                std::chrono::duration<double>(clock::now() - t0).count());

    // each repeat is a run of one lot: the run built, the lot, the finish; the lot alone is what lot_times holds
    std::vector<double> build_times;
    std::vector<double> lot_times;
    std::vector<double> finish_times;
    std::int64_t detections = -1;
    for (int i = 0; i < warmup + repeat; ++i)
    {
      std::copy(cube.begin(), cube.end(), work.begin());
      const auto start = clock::now();
      const std::unique_ptr<SpectronRun> run = make_run(config, groups, chanwidth, baseline_flux, cube_shape.at(0),
                                                        use_gpu);
      const auto built = clock::now();
      SpectronLot lot = make_lot(*run, groups, planes, work, cube_shape);
      std::vector<std::exception_ptr> errors;
      std::vector<SpectronPlaneResult> results;
#ifdef BREIFAST_BENCH_GPU
      if (use_gpu)
      {
        results = breifast::gpu::run_spectron_lot_gpu(*run->gpu_run, config, lot, errors);
      }
      else
      {
        results = breifast::run_spectron_lot(config, lot, num_threads, errors);
      }
#else
      results = breifast::run_spectron_lot(config, lot, num_threads, errors);
#endif
      const auto ran = clock::now();
#ifdef BREIFAST_BENCH_GPU
      if (run->gpu_run)
      {
        breifast::gpu::download_run(*run->gpu_run, *run);
      }
#endif
      const auto finished = clock::now();
      for (const std::exception_ptr &error : errors)
      {
        if (error)
        {
          std::rethrow_exception(error);
        }
      }
      std::int64_t count = 0;
      for (const SpectronPlaneResult &result : results)
      {
        count += static_cast<std::int64_t>(result.x.size());
      }
      if (detections >= 0 && count != detections)
      {
        throw std::runtime_error("detections changed from " + std::to_string(detections) + " to " +
                                 std::to_string(count));
      }
      detections = count;
      const double lot_time = std::chrono::duration<double>(ran - built).count();
      std::printf("run %d%s: lot %.4fs, run built %.4fs, finish %.4fs\n", i, i < warmup ? " (warmup)" : "", lot_time,
                  std::chrono::duration<double>(built - start).count(),
                  std::chrono::duration<double>(finished - ran).count());
      if (i >= warmup)
      {
        build_times.push_back(std::chrono::duration<double>(built - start).count());
        lot_times.push_back(lot_time);
        finish_times.push_back(std::chrono::duration<double>(finished - ran).count());
      }
    }
    const double lot_median = median(lot_times);
    std::printf("median %.4fs over %d runs, %.1f ms per plane, detections=%lld; run built in %.4fs, finish %.4fs\n",
                lot_median, repeat, lot_median / static_cast<double>(planes.size()) * 1e3,
                static_cast<long long>(detections), median(build_times), median(finish_times));
    return 0;
  }
  catch (const std::exception &error)
  {
    std::fprintf(stderr, "bench: %s\n", error.what());
    return 1;
  }
}
