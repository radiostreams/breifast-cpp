/**
 * \file spectron_lot.hpp
 * \brief Every (interval, Stokes) plane of one lot through spectron's process_plane, in parallel on the C++ side.
 *
 * procres loads a lot of intervals as one (polarization, frequency, time, m, l) array and processes its planes; with
 * the windowed tail calibration on, a lot never straddles a calibration window, so the thresholds stay the same for
 * all its planes. process_lot takes the whole lot in one call instead of one call per plane from Python threads.
 */
#pragma once

#include <cstddef>
#include <exception>
#include <vector>

#include "spectron_plane.hpp"

namespace breifast::spectron
{

/**
 * \brief One (interval, Stokes) plane of the lot: what changes from plane to plane.
 */
struct LotPlane
{
  float *cube = nullptr; ///< the slot used for detection (Q's for P), C-contiguous (ny, nx) planes
  long cube_band_stride = 0;
  float *cube_u = nullptr; ///< U for P
  long cube_u_band_stride = 0;

  std::vector<uint8_t> nonzero_gate; ///< nfreq
  std::vector<float> weights;        ///< nfreq
  std::vector<float> bmaj, bmin, bpa; ///< nfreq, when beam_size and no fixed beam
  size_t group_index = 0;             ///< the plane's Stokes slot, in LotInputs::groups
};

/**
 * \brief The planes of a lot and what the planes of each Stokes slot share.
 *
 * A group is the PlaneInputs of its Stokes slot with the per-plane fields left empty: process_lot fills `cube`,
 * `cube_u`, `nonzero_gate`, `weights`, `bmaj`, `bmin` and `bpa` from each plane, and the two locks itself.
 */
struct LotInputs
{
  std::vector<LotPlane> planes;
  std::vector<PlaneInputs> groups;
};

/**
 * \brief Runs process_plane on every plane of the lot, in parallel (numa_parallel_for).
 *
 * The planes share the groups' accumulators, folded under one lock as process_plane does. A plane that throws leaves
 * its result empty and its exception in `errors`; the other planes go on.
 *
 * \param config       the run's settings
 * \param lot          [in,out] the lot; the cube slots and the accumulators are modified in place
 * \param num_threads  total number of threads; `<= 0` uses every core
 * \param errors       [out] one entry per plane, null for the planes that finished
 * \return one result per plane, in `lot.planes` order
 */
std::vector<PlaneResult> process_lot(const Config &config, LotInputs &lot, int num_threads,
                                     std::vector<std::exception_ptr> &errors);

} // namespace breifast::spectron
