/**
 * \file spectron_plane.hpp
 * \brief C++ port of process_plane() as it stands on breifast's spectron branch (ratt-ru/breifast,
 * spectron-master-merge).
 *
 * The port covers one (interval, Stokes) plane, every band slice, island measurement and the spectral-variance
 * moments, with the same results as the Python code.
 *
 * The plane loop of upstream breifast (src/plane_lot_dispatch.*) ports the October 2026 master code. Spectron's
 * process_plane has grown a good deal since: usable-band gating, the noise-model and noise-scale terms, Stokes P, the
 * windowed tail calibration, the local flood cap, the edge margin, the rms significance floor, and the PSF-shape and
 * ionospheric-dipole measurements. This file ports that version, statement by statement, including its numerical
 * types: numpy computes a float32 array op in float32 and promotes to float64 only where a float64 operand enters, and
 * the port rounds at the same places, so that thresholds fall the same way.
 *
 * Faults found in the Python code while porting were fixed in both together (2026-11-19: tail calibration counting
 * the acceptance mask, the plane's max sigma overwritten, histograms reset per band slice, NaN medians), so the
 * two paths keep agreeing.
 *
 * The caller (breifast's procres) runs one plane per Python worker thread with the GIL released; nothing here is
 * shared between calls except the max_to_std_ratio cache and the inverse-variance accumulator lock.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "../plane_lot_dispatch.hpp"

namespace breifast::spectron
{

// the types moved to plane_lot_dispatch.hpp; the port keeps its names until it is deleted
using breifast::BandArray;
using breifast::BandArrayF;
using breifast::InputCache;
using Config = breifast::SpectronConfig;
using PlaneInputs = breifast::SpectronPlaneInputs;
using PlaneResult = breifast::SpectronPlaneResult;

/**
 * \brief Processes one plane exactly as spectron's process_plane does.
 *
 * It starts from the point where the cube slice is loaded and the plane known to be gated in (the caller does the
 * nonzero gate and the loading).
 *
 * \param config  the run's settings
 * \param in      the plane's inputs; [in,out] the cube slots (and the accumulators, when set) are modified in place
 * \param out     [out] the plane's result
 */
void process_plane(const Config &config, PlaneInputs &in, PlaneResult &out);

/**
 * \brief breifast.max_to_std_ratio(n), cached.
 *
 * \param n  the argument of breifast.max_to_std_ratio
 * \return the ratio for `n`
 */
double max_to_std_ratio(long n);

} // namespace breifast::spectron
