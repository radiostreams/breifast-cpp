#pragma once

#include <cstddef>
#include <exception>
#include <mutex>
#include <vector>

#include "plane_lot_dispatch.hpp"

/**
 * \file gpu_plane.hpp
 * \brief Public and CUDA-free: the extension module includes it.
 */
namespace breifast::gpu
{
struct GpuSpectronSlot; // gpu_band.hpp, which needs the CUDA headers
struct GpuSpectronShared;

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
                        SpectronPlaneResult &out);

/**
 * \brief run_spectron_lot on the GPU: every plane of the lot, with the CPU's results.
 *
 * A plane that throws leaves its result empty and its exception in `errors`; the other planes go on.
 *
 * \param config  the run's settings
 * \param lot     [in,out] the lot; the cube slots and the accumulators are modified in place
 * \param errors  [out] one entry per plane, null for the planes that finished
 * \return one result per plane, in `lot.planes` order
 */
std::vector<SpectronPlaneResult> run_spectron_lot_gpu(const SpectronConfig &config, SpectronLot &lot,
                                                      std::vector<std::exception_ptr> &errors);

/**
 * \brief process_spectron_plane on the GPU, as a lot of one plane.
 *
 * \param config  the run's settings
 * \param in      [in,out] the plane's inputs; its cube slot and the accumulators are modified in place
 * \return the plane's result
 */
SpectronPlaneResult run_spectron_plane_gpu(const SpectronConfig &config, SpectronPlaneInputs &in);
} // namespace breifast::gpu
