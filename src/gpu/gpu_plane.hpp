#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <vector>

#include "plane_lot_dispatch.hpp"
#include "process_plane_result.hpp"

/**
 * \file gpu_plane.hpp
 * \brief Public and CUDA-free: the extension module includes it.
 */
namespace breifast::gpu
{
struct GpuSlot; // gpu_band.hpp, which needs the CUDA headers
struct GpuSharedInputs;
struct GpuSpectronSlot;
struct GpuSpectronShared;

/**
 * \brief Processes one plane on the GPU with `slot`'s buffers and stream, growing them as needed.
 *
 * The bands run in the CPU order, on the slot's stream.
 *
 * \param slot    buffers and stream to use
 * \param shared  inputs shared by all the planes of the lot
 * \param item    the plane to process
 * \param config  the plane's configuration
 * \return the plane's result
 */
ProcessPlaneResult gpu_process_plane(GpuSlot &slot, const GpuSharedInputs &shared, const PlaneBatchItem &item,
                                     const PlaneConfig &config);

/**
 * \brief Same, with a slot of its own.
 *
 * \param item    the plane to process
 * \param group   the plane's group
 * \param config  the plane's configuration
 * \return the plane's result
 */
ProcessPlaneResult gpu_process_plane(const PlaneBatchItem &item, const PlaneBatchGroup &group,
                                     const PlaneConfig &config);

/**
 * \brief Runs every plane of `items` on the GPU, after validate_plane_inputs().
 *
 * If a plane throws, the planes not started yet are skipped and its exception is rethrown once the planes in flight
 * have finished.
 *
 * \param items    the planes to process
 * \param groups   the groups the planes refer to
 * \param config   the configuration shared by the planes
 * \param prepare  when given, `prepare(index)` runs in the slot's task right before plane `index` is processed: the
 *                 bindings copy the plane's cube there, so that the copies overlap the other planes' GPU work
 * \return one result per plane, in the order of `items`
 */
std::vector<ProcessPlaneResult> run_batch_core_gpu(std::vector<PlaneBatchItem> &items,
                                                   const std::vector<PlaneBatchGroup> &groups,
                                                   const PlaneConfig &config,
                                                   const std::function<void(std::size_t)> &prepare = {});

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
