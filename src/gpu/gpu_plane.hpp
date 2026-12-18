#pragma once

#include <cstddef>
#include <exception>
#include <memory>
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
struct GpuSpectronRun;

/**
 * \brief Copies the run's groups, sums, maxima and dipole sources to the device, and waits for the copies.
 *
 * \param run  the run, with its groups
 * \return the run on the device; a shared_ptr, which code without the CUDA headers can destroy
 */
std::shared_ptr<GpuSpectronRun> upload_run(const SpectronRun &run);

/**
 * \brief Copies the device sums and maxima back into the run's buffers, and waits for the copies.
 *
 * \param gpu_run  the run on the device
 * \param run      [in,out] the run, whose sums and maxima are overwritten
 */
void download_run(GpuSpectronRun &gpu_run, SpectronRun &run);

/**
 * \brief One plane on the GPU: the CPU process_spectron_plane.
 *
 * \param slot             buffers and stream to use
 * \param gpu_run          the run on the device; [in,out] its sums
 * \param group_index      the plane's group, in gpu_run.groups
 * \param config           the run's settings
 * \param in               the plane's host inputs; [in,out] its cube and pb_var_counts
 * \param accumulate_lock  held while the plane adds into the run's sums
 * \param out              [out] the plane's result
 */
void gpu_spectron_plane(GpuSpectronSlot &slot, GpuSpectronRun &gpu_run, std::size_t group_index,
                        const SpectronConfig &config, SpectronPlaneInputs &in, std::mutex &accumulate_lock,
                        SpectronPlaneResult &out);

/**
 * \brief run_spectron_lot on the GPU: every plane of the lot, with the CPU's results.
 *
 * A plane that throws leaves its result empty and its exception in `errors`; the other planes go on.
 *
 * \param gpu_run  the run on the device; [in,out] its sums and slots
 * \param config   the run's settings
 * \param lot      [in,out] the lot, whose groups are indexed like the run's; the cube slots and pb_var_counts are
 *                 modified in place
 * \param errors   [out] one entry per plane, null for the planes that finished
 * \return one result per plane, in `lot.planes` order
 */
std::vector<SpectronPlaneResult> run_spectron_lot_gpu(GpuSpectronRun &gpu_run, const SpectronConfig &config,
                                                      SpectronLot &lot, std::vector<std::exception_ptr> &errors);

/**
 * \brief process_spectron_plane on the GPU, as a lot of one plane.
 *
 * \param gpu_run      the run on the device; [in,out] its sums and slots
 * \param config       the run's settings
 * \param in           [in,out] the plane's inputs; its cube slot and pb_var_counts are modified in place
 * \param group_index  the plane's group, in gpu_run.groups
 * \return the plane's result
 */
SpectronPlaneResult run_spectron_plane_gpu(GpuSpectronRun &gpu_run, const SpectronConfig &config,
                                           SpectronPlaneInputs &in, std::size_t group_index);
} // namespace breifast::gpu
