#pragma once

#include <exception>
#include <vector>

#include "plane_lot_dispatch.hpp"

/**
 * \file gpu_spectron.hpp
 * \brief The spectron GPU path. Public and CUDA-free: the extension module includes it.
 */
namespace breifast::gpu
{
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
