#include <exception>
#include <stdexcept>
#include <vector>

#include "gpu_spectron.hpp"

namespace breifast::gpu
{
std::vector<SpectronPlaneResult> run_spectron_lot_gpu(const SpectronConfig & /*config*/, SpectronLot & /*lot*/,
                                                      std::vector<std::exception_ptr> & /*errors*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}

SpectronPlaneResult run_spectron_plane_gpu(const SpectronConfig & /*config*/, SpectronPlaneInputs & /*in*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}
} // namespace breifast::gpu
