#include "spectron_lot.hpp"

#include <mutex>

#include "../numa_parallel.hpp"

namespace breifast::spectron
{

std::vector<PlaneResult> process_lot(const Config &config, LotInputs &lot, int num_threads,
                                     std::vector<std::exception_ptr> &errors)
{
  std::vector<PlaneResult> results(lot.planes.size());
  errors.assign(lot.planes.size(), nullptr);
  std::mutex pb_ivar_lock;
  std::mutex accumulate_lock;

  const auto process_one = [&](size_t index)
  {
    LotPlane &plane = lot.planes[index];
    PlaneInputs in = lot.groups.at(plane.group_index);
    in.nonzero_gate = std::move(plane.nonzero_gate);
    in.weights = std::move(plane.weights);
    in.bmaj = std::move(plane.bmaj);
    in.bmin = std::move(plane.bmin);
    in.bpa = std::move(plane.bpa);
    if (in.pb_ivar)
      in.pb_ivar_lock = &pb_ivar_lock;
    if (in.accumulate)
      in.accumulate->lock = &accumulate_lock;

    in.cube = plane.cube;
    in.cube_band_stride = plane.cube_band_stride;
    in.cube_u = plane.cube_u;
    in.cube_u_band_stride = plane.cube_u_band_stride;

    if (config.use_port)
    {
      process_plane(config, in, results[index]);
    }
    else
    {
      breifast::process_spectron_plane(config, in, results[index]);
    }
  };

  numa_parallel_for(lot.planes.size(), num_threads,
                    [&](size_t begin, size_t end)
                    {
                      for (size_t index = begin; index != end; ++index)
                      {
                        try
                        {
                          process_one(index);
                        }
                        catch (...)
                        {
                          results[index] = PlaneResult{};
                          errors[index] = std::current_exception();
                        }
                      }
                    });
  return results;
}

} // namespace breifast::spectron
