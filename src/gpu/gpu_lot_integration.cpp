#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <oneapi/tbb/task_group.h>

#include "gpu_band.hpp"
#include "gpu_plane.hpp"

namespace breifast::gpu
{
namespace
{
/**
 * \brief Device bytes a call can still take: what the device has free, plus what the memory pool holds unused.
 *
 * The pool keeps the memory freed into it (memory_pool_ready() sets its release threshold to the maximum), which
 * cudaMemGetInfo counts as used.
 *
 * \return the number of bytes
 */
std::size_t available_device_bytes()
{
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  CHECK_GPU(cudaMemGetInfo(&free_bytes, &total_bytes));
  if (!memory_pool_ready())
  {
    return free_bytes;
  }
  int device = 0;
  CHECK_GPU(cudaGetDevice(&device));
  cudaMemPool_t pool = nullptr;
  CHECK_GPU(cudaDeviceGetDefaultMemPool(&pool, device));
  std::uint64_t reserved = 0;
  std::uint64_t used = 0;
  CHECK_GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
  CHECK_GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
  return free_bytes + static_cast<std::size_t>(reserved - used);
}

/**
 * \brief The most slots a call uses: BREIFAST_GPU_SLOTS when it is a whole number above 0, for experiments, else 16.
 *
 * \return the number of slots
 */
std::size_t max_slots()
{
  const char *const slots_env = std::getenv("BREIFAST_GPU_SLOTS");
  if (slots_env == nullptr)
  {
    return 16;
  }
  const std::string_view text{slots_env};
  std::size_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} && end == text.data() + text.size() && value > 0 ? value : 16;
}
} // namespace

std::vector<ProcessPlaneResult> run_batch_core_gpu(std::vector<PlaneBatchItem> &items,
                                                   const std::vector<PlaneBatchGroup> &groups,
                                                   const PlaneConfig &config,
                                                   const std::function<void(std::size_t)> &prepare)
{
  const NvtxRange range{"batch"};
  validate_plane_inputs(items, groups, config);
  // The GPU RMS map takes smaller boxes than the CPU one on large planes: checked before any plane starts.
  if (config.use_rms_noise_estimator)
  {
    for (const auto &item : items)
    {
      check_gpu_rms_box(static_cast<std::int32_t>(item.stokes_cube.shape(1)),
                        static_cast<std::int32_t>(item.stokes_cube.shape(2)), config.boxsize);
    }
  }
  std::vector<ProcessPlaneResult> results(items.size());
  if (items.empty())
  {
    return results;
  }

  // Populate the per-config cache once before workers read it.
  (void)config.max_to_std_ratio_value();

  // The device buffers are kept from call to call, so that a call allocates only what the earlier ones did not. One
  // call at a time: concurrent calls would only compete for the GPU, and each would need buffers of its own.
  static std::mutex mutex;
  static GpuSharedInputs shared;
  static std::vector<GpuSlot> slots;
  static std::size_t bytes_per_kept_slot = 0; // what each kept slot holds: its buffers only grow
  const std::lock_guard lock{mutex};

  shared.assign(groups, config);

  // At most slot_count planes are on the GPU at once: as many as the device memory takes, with 10% left for what
  // gpu_slot_bytes() leaves out and for other processes, at least one and at most max_slots(). The kept slots count
  // with the memory they hold, and the ones past the limit give it back to the pool.
  std::size_t slot_bytes = 0;
  for (const auto &item : items)
  {
    slot_bytes = std::max(slot_bytes, gpu_slot_bytes(item, config));
  }
  const std::size_t budget = available_device_bytes() + slots.size() * bytes_per_kept_slot;
  const std::size_t slot_limit = std::min(max_slots(), std::max<std::size_t>(1, budget / 10 * 9 / slot_bytes));
  if (slots.size() > slot_limit)
  {
    slots.resize(slot_limit);
  }
  bytes_per_kept_slot = std::max(bytes_per_kept_slot, slot_bytes);
  const std::size_t slot_count = std::min(slot_limit, items.size());
  if (slots.size() < slot_count)
  {
    slots.resize(slot_count);
  }

  // One task per slot, each taking the next plane until none is left, so that a slot serves one plane at a time. A
  // plane that throws stops the planes not started yet, and wait() rethrows its exception once the others have
  // finished.
  std::atomic<std::size_t> next{0};
  tbb::task_group tasks;
  for (auto &slot : std::span{slots}.first(slot_count))
  {
    tasks.run(
        [&]
        {
          const StreamScope scope{slot.stream};
          for (std::size_t index = next++; index < items.size() && !tbb::is_current_task_group_canceling();
               index = next++)
          {
            if (prepare)
            {
              prepare(index);
            }
            results[index] = gpu_process_plane(slot, shared, items[index], config);
          }
        });
  }
  tasks.wait();
  return results;
}

std::vector<SpectronPlaneResult> run_spectron_lot_gpu(const SpectronConfig & /*config*/, SpectronLot & /*lot*/,
                                                      std::vector<std::exception_ptr> & /*errors*/)
{
  throw std::runtime_error("the spectron GPU path is not written yet");
}

} // namespace breifast::gpu
