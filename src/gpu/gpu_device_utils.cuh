#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "common/check.hpp"
#include "gpu_kernels.hpp"
#include "gpu_runtime.hpp"

namespace breifast::gpu
{
/**
 * \brief Threads per block of every kernel launched through the helpers below; block_reduce is specialised for it.
 */
inline constexpr unsigned int block_size = 256;

/**
 * \brief Index of the calling thread in a one-dimensional grid, computed in size_t so that it cannot overflow.
 *
 * \return the thread's global index
 */
__device__ inline std::size_t global_index()
{
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

/**
 * \brief Column of the calling thread in a two-dimensional grid.
 *
 * 32-bit: one side of a 2D grid stays far below 2^32 threads.
 *
 * \return the thread's global column
 */
__device__ inline unsigned int global_index_x()
{
  return blockIdx.x * blockDim.x + threadIdx.x;
}

/**
 * \brief fminf as a function object, for atomic_update and block_reduce. A NaN operand yields the other one.
 */
struct FloatMin
{
  __device__ float operator()(const float a, const float b) const { return fminf(a, b); }
};

/**
 * \brief fmaxf as a function object, for atomic_update and block_reduce. A NaN operand yields the other one.
 */
struct FloatMax
{
  __device__ float operator()(const float a, const float b) const { return fmaxf(a, b); }
};
struct UintMax
{
  __device__ uint32_t operator()(const uint32_t a, const uint32_t b) const { return a > b ? a : b; }
};

/**
 * \brief Atomically replaces `*address` by `op(value, *address)` with a compare-and-swap loop.
 *
 * For float operations that have no hardware atomic (FloatMin, FloatMax).
 *
 * \param address  the float to update
 * \param value    the operand
 * \param op       the operation, such as FloatMin or FloatMax
 */
template <typename Op> __device__ void atomic_update(float *const address, const float value, const Op op)
{
  int *const address_as_int = reinterpret_cast<int *>(address);
  int old = *address_as_int;
  int assumed;
  do
  {
    assumed = old;
    old = atomicCAS(address_as_int, assumed, __float_as_int(op(value, __int_as_float(assumed))));
  } while (assumed != old);
}

/**
 * \brief Reduces `value` over the block with `op` and returns the result to every thread.
 *
 * Every thread of a block of block_size threads must call it. The leading barrier makes back-to-back calls safe: a
 * call cannot overwrite the shared memory that threads are still reading from the previous one.
 *
 * \param value  the calling thread's value
 * \param op     the reduction operation, such as FloatMin or UintMax
 * \return the reduction of the values of all the threads of the block
 */
template <typename T, typename Op> __device__ T block_reduce(const T value, const Op op)
{
  using BlockReduce = cub::BlockReduce<T, block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ T result;
  __syncthreads();
  const T reduced = BlockReduce(temp_storage).Reduce(value, op);
  if (threadIdx.x == 0)
  {
    result = reduced;
  }
  __syncthreads();
  return result;
}

/**
 * \brief Whether the calling block is the last of `n_blocks` to get here, returned to every thread.
 *
 * Every thread of the block must call it, after the block's writes to global memory: it makes them visible to the
 * last block before counting the block in `done`.
 *
 * \param done      [in,out] blocks counted so far, 0 before the first
 * \param n_blocks  number of blocks that count into `done`
 * \return true in the last block
 */
__device__ inline bool last_block_done(std::uint32_t *done, std::uint32_t n_blocks)
{
  __threadfence();
  __syncthreads();
  __shared__ bool last_block;
  if (threadIdx.x == 0)
  {
    last_block = atomicAdd(done, 1U) == n_blocks - 1;
  }
  __syncthreads();
  return last_block;
}

/**
 * \brief Launches `kernel` with `grid` blocks of `block` threads on `stream`, then checks the launch.
 *
 * \param kernel  the kernel to launch
 * \param grid    number of blocks
 * \param block   threads per block
 * \param stream  stream to launch on
 * \param args    arguments of the kernel
 */
template <typename... Params, typename... Args>
void launch(void (*kernel)(Params...), unsigned int grid, unsigned int block, cudaStream_t stream, Args &&...args)
{
  kernel<<<grid, block, 0, stream>>>(std::forward<Args>(args)...);
  CHECK_GPU(cudaGetLastError());
}

/**
 * \brief Launches `kernel` with one thread per element of [0, n), in blocks of block_size, then checks the launch.
 *
 * \param kernel  the kernel to launch
 * \param n       number of elements, positive
 * \param stream  stream to launch on
 * \param args    arguments of the kernel
 */
template <typename... Params, typename... Args>
void launch_per_element(void (*kernel)(Params...), std::size_t n, cudaStream_t stream, Args &&...args)
{
  BREIFAST_CHECK(n > 0, "there is an element");
  launch(kernel, static_cast<unsigned int>((n + block_size - 1) / block_size), block_size, stream,
         std::forward<Args>(args)...);
}

/**
 * \brief Launches `kernel` with one block of block_size threads per island, then checks the launch.
 *
 * \param kernel      the kernel to launch
 * \param n_islands   number of islands, positive
 * \param stream      stream to launch on
 * \param args        arguments of the kernel
 */
template <typename... Params, typename... Args>
void launch_per_island(void (*kernel)(Params...), IslandLabel n_islands, cudaStream_t stream, Args &&...args)
{
  BREIFAST_CHECK(n_islands > 0, "there is an island");
  launch(kernel, n_islands, block_size, stream, std::forward<Args>(args)...);
}

/**
 * \brief One island's stamp, read in place from the plane as StampWindows describes it.
 *
 * Cell i of the (2 * radius + 1)^2 window, row major, is the plane value, or 0 outside the plane or inside the inner
 * box.
 */
class Stamp
{
public:
  __device__ Stamp(const StampWindows &windows, const IslandLabel island)
      : plane_{windows.plane}, n_y_{windows.n_y}, n_x_{windows.n_x},
        first_y_{static_cast<std::int32_t>(windows.peak_y[island]) - windows.radius},
        first_x_{static_cast<std::int32_t>(windows.peak_x[island]) - windows.radius}, radius_{windows.radius},
        side_{2 * windows.radius + 1}, half_{windows.inner_half < windows.radius ? windows.inner_half : windows.radius}
  {
  }

  __device__ std::size_t size() const
  {
    return static_cast<std::size_t>(side_ * side_);
  }

  __device__ float operator[](const std::size_t i) const
  {
    const auto row = static_cast<std::int32_t>(i / static_cast<std::size_t>(side_));
    const auto column = static_cast<std::int32_t>(i % static_cast<std::size_t>(side_));
    const std::int32_t y = first_y_ + row;
    const std::int32_t x = first_x_ + column;
    const bool inside = y >= 0 && y < n_y_ && x >= 0 && x < n_x_;
    const std::int32_t dr = row - radius_;
    const std::int32_t dc = column - radius_;
    // half_ < 0 (no inner box) makes this false for every cell.
    const bool inner = dr >= -half_ && dr <= half_ && dc >= -half_ && dc <= half_;
    return inside && !inner
               ? plane_[static_cast<std::size_t>(y) * static_cast<std::size_t>(n_x_) + static_cast<std::size_t>(x)]
               : 0.F;
  }

private:
  const float *plane_;
  std::int32_t n_y_;
  std::int32_t n_x_;
  std::int32_t first_y_;
  std::int32_t first_x_;
  std::int32_t radius_;
  std::int32_t side_;
  std::int32_t half_;
};
} // namespace breifast::gpu
