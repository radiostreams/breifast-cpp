#pragma once

#include <xtensor/containers/xtensor.hpp>

#include "host_memory_pool.hpp"

namespace breifast
{
/**
 * \brief A buffer in pooled host memory: page-locked once the GPU module has set the pool up.
 */
template <typename T> using HostVector = xt::uvector<T, HostAllocator<T>>;

/**
 * \brief A plane cube in pooled host memory: page-locked once the GPU module has set the pool up.
 */
using HostCube = xt::xtensor_container<xt::uvector<float, HostAllocator<float>>, 3, xt::layout_type::row_major>;
} // namespace breifast
