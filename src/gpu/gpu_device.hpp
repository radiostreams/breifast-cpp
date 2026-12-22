#pragma once

/**
 * \file gpu_device.hpp
 * \brief Public and CUDA-free: the extension module includes it.
 */
namespace breifast::gpu
{
void require_cuda_device();

/**
 * \brief Whether the CUDA driver loads and sees at least one device.
 *
 * \return true when a device is visible to the process
 */
bool cuda_device_visible();

/**
 * \brief Makes HostMemoryPool hand out page-locked blocks, which the GPU copies from at full speed and asynchronously.
 */
void use_pinned_host_memory();
} // namespace breifast::gpu
