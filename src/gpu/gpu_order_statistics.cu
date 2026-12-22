#include <cstdint>

#include "gpu_band.hpp"
#include "gpu_kernels.hpp"
#include "radix_select.cuh"

namespace breifast::gpu
{
void gpu_nanmedian_abs(const float *values, size_t n, float *out_median, float scale, MedianScratch &scratch,
                       cudaStream_t stream)
{
  radix_median(RadixValues{values}, values, n, true, scale, out_median, scratch, stream, true);
}
} // namespace breifast::gpu
