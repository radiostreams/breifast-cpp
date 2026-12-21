#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "gpu_band.hpp"
#include "gpu_kernels.hpp"
#include "gpu_test_utils.hpp"

using breifast::gpu::DeviceVector;
using breifast::gpu::gpu_nanmedian_abs;
using breifast::gpu::MedianScratch;
using breifast::gpu::Stream;
using breifast::gpu::test::download_scalar;
using breifast::gpu::test::upload;
using Catch::Matchers::WithinRel;

namespace
{
float run_median(const std::vector<float> &values, float scale, MedianScratch &scratch)
{
  const auto device_values = upload(values);
  DeviceVector<float> device_median(1);

  const Stream stream;
  gpu_nanmedian_abs(device_values, values.size(), device_median, scale, scratch, stream);
  return download_scalar(device_median.data(), stream);
}

float run_median(const std::vector<float> &values, float scale = 1.F)
{
  MedianScratch scratch;
  scratch.ensure();
  return run_median(values, scale, scratch);
}

/**
 * \brief Same LCG as the Python reference and the CPU test, so both sides build bit-identical float32 inputs.
 *
 * Every value is an integer in [-10000, 10000] divided by 64, which is exact in float32, and the 20001-value range
 * forces many ties.
 *
 * \param n     number of values
 * \param seed  initial state of the LCG
 * \return the `n` values
 */
std::vector<float> lcg_values(size_t n, uint32_t seed)
{
  std::vector<float> values(n);
  uint32_t state = seed;
  for (auto &value : values)
  {
    state = state * 1664525U + 1013904223U;
    value = static_cast<float>(static_cast<int>((state >> 8) % 20001) - 10000) / 64.F;
  }
  return values;
}

/**
 * \brief Host oracle for the median of the absolute values: the middle rank, averaged with the one below for even n.
 *
 * \param values  the values, n >= 1
 * \return the median of their absolute values
 */
float host_median_abs(std::vector<float> values)
{
  for (auto &value : values)
  {
    value = std::fabs(value);
  }
  const size_t n = values.size();
  std::nth_element(values.begin(), values.begin() + n / 2, values.end());
  const float upper = values[n / 2];
  if (n % 2 == 1)
  {
    return upper;
  }
  const float lower = *std::max_element(values.begin(), values.begin() + n / 2);
  return (lower + upper) / 2.F;
}
} // namespace

TEST_CASE("gpu_nanmedian_abs matches the CPU oracle on small odd and even arrays", "[gpu][order_statistics]")
{
  CHECK_THAT(run_median({-5.F, 1.F, -4.F, 2.F, 3.F}), WithinRel(3.F));
  CHECK_THAT(run_median({-6.F, 1.F, -4.F, 2.F, 3.F, 5.F}), WithinRel(3.5F));
  CHECK_THAT(run_median({-7.F}), WithinRel(7.F));
  CHECK_THAT(run_median({-2.F, 8.F}), WithinRel(5.F));
}

TEST_CASE("gpu_nanmedian_abs averages the middle ranks when the upper rank starts a repeated run",
          "[gpu][order_statistics]")
{
  // Sorted {5, 7, 9, 9}: rank n/2 = 2 is the first 9, so rank 1 is 7 and the median is 8, not 9.
  CHECK_THAT(run_median({5.F, 7.F, 9.F, 9.F}), WithinRel(8.F));
}

TEST_CASE("gpu_nanmedian_abs finds the lower middle rank among keys that share the upper rank's high bits",
          "[gpu][order_statistics]")
{
  // Sorted {0.25, 1, above_one, 5}: the middle ranks 1 and 2 are adjacent floats whose keys differ in the last digit
  // only (0x3F800000 and 0x3F800001), so the lower one comes from the last pass's histogram, not from the keys below
  // the 22-bit prefix.
  const float above_one = std::nextafter(1.F, 2.F);
  const float expected = (1.F + above_one) / 2.F;
  CHECK(run_median({above_one, -0.25F, 5.F, -1.F}) == expected);
  // The same with the lower middle rank far below: from the keys below the prefix.
  CHECK(run_median({1.F, -5.F, 0.125F, -0.25F}) == (0.25F + 1.F) / 2.F);
}

TEST_CASE("gpu_nanmedian_abs matches numpy on seeded arrays with many ties, odd and even n", "[gpu][order_statistics]")
{
  // Expected values from np.median(np.abs(x)) on the float32 arrays built by the same LCG.
  struct Case
  {
    size_t n;
    uint32_t seed;
    float median_abs;
  };
  const std::vector<Case> cases{
      {1001, 7, 76.09375F},
      {1000, 7, 75.984375F},
      {100000, 42, 78.578125F},
      {99999, 42, 78.578125F},
  };

  for (const auto &c : cases)
  {
    INFO("n=" << c.n << " seed=" << c.seed);
    CHECK_THAT(run_median(lcg_values(c.n, c.seed)), WithinRel(c.median_abs));
  }
}

TEST_CASE("gpu_nanmedian_abs handles ties, zeros of both signs, subnormals and infinities like numpy",
          "[gpu][order_statistics]")
{
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float subnormal_1 = 1e-40F;
  const float subnormal_2 = 2e-40F;
  const float subnormal_3 = 3e-40F;

  CHECK_THAT(run_median({4.F, 4.F, 4.F, 4.F, 4.F, 4.F, 4.F}), WithinRel(4.F));
  CHECK_THAT(run_median({3.F, 3.F, 3.F, 1.F, 3.F, 3.F}), WithinRel(3.F));
  // -0 and +0 compare equal, so this pins the value and leaves the sign of the returned zero free.
  CHECK_THAT(run_median({-0.F, 0.F, -0.F, 0.F, 0.F}), WithinRel(0.F));
  CHECK_THAT(run_median({subnormal_1, subnormal_3, subnormal_2}), WithinRel(subnormal_2));

  CHECK_THAT(run_median({1.F, inf}), WithinRel(inf));
  CHECK_THAT(run_median({-inf, 1.F, inf}), WithinRel(inf));
  CHECK_THAT(run_median({-inf, inf}), WithinRel(inf));
  CHECK_THAT(run_median({-inf, 1.F, 2.F}), WithinRel(2.F));
}

TEST_CASE("gpu_nanmedian_abs applies its scale on the final write", "[gpu][order_statistics]")
{
  CHECK_THAT(run_median({-2.F, 4.F, -6.F}, 1.4826F), WithinRel(4.F * 1.4826F));
  CHECK_THAT(run_median({-2.F, 4.F, -6.F, -8.F}, 0.5F), WithinRel(5.F * 0.5F));
}

TEST_CASE("gpu_nanmedian_abs gives the same results through a reused scratch", "[gpu][order_statistics]")
{
  // The scratch keeps the previous call's select state and lower key: each call must reset them.
  MedianScratch scratch;
  scratch.ensure();
  CHECK_THAT(run_median({5.F, 1.F, 3.F}, 1.F, scratch), WithinRel(3.F));
  CHECK_THAT(run_median({-8.F, 2.F, 4.F, 6.F}, 1.F, scratch), WithinRel(5.F));
  CHECK_THAT(run_median({-8.F, 2.F, 4.F, 6.F}, 2.F, scratch), WithinRel(10.F));
}

TEST_CASE("gpu_nanmedian_abs gives the right median over many runs on an array that fills every block",
          "[gpu][order_statistics]")
{
  // Every block flushes its counts into one histogram per pass. A block that counts itself done before all its threads
  // have flushed lets the last block read partial counts: a wrong median now and then.
  constexpr int repeats = 100;
  for (const size_t n : {size_t{4000001}, size_t{4000000}})
  {
    const auto values = lcg_values(n, 3);
    const float expected = host_median_abs(values);
    const auto device_values = upload(values);
    DeviceVector<float> device_median(1);
    MedianScratch scratch;
    scratch.ensure();
    const Stream stream;
    int wrong = 0;
    for (int run = 0; run < repeats; ++run)
    {
      gpu_nanmedian_abs(device_values, n, device_median, 1.F, scratch, stream);
      if (!WithinRel(expected).match(download_scalar(device_median.data(), stream)))
      {
        ++wrong;
      }
    }
    INFO("n=" << n);
    CHECK(wrong == 0);
  }
}
