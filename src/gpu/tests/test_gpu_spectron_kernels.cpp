#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "cpu/pointwise.hpp"
#include "gpu_kernels.hpp"
#include "gpu_test_utils.hpp"

/**
 * \file test_gpu_spectron_kernels.cpp
 * \brief The GPU kernels of the spectron path against the CPU functions they replace.
 */
namespace
{
using breifast::gpu::DeviceVector;
using breifast::gpu::Stream;
using breifast::gpu::test::download;
using breifast::gpu::test::upload;

/**
 * \brief Whether `a` and `b` are the same float: the same bits, or both NaN.
 */
bool same_float(const float a, const float b)
{
  return (std::isnan(a) && std::isnan(b)) || std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

/**
 * \brief Normal values of standard deviation `scale`, then zeros, signed zeros, infinities, NaNs, subnormals and
 *        values whose squares overflow.
 *
 * \param n_values  number of values, at least the 12 special ones
 * \param scale     standard deviation of the normal values
 * \param seed      seed of the generator
 * \return the values
 */
std::vector<float> test_values(const std::size_t n_values, const float scale, const unsigned int seed)
{
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.F, scale);
  std::vector<float> values(n_values);
  for (auto &value : values)
  {
    value = normal(generator);
  }
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float subnormal = std::numeric_limits<float>::denorm_min();
  const std::vector<float> special{0.F, -0.F, inf, -inf, nan, subnormal, -subnormal, 1e20F, -1e20F, 3e19F, 1.F, -1.F};
  std::copy(special.begin(), special.end(), values.begin());
  return values;
}
} // namespace

TEST_CASE("gpu_linear_polarized_intensity gives the CPU floats", "[gpu][spectron][stokes_p]")
{
  // 3 channels of 37 x 29 pixels: not a multiple of the 256-thread block. U's specials sit at other positions than
  // Q's, so that every pair (special, normal) and (normal, special) occurs.
  const std::size_t n_values = 3 * 37 * 29;
  const auto q = test_values(n_values, 2.F, 1);
  auto u = test_values(n_values, 0.5F, 2);
  std::rotate(u.begin(), u.begin() + 6, u.begin() + 24);

  std::vector<float> expected(n_values);
  breifast::plane_lot::detail::linear_polarized_intensity(q, u, expected);

  const Stream stream;
  auto device_q = upload(q);
  const auto device_u = upload(u);
  DeviceVector<float> device_out(n_values);

  SECTION("into another buffer")
  {
    breifast::gpu::gpu_linear_polarized_intensity(device_q, device_u, device_out, n_values, stream);
    const auto out = download(device_out, stream);
    for (std::size_t i = 0; i < n_values; ++i)
    {
      INFO("value " << i << ": q " << q[i] << ", u " << u[i]);
      CHECK(same_float(out[i], expected[i]));
    }
  }
  SECTION("in place of Q")
  {
    breifast::gpu::gpu_linear_polarized_intensity(device_q, device_u, device_q, n_values, stream);
    const auto out = download(device_q, stream);
    for (std::size_t i = 0; i < n_values; ++i)
    {
      INFO("value " << i << ": q " << q[i] << ", u " << u[i]);
      CHECK(same_float(out[i], expected[i]));
    }
  }
}
