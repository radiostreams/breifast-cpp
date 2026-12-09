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
#include "cpu/scalar_reductions.hpp"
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

TEST_CASE("gpu_any_finite_per_channel gives the CPU's any_finite of each channel", "[gpu][spectron][usable]")
{
  // 37 x 29 pixels per channel, channels 41 floats apart: the padding holds finite values, which must not count
  const std::size_t n_pixels = 37 * 29;
  const std::size_t stride = n_pixels + 41;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::int32_t n_channels = 7;
  std::vector<float> cube(n_channels * stride, 1.F);
  const auto channel = [&](std::int32_t c) { return cube.begin() + static_cast<std::ptrdiff_t>(c * stride); };
  // 0: normal values; 1: all NaN; 2: NaN and infinities; 3: NaN but a finite last pixel; 4: zeros;
  // 5: NaN but a finite pixel in the middle of a block; 6: NaN but a subnormal first pixel
  std::fill(channel(1), channel(1) + n_pixels, nan);
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    channel(2)[static_cast<std::ptrdiff_t>(i)] = i % 3 == 0 ? nan : (i % 3 == 1 ? inf : -inf);
  }
  std::fill(channel(3), channel(3) + n_pixels, nan);
  channel(3)[n_pixels - 1] = -2.F;
  std::fill(channel(4), channel(4) + n_pixels, 0.F);
  std::fill(channel(5), channel(5) + n_pixels, nan);
  channel(5)[300] = 5.F;
  std::fill(channel(6), channel(6) + n_pixels, nan);
  channel(6)[0] = std::numeric_limits<float>::denorm_min();

  const Stream stream;
  const auto device_cube = upload(cube);
  // flags left over from an earlier call, which the call must clear
  auto device_flags = upload(std::vector<int>(n_channels, 7));
  breifast::gpu::gpu_any_finite_per_channel(device_cube, stride, n_pixels, n_channels, device_flags, stream);
  const auto flags = download(device_flags, stream);

  for (std::int32_t c = 0; c < n_channels; ++c)
  {
    INFO("channel " << c);
    const bool expected = breifast::plane_lot::detail::any_finite({&*channel(c), n_pixels});
    CHECK((flags[static_cast<std::size_t>(c)] != 0) == expected);
  }
  CHECK(flags == std::vector<int>{1, 0, 0, 1, 1, 1, 1});
}
