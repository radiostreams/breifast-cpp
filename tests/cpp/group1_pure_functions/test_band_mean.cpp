#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "cpu/channel_reductions.hpp"

#include "../test_helpers.hpp"

using breifast::plane_lot::detail::band_mean;

namespace
{
constexpr size_t n_pixels = 7;

/**
 * \brief Runs band_mean on a channel-major array, `out` prefilled with `prefill` like per-thread scratch.
 *
 * \param band_array  `[usable.size(), n_pixels]` values, channel major
 * \param usable      one flag per channel
 * \param band_start  first channel of the band
 * \param band_stop   one past the last channel of the band
 * \param prefill     value every element of `out` starts with
 * \return the mean plane
 */
template <typename T>
std::vector<float> run_band_mean(const std::vector<T> &band_array, const xt::xtensor<bool, 1> &usable,
                                 std::int32_t band_start, std::int32_t band_stop, float prefill = 0.F)
{
  std::vector<float> out(n_pixels, prefill);
  band_mean<T>(band_array, n_pixels, {usable.data(), usable.size()}, n_pixels, band_start, band_stop, out);
  return out;
}

/**
 * \brief Six channels of `n_pixels`: channels 0, 1 and 5 hold NaN, channels 2, 3 and 4 hold small integers.
 */
template <typename T> std::vector<T> poisoned_array()
{
  const T nan = std::numeric_limits<T>::quiet_NaN();
  return {
      nan, nan, nan, nan, nan, nan, nan, // 0: outside the band
      nan, nan, nan, nan, nan, nan, nan, // 1: not usable
      1,   2,   3,   -4,  5,   0,   100, // 2
      4,   -2,  6,   -4,  7,   0,   -50, // 3
      -2,  9,   0,   -4,  8,   0,   25,  // 4
      nan, nan, nan, nan, nan, nan, nan, // 5: not usable
  };
}
} // namespace

TEMPLATE_TEST_CASE("band_mean averages the usable channels of the band only", "[band_mean]", float, double)
{
  // Band [1, 6) with usable channels 2, 3 and 4. Channel 0 is usable but outside the band; channels 1 and 5 are in the
  // band but not usable. All three hold NaN, so reading any of them would make every pixel NaN.
  const xt::xtensor<bool, 1> usable = {true, false, true, true, true, false};
  const auto array = poisoned_array<TestType>();

  const auto out = run_band_mean(array, usable, 1, 6);

  const std::vector<double> sums = {3., 9., 9., -12., 20., 0., 75.};
  REQUIRE(out.size() == n_pixels);
  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    INFO("pixel " << i_pixel);
    CHECK(out[i_pixel] == static_cast<float>(sums[i_pixel] * (1. / 3.)));
  }
}

TEMPLATE_TEST_CASE("band_mean on a single usable channel returns that channel exactly", "[band_mean]", float, double)
{
  const xt::xtensor<bool, 1> usable = {false, false, false, true, false, false};
  const auto array = poisoned_array<TestType>();

  const auto out = run_band_mean(array, usable, 1, 6);

  REQUIRE(out.size() == n_pixels);
  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    INFO("pixel " << i_pixel);
    CHECK(out[i_pixel] == static_cast<float>(array[3 * n_pixels + i_pixel]));
  }
}

TEMPLATE_TEST_CASE("band_mean overwrites the stale values of out", "[band_mean]", float, double)
{
  const xt::xtensor<bool, 1> usable = {true, false, true, true, true, false};
  const auto array = poisoned_array<TestType>();

  const auto from_nan = run_band_mean(array, usable, 1, 6, std::numeric_limits<float>::quiet_NaN());
  const auto from_garbage = run_band_mean(array, usable, 1, 6, 1.0e30F);
  const auto from_zero = run_band_mean(array, usable, 1, 6, 0.F);

  CHECK(from_nan == from_zero);
  CHECK(from_garbage == from_zero);
}

TEST_CASE("band_mean adds the channels in double before rounding the mean to float", "[band_mean]")
{
  // 2^24 + 1 + 1: a float accumulator loses both ones (mean 5592405.5F), the double sum keeps them (mean 5592406).
  std::vector<float> array(3 * n_pixels, 1.F);
  std::fill_n(array.begin(), n_pixels, 16777216.F);
  const xt::xtensor<bool, 1> usable = {true, true, true};

  const auto out = run_band_mean(array, usable, 0, 3);

  for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
  {
    INFO("pixel " << i_pixel);
    CHECK(out[i_pixel] == 5592406.F);
  }
}

TEST_CASE("band_mean gives the rounded double mean of each pixel across its blocks of pixels", "[band_mean]")
{
  // More pixels than a few blocks, not a multiple of the block size, normal values of several scales.
  constexpr size_t n_large = 5000;
  constexpr std::int32_t n_channels = 9;
  const xt::xtensor<bool, 1> usable = {true, false, true, true, false, true, true, true, true};
  std::mt19937 generator(7);
  std::normal_distribution<float> normal(0.F, 1.F);
  std::vector<float> array(static_cast<size_t>(n_channels) * n_large);
  for (size_t i = 0; i < array.size(); ++i)
  {
    array[i] = normal(generator) * std::ldexp(1.F, static_cast<int>(i % 41) - 20);
  }

  std::vector<float> out(n_large);
  band_mean<float>(array, n_large, {usable.data(), usable.size()}, n_large, 1, n_channels, out);

  // the mean as the double plane gave it: 0, then each usable channel of [1, 9) in order, times 1 / 6
  for (size_t i_pixel = 0; i_pixel < n_large; ++i_pixel)
  {
    double sum = 0.;
    for (std::int32_t i_channel = 1; i_channel < n_channels; ++i_channel)
    {
      if (usable(static_cast<size_t>(i_channel)))
      {
        sum += static_cast<double>(array[static_cast<size_t>(i_channel) * n_large + i_pixel]);
      }
    }
    INFO("pixel " << i_pixel);
    CHECK(out[i_pixel] == static_cast<float>(sum * (1. / 6.)));
  }
}

TEMPLATE_TEST_CASE("band_mean reads the channels band_stride apart, and one shared plane at stride 0", "[band_mean]",
                   float, double)
{
  const xt::xtensor<bool, 1> usable = {true, false, true, true, true, false};
  const auto array = poisoned_array<TestType>();
  const auto expected = run_band_mean(array, usable, 1, 6);

  // the channels 3 elements apart past their 7 pixels, NaN in between
  const size_t stride = n_pixels + 3;
  const auto strided = with_channel_stride(array, n_pixels, stride, std::numeric_limits<TestType>::quiet_NaN());
  std::vector<float> out(n_pixels);
  band_mean<TestType>(strided, stride, usable, n_pixels, 1, 6, out);
  CHECK(out == expected);

  // channel 2's plane alone at stride 0, against the same plane repeated in every channel
  const std::vector<TestType> shared(array.begin() + 2 * n_pixels, array.begin() + 3 * n_pixels);
  std::vector<TestType> repeated;
  for (size_t c = 0; c < 6; ++c)
  {
    repeated.insert(repeated.end(), shared.begin(), shared.end());
  }
  std::vector<float> from_shared(n_pixels);
  band_mean<TestType>(shared, 0, usable, n_pixels, 1, 6, from_shared);
  CHECK(from_shared == run_band_mean(repeated, usable, 1, 6));
}
