#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "cpu/channel_reductions.hpp"

using breifast::plane_lot::detail::usable_band_sum;
using breifast::plane_lot::detail::usable_band_weighted_sum;

namespace
{
float run(const std::vector<float> &values, const xt::xtensor<bool, 1> &usable, std::int32_t band_start,
          std::int32_t band_stop)
{
  return usable_band_sum(values, {usable.data(), usable.size()}, band_start, band_stop);
}
} // namespace

TEST_CASE("usable_band_sum adds the usable bands of the slice only", "[usable_band_sum]")
{
  const std::vector<float> values = {1.F, 2.F, 4.F, 8.F, 16.F};
  const xt::xtensor<bool, 1> usable = {true, false, true, true, true};

  CHECK(run(values, usable, 0, 5) == 29.F); // 1 + 4 + 8 + 16
  CHECK(run(values, usable, 1, 4) == 12.F); // 4 + 8: band 0 and band 4 are outside, band 1 is not usable
}

TEST_CASE("usable_band_sum is 0 when no band of the slice is usable", "[usable_band_sum]")
{
  const std::vector<float> values = {1.F, 2.F, 4.F};
  const xt::xtensor<bool, 1> usable = {true, false, false};

  CHECK(run(values, usable, 1, 3) == 0.F);
}

TEST_CASE("usable_band_sum adds in float, in band order", "[usable_band_sum]")
{
  // 2^24 + 1 rounds back to 2^24 in float, twice; in double the sum would be 2^24 + 2, which float holds exactly.
  const std::vector<float> values = {16777216.F, 1.F, 1.F};
  const xt::xtensor<bool, 1> usable = {true, true, true};

  CHECK(run(values, usable, 0, 3) == 16777216.F);
}

TEST_CASE("usable_band_weighted_sum adds values times weights over the usable bands of the slice only",
          "[usable_band_weighted_sum]")
{
  const std::vector<float> values = {1.F, 2.F, 4.F, 8.F, 16.F};
  const std::vector<float> weights = {0.5F, 2.F, 0.25F, 1.F, 2.F};
  const xt::xtensor<bool, 1> usable = {true, false, true, true, true};
  const auto run_weighted = [&](std::int32_t band_start, std::int32_t band_stop)
  { return usable_band_weighted_sum(values, weights, {usable.data(), usable.size()}, band_start, band_stop); };

  CHECK(run_weighted(0, 5) == 41.5F); // 0.5 + 1 + 8 + 32
  CHECK(run_weighted(1, 4) == 9.F);   // 1 + 8: band 1 is not usable
  CHECK(run_weighted(1, 2) == 0.F);   // no usable band
}
