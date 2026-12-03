#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::threshold_mask;

namespace
{
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
} // namespace

TEST_CASE("threshold_mask keeps the masked values whose magnitude reaches the threshold", "[threshold_mask]")
{
  // both signs; the threshold itself is kept; a masked-out value above the threshold stays out; NaN is dropped
  const std::vector<float> values = {6.F, -7.F, 5.F, -5.F, 4.99F, 9.F, nan_value};
  const xt::xtensor<bool, 1> mask = {true, true, true, true, true, false, true};
  xt::xtensor<bool, 1> out = {true, true, true, true, true, true, true};

  threshold_mask(values, {mask.data(), mask.size()}, 5.F, {out.data(), out.size()});

  CHECK(out == xt::xtensor<bool, 1>{true, true, true, true, false, false, false});
}

TEST_CASE("threshold_mask can write over its mask", "[threshold_mask]")
{
  const std::vector<float> values = {6.F, 1.F, -8.F};
  xt::xtensor<bool, 1> mask = {true, true, false};

  threshold_mask(values, {mask.data(), mask.size()}, 5.F, {mask.data(), mask.size()});

  CHECK(mask == xt::xtensor<bool, 1>{true, false, false});
}
