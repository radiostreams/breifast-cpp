#include <cmath>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::linear_polarized_intensity;
using Catch::Matchers::Equals;

TEST_CASE("linear_polarized_intensity is the length of (q, u)", "[linear_polarized_intensity]")
{
  // 3-4-5 and 5-12-13 triangles, the sign of q and u does not matter, and (0, 0) gives 0.
  const std::vector<float> q = {3.F, 5.F, 0.F, -3.F};
  const std::vector<float> u = {4.F, 12.F, 0.F, -4.F};
  std::vector<float> out(q.size(), -1.F);

  linear_polarized_intensity(q, u, out);

  CHECK_THAT(out, Equals(std::vector<float>{5.F, 13.F, 0.F, 5.F}));
}

TEST_CASE("linear_polarized_intensity can write over q", "[linear_polarized_intensity]")
{
  std::vector<float> q = {3.F, 5.F};
  const std::vector<float> u = {4.F, 12.F};

  linear_polarized_intensity(q, u, q);

  CHECK_THAT(q, Equals(std::vector<float>{5.F, 13.F}));
}

TEST_CASE("linear_polarized_intensity propagates NaN from q or u", "[linear_polarized_intensity]")
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> q = {nan, 3.F};
  const std::vector<float> u = {4.F, nan};
  std::vector<float> out(q.size(), -1.F);

  linear_polarized_intensity(q, u, out);

  CHECK(std::isnan(out[0]));
  CHECK(std::isnan(out[1]));
}
