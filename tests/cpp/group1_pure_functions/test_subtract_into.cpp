#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::subtract_into;
using Catch::Matchers::Equals;

TEST_CASE("subtract_into subtracts value by value", "[subtract_into]")
{
  std::vector<float> out = {1.F, 2.F, 0.F};
  const std::vector<float> values = {0.5F, -2.F, 0.1F};

  subtract_into(values, out);

  CHECK_THAT(out, Equals(std::vector<float>{0.5F, 4.F, -0.1F}));
}
