#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::subtract_into;
using Catch::Matchers::Equals;

TEST_CASE("subtract_into subtracts each value rounded to float", "[subtract_into]")
{
  std::vector<float> out = {1.F, 2.F, 0.F};
  // 0.1 rounds to 0.1F before the subtraction, so out[2] is exactly -0.1F
  const std::vector<double> values = {0.5, -2., 0.1};

  subtract_into(values, out);

  CHECK_THAT(out, Equals(std::vector<float>{0.5F, 4.F, -0.1F}));
}
