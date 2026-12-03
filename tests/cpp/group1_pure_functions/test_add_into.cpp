#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::add_into;
using Catch::Matchers::Equals;

TEST_CASE("add_into adds the values to the sums already there", "[add_into]")
{
  std::vector<double> accumulator = {1., 2., 3.};
  const std::vector<double> values = {0.5, -2., 0.};

  add_into(values, accumulator);
  CHECK_THAT(accumulator, Equals(std::vector<double>{1.5, 0., 3.}));

  add_into(values, accumulator);
  CHECK_THAT(accumulator, Equals(std::vector<double>{2., -2., 3.}));
}
