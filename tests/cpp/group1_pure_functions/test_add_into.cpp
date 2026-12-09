#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "cpu/pointwise.hpp"

using breifast::plane_lot::detail::add_into;
using breifast::plane_lot::detail::add_squares_into;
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

TEST_CASE("add_squares_into adds the squares to the sums already there", "[add_squares_into]")
{
  std::vector<double> accumulator = {1., 2., 3.};
  const std::vector<float> values = {1.5F, -2.F, 0.F};

  add_squares_into(values, accumulator);
  CHECK_THAT(accumulator, Equals(std::vector<double>{3.25, 6., 3.}));
}

TEST_CASE("add_squares_into squares in float before adding in double", "[add_squares_into]")
{
  // 4097^2 = 16785409 needs 25 bits: the float square rounds it to 16785408
  std::vector<double> accumulator = {0.};
  const std::vector<float> values = {4097.F};

  add_squares_into(values, accumulator);
  CHECK(accumulator[0] == 16785408.);
}
