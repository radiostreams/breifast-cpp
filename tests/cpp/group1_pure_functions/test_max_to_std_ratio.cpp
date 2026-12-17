#include <cstdint>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cpu/scalar_reductions.hpp"

using namespace breifast;

namespace
{
/// max_to_std_ratio() for a postage-stamp box of `boxsize`: (2*(boxsize/2)+1)^2 pixels
float ratio_for_boxsize(std::int32_t boxsize)
{
  const auto radius = boxsize / 2;
  const auto n = (2 * radius + 1) * (2 * radius + 1);
  return plane_lot::detail::max_to_std_ratio(static_cast<size_t>(n));
}
} // namespace

TEST_CASE("max_to_std_ratio matches an independent Python reference of the same algorithm",
         "[max_to_std_ratio]")
{
  // Reference values computed in Python, replicating the exact same 1000-point erf/interp search (including the
  // abs() breifast.py:73 applies to the interpolated crossing point).
  struct Case
  {
    std::int32_t boxsize;
    float expected;
  };
  const std::vector<Case> cases = {
      {0, 0.000000F},   {1, 0.000000F},  {2, 1.445748F}, {3, 1.445748F}, {4, 1.921348F}, {5, 1.921348F},
      {10, 2.529462F}, {11, 2.529462F}, {20, 2.953590F}, {50, 3.463687F}, {100, 3.815543F},
  };
  for (const auto &c : cases)
  {
    CHECK_THAT(ratio_for_boxsize(c.boxsize), Catch::Matchers::WithinAbs(c.expected, 0.01));
  }
}

TEST_CASE("max_to_std_ratio gives breifast.py's float64 value for a 401 x 401 box", "[max_to_std_ratio]")
{
  // numpy's value for n = 401^2 (boxsize 400); the search run in float was 1.6e-4 lower
  CHECK_THAT(ratio_for_boxsize(400), Catch::Matchers::WithinRel(4.449193666, 1e-6));
}

TEST_CASE("max_to_std_ratio is 0 for a single-sample box (boxsize 0 or 1)", "[max_to_std_ratio]")
{
  // radius = boxsize/2 = 0 for both, giving n = 1: the median of a single standard normal sample is exactly 0.
  CHECK_THAT(ratio_for_boxsize(0), Catch::Matchers::WithinAbs(0.0, 0.01));
  CHECK_THAT(ratio_for_boxsize(1), Catch::Matchers::WithinAbs(0.0, 0.01));
}

TEST_CASE("max_to_std_ratio is always non-negative", "[max_to_std_ratio]")
{
  const std::vector<std::int32_t> boxsizes = {0, 1, 2, 3, 4, 7, 10, 15, 20, 30, 50, 75, 100, 200, 500, 1000};
  for (const auto boxsize : boxsizes)
  {
    CHECK(ratio_for_boxsize(boxsize) >= 0.F);
  }
}

TEST_CASE("max_to_std_ratio is monotonically increasing in boxsize", "[max_to_std_ratio]")
{
  const std::vector<std::int32_t> boxsizes = {0, 1, 2, 3, 4, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101, 151, 201};
  float previous = -1.F; // any value < 0, the ratio's known lower bound
  for (const auto boxsize : boxsizes)
  {
    const auto value = ratio_for_boxsize(boxsize);
    CHECK(value >= previous);
    previous = value;
  }
}
