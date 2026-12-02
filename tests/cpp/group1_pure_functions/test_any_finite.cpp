#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cpu/scalar_reductions.hpp"

using breifast::plane_lot::detail::any_finite;

namespace
{
constexpr float nan = std::numeric_limits<float>::quiet_NaN();
constexpr float inf = std::numeric_limits<float>::infinity();
} // namespace

TEST_CASE("any_finite is false for no values and for values that are all NaN or infinite", "[any_finite]")
{
  CHECK_FALSE(any_finite(std::vector<float>{}));
  CHECK_FALSE(any_finite(std::vector<float>{nan, inf, -inf, nan}));
}

TEST_CASE("any_finite is true as soon as one value is finite, zero included", "[any_finite]")
{
  CHECK(any_finite(std::vector<float>{nan, inf, 0.F, nan}));
  CHECK(any_finite(std::vector<float>{nan, nan, nan, -3.5F}));
  CHECK(any_finite(std::vector<float>{1.F}));
}
