#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>
#include <xtensor/containers/xtensor.hpp>

#include "cpu/channel_reductions.hpp"

using breifast::plane_lot::detail::band_model_coefficients;
using Catch::Matchers::Equals;

namespace
{
/**
 * \brief Runs band_model_coefficients with `out` prefilled with NaN, like stale scratch.
 */
std::vector<double> run(const std::vector<float> &weights, const xt::xtensor<bool, 1> &usable, std::int32_t band_start,
                        std::int32_t band_stop)
{
  std::vector<double> out(static_cast<size_t>(band_stop - band_start), std::numeric_limits<double>::quiet_NaN());
  band_model_coefficients(weights, {usable.data(), usable.size()}, band_start, band_stop, out);
  return out;
}
} // namespace

TEST_CASE("band_model_coefficients is w^2 / (sum w)^2 over the usable bands, 0 for the others",
          "[band_model_coefficients]")
{
  const std::vector<float> weights = {1.F, 2.F, 3.F, 4.F};
  const xt::xtensor<bool, 1> usable = {true, true, false, true};

  // sum of the usable weights 1 + 2 + 4 = 7
  CHECK_THAT(run(weights, usable, 0, 4), Equals(std::vector<double>{1. / 49., 4. / 49., 0., 16. / 49.}));
  // the slice [1, 4): 2 + 4 = 6, and band 0 is left out
  CHECK_THAT(run(weights, usable, 1, 4), Equals(std::vector<double>{4. / 36., 0., 16. / 36.}));
}

TEST_CASE("band_model_coefficients is 0 everywhere when the usable weights sum to 0", "[band_model_coefficients]")
{
  // zero weights, and non-zero weights on bands that are not usable: no division by 0, no NaN
  const std::vector<float> zero_weights = {0.F, 0.F};
  const std::vector<float> weights = {1.F, 2.F};
  const xt::xtensor<bool, 1> all_usable = {true, true};
  const xt::xtensor<bool, 1> none_usable = {false, false};

  CHECK_THAT(run(zero_weights, all_usable, 0, 2), Equals(std::vector<double>{0., 0.}));
  CHECK_THAT(run(weights, none_usable, 0, 2), Equals(std::vector<double>{0., 0.}));
}
