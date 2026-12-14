#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "cpu/order_statistics.hpp"

using namespace breifast::detail::median;
using Catch::Matchers::WithinRel;

namespace
{
/**
 * \brief Reference median of `|values|`: copies `|values|` into `scratch`, then std::nth_element.
 *
 * \param values   input, left unmodified
 * \param scratch  [out] buffer resized to `values.size()` and overwritten
 * \return the median of the absolute values
 */
float median_of_abs(std::span<const float> values, std::vector<float> &scratch)
{
  scratch.resize(values.size());
  std::transform(values.begin(), values.end(), scratch.begin(), [](float x) { return std::abs(x); });
  const size_t n = scratch.size();
  const size_t mid = n / 2;
  const auto cmp = [](float a, float b) { return a < b; };

  std::nth_element(scratch.begin(), scratch.begin() + mid, scratch.end(), cmp);
  const float hi = scratch[mid];
  if (n % 2 == 1)
  {
    return hi;
  }

  float lo = scratch[0];
  for (size_t i = 1; i < mid; ++i)
  {
    lo = std::max(lo, scratch[i]);
  }
  return (hi + lo) / 2.F;
}

/**
 * \brief Reference median of `values`: copies `values` into `scratch`, then std::nth_element.
 *
 * \param values   input, left unmodified
 * \param scratch  [out] buffer resized to `values.size()` and overwritten
 * \return the median
 */
float median_of(std::span<const float> values, std::vector<float> &scratch)
{
  scratch.assign(values.begin(), values.end());
  const size_t n = scratch.size();
  const size_t mid = n / 2;
  const auto cmp = [](float a, float b) { return a < b; };

  std::nth_element(scratch.begin(), scratch.begin() + mid, scratch.end(), cmp);
  const float hi = scratch[mid];
  if (n % 2 == 1)
  {
    return hi;
  }

  float lo = scratch[0];
  for (size_t i = 1; i < mid; ++i)
  {
    lo = std::max(lo, scratch[i]);
  }
  return (hi + lo) / 2.F;
}

bool same_value(float a, float b)
{
  return (std::isnan(a) && std::isnan(b)) || a == b;
}

/**
 * \brief Median of `values` with median_of, also checked against the radix version.
 *
 * Both helpers also run the radix version and require it to agree, so every value pinned below covers both.
 *
 * \param values  the values to take the median of
 * \param scratch  reusable working buffer of median_of
 * \return the median of `values`
 */
float median(const std::vector<float> &values, std::vector<float> &scratch)
{
  const float nth = median_of({values.data(), values.size()}, scratch);
  std::vector<std::uint32_t> histogram;
  CHECK(same_value(radix_median_of({values.data(), values.size()}, histogram), nth));
  return nth;
}

float median_abs(const std::vector<float> &values, std::vector<float> &scratch)
{
  const float nth = median_of_abs({values.data(), values.size()}, scratch);
  std::vector<std::uint32_t> histogram;
  CHECK(same_value(radix_median_of_abs({values.data(), values.size()}, histogram), nth));
  return nth;
}
} // namespace

TEST_CASE("median_of and median_of_abs pick the middle value for odd n and average the two middle values for even n",
          "[median]")
{
  // One scratch reused across every call, shrinking and growing.
  std::vector<float> scratch;

  CHECK_THAT(median({5.F, 1.F, 4.F, 2.F, 3.F}, scratch), WithinRel(3.F));
  CHECK_THAT(median({5.F, 1.F, 4.F, 2.F, 3.F, 6.F}, scratch), WithinRel(3.5F));
  CHECK_THAT(median({7.F}, scratch), WithinRel(7.F));
  CHECK_THAT(median({2.F, 8.F}, scratch), WithinRel(5.F));
  CHECK_THAT(median({-3.F, -1.F, -2.F}, scratch), WithinRel(-2.F));

  // Signs that would reorder the plain values, to prove the abs version ranks by magnitude.
  CHECK_THAT(median_abs({-5.F, 1.F, -4.F, 2.F, 3.F}, scratch), WithinRel(3.F));
  CHECK_THAT(median_abs({-6.F, 1.F, -4.F, 2.F, 3.F, 5.F}, scratch), WithinRel(3.5F));
  CHECK_THAT(median_abs({-7.F}, scratch), WithinRel(7.F));
  CHECK_THAT(median_abs({-2.F, 8.F}, scratch), WithinRel(5.F));
}

namespace
{
/**
 * \brief Same LCG as the Python reference, so both sides build bit-identical float32 inputs.
 *
 * Every value is an integer in [-10000, 10000] divided by 64, which is exact in float32, and the 20001-value range
 * forces many ties.
 *
 * \param n  number of values
 * \param seed  initial state of the generator
 * \return the `n` generated values
 */
std::vector<float> lcg_values(size_t n, uint32_t seed)
{
  std::vector<float> values(n);
  uint32_t state = seed;
  for (auto &value : values)
  {
    state = state * 1664525U + 1013904223U;
    value = static_cast<float>(static_cast<int>((state >> 8) % 20001) - 10000) / 64.F;
  }
  return values;
}
} // namespace

TEST_CASE("median_of and median_of_abs match numpy's median on seeded arrays with many ties, odd and even n",
          "[median]")
{
  // Expected values from np.median(x) and np.median(np.abs(x)) on the float32 arrays built by the same LCG.
  struct Case
  {
    size_t n;
    uint32_t seed;
    float median;
    float median_abs;
  };
  const std::vector<Case> cases{
      {1001, 7, -7.71875F, 76.09375F},
      {1000, 7, -7.5625F, 75.984375F},
      {100000, 42, 0.15625F, 78.578125F},
      {99999, 42, 0.15625F, 78.578125F},
  };

  std::vector<float> scratch;
  for (const auto &c : cases)
  {
    INFO("n=" << c.n << " seed=" << c.seed);
    const auto values = lcg_values(c.n, c.seed);
    CHECK_THAT(median(values, scratch), WithinRel(c.median));
    CHECK_THAT(median_abs(values, scratch), WithinRel(c.median_abs));
  }
}

TEST_CASE("median_of and median_of_abs handle ties, zeros of both signs, subnormals and infinities like numpy",
          "[median]")
{
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float subnormal_1 = 1e-40F;
  const float subnormal_2 = 2e-40F;
  const float subnormal_3 = 3e-40F;
  REQUIRE(std::fpclassify(subnormal_2) == FP_SUBNORMAL);

  std::vector<float> scratch;

  CHECK_THAT(median({4.F, 4.F, 4.F, 4.F, 4.F, 4.F, 4.F}, scratch), WithinRel(4.F));
  CHECK_THAT(median({3.F, 3.F, 3.F, 1.F, 3.F, 3.F}, scratch), WithinRel(3.F));
  // -0 and +0 compare equal, so this pins the value and leaves the sign of the returned zero free.
  CHECK_THAT(median({-0.F, 0.F, -0.F, 0.F, 0.F}, scratch), WithinRel(0.F));
  CHECK_THAT(median({subnormal_1, subnormal_3, subnormal_2}, scratch), WithinRel(subnormal_2));

  CHECK_THAT(median({-inf, 1.F, inf}, scratch), WithinRel(1.F));
  CHECK_THAT(median({1.F, inf}, scratch), WithinRel(inf));
  CHECK(std::isnan(median({-inf, inf}, scratch))); // (-inf + inf) / 2, same as numpy
  CHECK_THAT(median_abs({-inf, 1.F, inf}, scratch), WithinRel(inf));
  CHECK_THAT(median_abs({-inf, inf}, scratch), WithinRel(inf));
  CHECK_THAT(median_abs({-inf, 1.F, 2.F}, scratch), WithinRel(2.F));
  CHECK_THAT(median_abs({-0.F, 0.F, -0.F}, scratch), WithinRel(0.F));
}

TEST_CASE("radix_median_of and radix_median_of_abs return the same value as the nth_element versions on random arrays",
          "[median][radix]")
{
  // Each mode stresses a different part of the radix select: bin boundaries (normal, wide dynamic range), rank k-1
  // falling in a lower bin (heavy ties, few distinct values), key ordering around zero and at the extremes.
  std::mt19937 rng(20260929);
  std::vector<float> scratch;
  std::vector<std::uint32_t> histogram;
  size_t checked = 0;
  for (int trial = 0; trial < 6000; ++trial)
  {
    const size_t n = 1 + rng() % (trial % 10 == 0 ? 5000 : 40);
    std::vector<float> values(n);
    const int mode = trial % 6;
    for (auto &value : values)
    {
      switch (mode)
      {
      case 0:
        value = std::normal_distribution<float>(0.F, 1.F)(rng);
        break;
      case 1:
        value = static_cast<float>(static_cast<int>(rng() % 7) - 3);
        break;
      case 2:
        value = std::ldexp(static_cast<float>(rng() % 1000), -static_cast<int>(rng() % 160)); // subnormal to normal
        break;
      case 3:
        value = (rng() % 3 == 0) ? -0.F : static_cast<float>(rng() % 3);
        break;
      case 4:
        value = std::exponential_distribution<float>(1.F)(rng) * ((rng() % 2) ? 1e30F : -1e-30F);
        break;
      default:
      {
        constexpr float inf = std::numeric_limits<float>::infinity();
        const float choices[] = {-inf, inf, 1.F, -1.F, 1.00000012F, 0.99999994F};
        value = choices[rng() % 6];
      }
      }
    }
    INFO("trial=" << trial << " mode=" << mode << " n=" << n);
    const float expected = median(values, scratch);
    const float actual = radix_median_of({values.data(), values.size()}, histogram);
    CHECK(same_value(actual, expected));
    CHECK_THAT(radix_median_of_abs({values.data(), values.size()}, histogram), WithinRel(median_abs(values, scratch)));
    ++checked;
  }
  CHECK(checked == 6000);
}

namespace
{
/**
 * \brief `values` without their NaNs: what np.nanmedian takes the median of.
 *
 * \param values  the values, NaNs included
 * \return the values that are not NaN, in order
 */
std::vector<float> without_nan(const std::vector<float> &values)
{
  std::vector<float> kept;
  for (const float value : values)
  {
    if (!std::isnan(value))
    {
      kept.push_back(value);
    }
  }
  return kept;
}

const float positive_nan = std::numeric_limits<float>::quiet_NaN();
const float negative_nan = std::copysign(positive_nan, -1.F);
} // namespace

TEST_CASE("radix_nanmedian_of and radix_nanmedian_of_abs leave NaNs of both signs out, as np.nanmedian",
          "[median][radix]")
{
  constexpr float inf = std::numeric_limits<float>::infinity();
  REQUIRE(std::signbit(negative_nan));
  std::vector<std::uint32_t> histogram;
  const auto nanmedian = [&histogram](std::vector<float> values)
  { return radix_nanmedian_of({values.data(), values.size()}, histogram); };
  const auto nanmedian_abs = [&histogram](std::vector<float> values)
  { return radix_nanmedian_of_abs({values.data(), values.size()}, histogram); };

  // Odd and even counts of the values that are not NaN.
  CHECK(nanmedian({positive_nan, 3.F, negative_nan, 1.F, 2.F}) == 2.F);
  CHECK(nanmedian({positive_nan, 4.F, 1.F, negative_nan, 3.F, 2.F}) == 2.5F);
  // Negative NaNs: SignedKey alone would rank them below -inf and return 1.
  CHECK(nanmedian({negative_nan, negative_nan, 1.F, 2.F, 3.F}) == 2.F);
  // Infinities next to NaNs: +inf stays below every NaN.
  CHECK(nanmedian({inf, positive_nan, 1.F}) == inf);
  CHECK(nanmedian({-inf, negative_nan, 1.F, inf}) == 1.F);
  // Abs: magnitudes of the values that are not NaN.
  CHECK(nanmedian_abs({negative_nan, -3.F, 1.F, 2.F}) == 2.F);
  CHECK(nanmedian_abs({-inf, positive_nan, 1.F}) == inf);
  // No value left: NaN, as np.nanmedian.
  CHECK(std::isnan(nanmedian({positive_nan, negative_nan})));
  CHECK(std::isnan(nanmedian_abs({positive_nan, negative_nan})));
  CHECK(std::isnan(nanmedian({})));
  // Without NaN: the same value as radix_median_of.
  CHECK(nanmedian({5.F, 1.F, 4.F, 2.F}) == 3.F);
}

TEST_CASE("radix_nanmedian_of and radix_nanmedian_of_abs return the nth_element median of the values without NaN",
          "[median][radix]")
{
  // Random sizes, most of them not a multiple of the batch width, so the scalar tail counts NaNs too; NaN fractions
  // from none to all, with random signs; values with heavy ties so that rank k-1 often falls in a lower bin.
  std::mt19937 rng(20261203);
  std::vector<float> scratch;
  std::vector<std::uint32_t> histogram;
  for (int trial = 0; trial < 3000; ++trial)
  {
    const size_t n = 1 + rng() % (trial % 10 == 0 ? 5000 : 40);
    const unsigned nan_percent = std::array<unsigned, 5>{0, 10, 50, 90, 100}[trial % 5];
    std::vector<float> values(n);
    for (auto &value : values)
    {
      if (rng() % 100 < nan_percent)
      {
        value = (rng() % 2) ? positive_nan : negative_nan;
      }
      else
      {
        value = (trial % 2) ? std::normal_distribution<float>(0.F, 1.F)(rng)
                            : static_cast<float>(static_cast<int>(rng() % 7) - 3);
      }
    }
    INFO("trial=" << trial << " n=" << n << " nan_percent=" << nan_percent);
    const auto kept = without_nan(values);
    const float expected = kept.empty() ? positive_nan : median_of({kept.data(), kept.size()}, scratch);
    const float expected_abs = kept.empty() ? positive_nan : median_of_abs({kept.data(), kept.size()}, scratch);
    CHECK(same_value(radix_nanmedian_of({values.data(), values.size()}, histogram), expected));
    CHECK(same_value(radix_nanmedian_of_abs({values.data(), values.size()}, histogram), expected_abs));
  }
}
