#pragma once
#include <cmath>
#include <cstddef>
#include <mutex>
#include <span>
#include <unordered_map>

namespace breifast::plane_lot::detail
{

/**
 * \brief Tells whether any of the `n` values is true.
 *
 * Scans in blocks of 4096 so it stops at the first block that has one.
 *
 * \param values  `n` bools
 * \param n       number of values
 * \return true when any value is true
 */
bool any_true(const bool *values, size_t n);

/**
 * \brief Whether `values` holds at least one finite value; stops at the first one.
 *
 * \param values  the values, e.g. one channel of a cube
 * \return true if any value is finite
 */
bool any_finite(std::span<const float> values);

/**
 * \brief Median of the max of `n` iid standard-normal samples (breifast.py:67-74's `max_to_std_ratio`).
 *
 * Finds where the CDF of "max of n samples" crosses 0.5 via a 1000-point search over `[-10, 10]`, linearly
 * interpolating between the two straddling samples, in double as breifast.py's numpy (in float, 1 - f keeps few digits
 * near the crossing: the ratio of a 401 x 401 box was 1.6e-4 low). Result is cached in a process-wide map, keyed by
 * `n`, so it's computed at most once per distinct `n`. Defined here so that the GPU host code, which does not link the
 * CPU kernels, can use it.
 *
 * \param n  sample count (typically a postage-stamp box's pixel count)
 * \return the ratio, always non-negative
 */
inline float max_to_std_ratio(const size_t n)
{
  const auto compute = [](const size_t n)
  {
    constexpr size_t n_samples = 1'000;
    constexpr double x_ampl = 10.;
    double x_prev = -10.;
    double f_prev = 0.5 * (1. + std::erf(x_prev / std::sqrt(2.)));
    double F_prev = 1. - std::pow(1. - f_prev, static_cast<double>(n));
    for (size_t i = 1; i < n_samples; ++i)
    {
      const auto x_val = -x_ampl + static_cast<double>(i) * 2. * x_ampl / static_cast<double>(n_samples - 1);
      const auto f_val = 0.5 * (1. + std::erf(x_val / std::sqrt(2.)));
      const auto F_val = 1. - std::pow(1. - f_val, static_cast<double>(n));
      if (F_val >= 0.5)
      {
        return static_cast<float>(std::abs(x_prev + (x_val - x_prev) * (0.5 - F_prev) / (F_val - F_prev)));
      }
      x_prev = x_val;
      f_prev = f_val;
      F_prev = F_val;
    }
    return static_cast<float>(std::abs(x_prev));
  };

  static std::unordered_map<size_t, float> cache;
  static std::mutex cache_mutex;
  std::lock_guard<std::mutex> lock{cache_mutex};
  const auto it = cache.find(n);
  if (it != cache.cend())
  {
    return it->second;
  }
  const auto value = compute(n);
  cache.emplace(n, value);
  return value;
}

} // namespace breifast::plane_lot::detail
