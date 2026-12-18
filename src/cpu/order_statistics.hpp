/**
 * \file order_statistics.hpp
 * \brief Exact medians over float arrays.
 *
 * radix_median_of()/radix_median_of_abs() are used in production: two read-only passes, no copy of the input.
 * median_of()/median_of_abs() are the nth_element versions, kept as the reference for the tests.
 */
#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace breifast::detail::median
{
/**
 * \brief Exact median of `values`, same result as median_of().
 *
 * \param values     input, left unmodified
 * \param histogram  [out] workspace, resized to 65536 bins and overwritten
 * \return the median, NaN for empty input
 */
float radix_median_of(std::span<const float> values, std::vector<std::uint32_t> &histogram);

/**
 * \brief Exact median of `|values|`, same result as median_of_abs().
 *
 * \param values     input, left unmodified
 * \param histogram  [out] workspace, resized to 65536 bins and overwritten
 * \return the median of the absolute values, NaN for empty input
 */
float radix_median_of_abs(std::span<const float> values, std::vector<std::uint32_t> &histogram);

/**
 * \brief Exact median of the values that are not NaN, as np.nanmedian.
 *
 * \param values     input, left unmodified
 * \param histogram  [out] workspace, resized to 65536 bins and overwritten
 * \return the median, NaN for empty input or when all values are NaN
 */
float radix_nanmedian_of(std::span<const float> values, std::vector<std::uint32_t> &histogram);

/**
 * \brief Exact median of `|values|` over the values that are not NaN, as np.nanmedian(np.abs(values)).
 *
 * \param values     input, left unmodified
 * \param histogram  [out] workspace, resized to 65536 bins and overwritten
 * \return the median of the absolute values, NaN for empty input or when all values are NaN
 */
float radix_nanmedian_of_abs(std::span<const float> values, std::vector<std::uint32_t> &histogram);

/**
 * \brief Reference median of `|values|`: copies `|values|` into `scratch`, then std::nth_element.
 *
 * \param values   input, left unmodified
 * \param scratch  [out] buffer resized to `values.size()` and overwritten
 * \return the median of the absolute values
 */
template <typename T> float median_of_abs(std::span<const T> values, std::vector<T> &scratch);

/**
 * \brief Reference median of `values`: copies `values` into `scratch`, then std::nth_element.
 *
 * \param values   input, left unmodified
 * \param scratch  [out] buffer resized to `values.size()` and overwritten
 * \return the median
 */
template <typename T> float median_of(std::span<const T> values, std::vector<T> &scratch);

// Defined in order_statistics.cpp for float.
extern template float median_of_abs<float>(std::span<const float>, std::vector<float> &);
extern template float median_of<float>(std::span<const float>, std::vector<float> &);
} // namespace breifast::detail::median
