/**
 * \file order_statistics.hpp
 * \brief Exact medians over float arrays: radix selects, two read-only passes, no copy of the input.
 */
#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace breifast::detail::median
{
/**
 * \brief Exact median of `values`: the middle value for an odd count, the mean of the two middle values for an even
 *        count.
 *
 * \param values     input, left unmodified
 * \param histogram  [out] workspace, resized to 65536 bins and overwritten
 * \return the median, NaN for empty input
 */
float radix_median_of(std::span<const float> values, std::vector<std::uint32_t> &histogram);

/**
 * \brief Exact median of `|values|`, as radix_median_of().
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
} // namespace breifast::detail::median
