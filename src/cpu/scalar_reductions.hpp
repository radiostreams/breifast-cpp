#pragma once
#include <cstddef>
#include <span>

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

} // namespace breifast::plane_lot::detail
