#pragma once
#include <cstddef>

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

} // namespace breifast::plane_lot::detail
