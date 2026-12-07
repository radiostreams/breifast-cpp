#pragma once

#include <cstdint>

namespace breifast::common
{

/**
 * \brief The label of an island in a label image, shared by the CPU and GPU labelings: 0 is the background, 1..n the
 *        islands.
 *
 * 32 bits hold every provisional label of a plane, since the planes are limited to 2^31 - 1 pixels.
 */
using IslandLabel = std::uint32_t;

} // namespace breifast::common
