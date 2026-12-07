#pragma once

#include <stdexcept>
#include <string>

namespace breifast::common::detail
{
/**
 * \brief Throws std::logic_error when `holds` is false.
 *
 * \param holds      the value of the checked condition
 * \param condition  its source text
 * \param message    what the condition guarantees
 * \param file       the source file of the check
 * \param line       its line
 */
inline void check(const bool holds, const char *const condition, const char *const message, const char *const file,
                  const int line)
{
  if (!holds) [[unlikely]]
  {
    throw std::logic_error{std::string{file} + ":" + std::to_string(line) + ": " + message + " (" + condition +
                           " is false)"};
  }
}
} // namespace breifast::common::detail

/**
 * \brief Throws std::logic_error with the file, the line and `message` when `condition` is false, in every build type.
 *
 * For the library's own invariants, which only a bug in it can break. The caller's input is checked before the run,
 * with std::invalid_argument, by validate_plane_inputs() and the spectron bindings.
 *
 * \param condition  the invariant
 * \param message    a string literal saying what the invariant guarantees
 */
#define BREIFAST_CHECK(condition, message)                                                                             \
  ::breifast::common::detail::check(static_cast<bool>(condition), #condition, message, __FILE__, __LINE__)
