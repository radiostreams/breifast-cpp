/**
 * \file itt_compat.hpp
 * \brief VTune ITT collection control, or nothing when meson finds no ittnotify.h (ITT_ROOT unset and no oneAPI VTune).
 */
#pragma once
#ifdef BREIFAST_HAVE_ITT
#include <ittnotify.h>
#else
#define __itt_pause()
#define __itt_resume()
#endif

namespace breifast
{

/// Resumes VTune collection while it lives and pauses it when it ends, also on an exception.
struct IttScope
{
  IttScope() { __itt_resume(); }
  ~IttScope() { __itt_pause(); }
  IttScope(const IttScope &) = delete;
  IttScope &operator=(const IttScope &) = delete;
};

} // namespace breifast
