#pragma once

#include <algorithm>
#include <cstddef>

namespace breifast
{
/**
 * \brief Copies `nb` strided (ny, nx) planes into C-contiguous `dst` (nb * ny * nx).
 *
 * It works in 64 x 64 tiles so that a transposed source -- a store kept in (l, m) order read in (m, l) order -- is
 * read cache-friendly. Strides in bytes.
 *
 * \param src  first element of the source planes
 * \param nb   number of planes (bands)
 * \param sb   byte stride between planes of the source
 * \param sy   byte stride between rows of the source
 * \param sx   byte stride between columns of the source
 * \param ny   rows per plane
 * \param nx   columns per plane
 * \param dst  [out] C-contiguous destination, nb * ny * nx elements
 */
template <typename T>
void gather_planes(const char *src, std::ptrdiff_t nb, std::ptrdiff_t sb, std::ptrdiff_t sy, std::ptrdiff_t sx,
                   std::ptrdiff_t ny, std::ptrdiff_t nx, T *dst)
{
  constexpr std::ptrdiff_t B = 64;
  for (std::ptrdiff_t b = 0; b < nb; ++b)
  {
    for (std::ptrdiff_t y0 = 0; y0 < ny; y0 += B)
    {
      for (std::ptrdiff_t x0 = 0; x0 < nx; x0 += B)
      {
        for (std::ptrdiff_t y = y0; y < std::min(y0 + B, ny); ++y)
        {
          const char *row = src + b * sb + y * sy;
          T *out = dst + (static_cast<size_t>(b) * ny + y) * nx;
          for (std::ptrdiff_t x = x0; x < std::min(x0 + B, nx); ++x)
          {
            out[x] = *reinterpret_cast<const T *>(row + x * sx);
          }
        }
      }
    }
  }
}

/**
 * \brief The reverse of gather_planes: C-contiguous `src` back into strided planes.
 *
 * \param src  C-contiguous source, nb * ny * nx elements
 * \param nb   number of planes (bands)
 * \param dst  [out] first element of the destination planes
 * \param sb   byte stride between planes of the destination
 * \param sy   byte stride between rows of the destination
 * \param sx   byte stride between columns of the destination
 * \param ny   rows per plane
 * \param nx   columns per plane
 */
template <typename T>
void scatter_planes(const T *src, std::ptrdiff_t nb, char *dst, std::ptrdiff_t sb, std::ptrdiff_t sy, std::ptrdiff_t sx,
                    std::ptrdiff_t ny, std::ptrdiff_t nx)
{
  constexpr std::ptrdiff_t B = 64;
  for (std::ptrdiff_t b = 0; b < nb; ++b)
  {
    for (std::ptrdiff_t y0 = 0; y0 < ny; y0 += B)
    {
      for (std::ptrdiff_t x0 = 0; x0 < nx; x0 += B)
      {
        for (std::ptrdiff_t y = y0; y < std::min(y0 + B, ny); ++y)
        {
          char *row = dst + b * sb + y * sy;
          const T *in = src + (static_cast<size_t>(b) * ny + y) * nx;
          for (std::ptrdiff_t x = x0; x < std::min(x0 + B, nx); ++x)
          {
            *reinterpret_cast<T *>(row + x * sx) = in[x];
          }
        }
      }
    }
  }
}
} // namespace breifast
