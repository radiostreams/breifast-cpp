#pragma once
#include <cstddef>
#include <initializer_list>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

inline xt::xtensor<float, 2> make_plane(std::initializer_list<std::initializer_list<float>> rows)
{
  const size_t n_y = rows.size();
  const size_t n_x = rows.begin()->size();
  xt::xtensor<float, 2> plane;
  plane.resize({n_y, n_x});
  size_t i_y = 0;
  for (const auto &row : rows)
  {
    size_t i_x = 0;
    for (const auto value : row)
    {
      plane(i_y, i_x) = value;
      ++i_x;
    }
    ++i_y;
  }
  return plane;
}

inline xt::xtensor<float, 3> make_cube(std::initializer_list<std::initializer_list<std::initializer_list<float>>> channels)
{
  const size_t n_channels = channels.size();
  const size_t n_y = channels.begin()->size();
  const size_t n_x = channels.begin()->begin()->size();
  xt::xtensor<float, 3> cube;
  cube.resize({n_channels, n_y, n_x});
  size_t i_channel = 0;
  for (const auto &rows : channels)
  {
    size_t i_y = 0;
    for (const auto &row : rows)
    {
      size_t i_x = 0;
      for (const auto value : row)
      {
        cube(i_channel, i_y, i_x) = value;
        ++i_x;
      }
      ++i_y;
    }
    ++i_channel;
  }
  return cube;
}

inline xt::xtensor<bool, 2> make_mask(std::initializer_list<std::initializer_list<bool>> rows)
{
  const size_t n_y = rows.size();
  const size_t n_x = rows.begin()->size();
  xt::xtensor<bool, 2> mask;
  mask.resize({n_y, n_x});
  size_t i_y = 0;
  for (const auto &row : rows)
  {
    size_t i_x = 0;
    for (const auto value : row)
    {
      mask(i_y, i_x) = value;
      ++i_x;
    }
    ++i_y;
  }
  return mask;
}

inline xt::xtensor<bool, 1> make_mask1d(std::initializer_list<bool> values)
{
  xt::xtensor<bool, 1> mask;
  mask.resize({values.size()});
  size_t i = 0;
  for (const auto value : values)
  {
    mask(i) = value;
    ++i;
  }
  return mask;
}

/**
 * \brief A channel-major `[n_channels, n_pixels]` array laid out with `stride` elements between channels.
 *
 * \param contiguous  the channels, `n_pixels` apart
 * \param n_pixels    values per channel
 * \param stride      elements between two channels of the result, at least `n_pixels`
 * \param gap         value of the elements between the channels
 * \return the strided array
 */
template <typename T>
std::vector<T> with_channel_stride(const std::vector<T> &contiguous, size_t n_pixels, size_t stride, T gap)
{
  const size_t n_channels = contiguous.size() / n_pixels;
  std::vector<T> strided((n_channels - 1) * stride + n_pixels, gap);
  for (size_t c = 0; c < n_channels; ++c)
  {
    for (size_t p = 0; p < n_pixels; ++p)
    {
      strided[c * stride + p] = contiguous[c * n_pixels + p];
    }
  }
  return strided;
}
