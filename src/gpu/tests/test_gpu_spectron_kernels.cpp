#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <xtensor/containers/xadapt.hpp>

#include "cpu/beam_kernel.hpp"
#include "cpu/channel_reductions.hpp"
#include "cpu/island_stamps.hpp"
#include "cpu/islands.hpp"
#include "cpu/order_statistics.hpp"
#include "cpu/pointwise.hpp"
#include "cpu/scalar_reductions.hpp"
#include "cpu/snr_filters.hpp"
#include "cpu/windows.hpp"
#include "gpu_band.hpp"
#include "gpu_kernels.hpp"
#include "gpu_plane.hpp"
#include "gpu_test_utils.hpp"
#include "plane_lot_dispatch.hpp"

/**
 * \file test_gpu_spectron_kernels.cpp
 * \brief The GPU kernels of the spectron path against the CPU functions they replace.
 */
namespace
{
using breifast::gpu::DeviceVector;
using breifast::gpu::Stream;
using breifast::gpu::test::download;
using breifast::gpu::test::upload;

/**
 * \brief Whether `a` and `b` are the same float: equal (-0 and +0 count as the same), or both NaN.
 */
bool same_float(const float a, const float b)
{
  return a == b || (std::isnan(a) && std::isnan(b));
}

/**
 * \brief Normal values of standard deviation `scale`, then zeros, signed zeros, infinities, NaNs, subnormals and
 *        values whose squares overflow.
 *
 * \param n_values  number of values, at least the 12 special ones
 * \param scale     standard deviation of the normal values
 * \param seed      seed of the generator
 * \return the values
 */
std::vector<float> test_values(const std::size_t n_values, const float scale, const unsigned int seed)
{
  std::mt19937 generator(seed);
  std::normal_distribution<float> normal(0.F, scale);
  std::vector<float> values(n_values);
  for (auto &value : values)
  {
    value = normal(generator);
  }
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float subnormal = std::numeric_limits<float>::denorm_min();
  const std::vector<float> special{0.F, -0.F, inf, -inf, nan, subnormal, -subnormal, 1e20F, -1e20F, 3e19F, 1.F, -1.F};
  std::copy(special.begin(), special.end(), values.begin());
  return values;
}
} // namespace

TEST_CASE("gpu_linear_polarized_intensity gives the CPU floats", "[gpu][spectron][stokes_p]")
{
  // 3 channels of 37 x 29 pixels: not a multiple of the 256-thread block. U's specials sit at other positions than
  // Q's, so that every pair (special, normal) and (normal, special) occurs.
  const std::size_t n_values = 3 * 37 * 29;
  const auto q = test_values(n_values, 2.F, 1);
  auto u = test_values(n_values, 0.5F, 2);
  std::rotate(u.begin(), u.begin() + 6, u.begin() + 24);

  std::vector<float> expected(n_values);
  breifast::plane_lot::detail::linear_polarized_intensity(q, u, expected);

  const Stream stream;
  auto device_q = upload(q);
  const auto device_u = upload(u);
  DeviceVector<float> device_out(n_values);

  SECTION("into another buffer")
  {
    breifast::gpu::gpu_linear_polarized_intensity(device_q, device_u, device_out, n_values, stream);
    const auto out = download(device_out, stream);
    for (std::size_t i = 0; i < n_values; ++i)
    {
      INFO("value " << i << ": q " << q[i] << ", u " << u[i]);
      CHECK(same_float(out[i], expected[i]));
    }
  }
  SECTION("in place of Q")
  {
    breifast::gpu::gpu_linear_polarized_intensity(device_q, device_u, device_q, n_values, stream);
    const auto out = download(device_q, stream);
    for (std::size_t i = 0; i < n_values; ++i)
    {
      INFO("value " << i << ": q " << q[i] << ", u " << u[i]);
      CHECK(same_float(out[i], expected[i]));
    }
  }
}

TEST_CASE("gpu_any_finite_per_channel gives the CPU's any_finite of each channel", "[gpu][spectron][usable]")
{
  // 37 x 29 pixels per channel, channels 41 floats apart: the padding holds finite values, which must not count
  const std::size_t n_pixels = 37 * 29;
  const std::size_t stride = n_pixels + 41;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::int32_t n_channels = 7;
  std::vector<float> cube(n_channels * stride, 1.F);
  const auto channel = [&](std::int32_t c) { return cube.begin() + static_cast<std::ptrdiff_t>(c * stride); };
  // 0: normal values; 1: all NaN; 2: NaN and infinities; 3: NaN but a finite last pixel; 4: zeros;
  // 5: NaN but a finite pixel in the middle of a block; 6: NaN but a subnormal first pixel
  std::fill(channel(1), channel(1) + n_pixels, nan);
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    channel(2)[static_cast<std::ptrdiff_t>(i)] = i % 3 == 0 ? nan : (i % 3 == 1 ? inf : -inf);
  }
  std::fill(channel(3), channel(3) + n_pixels, nan);
  channel(3)[n_pixels - 1] = -2.F;
  std::fill(channel(4), channel(4) + n_pixels, 0.F);
  std::fill(channel(5), channel(5) + n_pixels, nan);
  channel(5)[300] = 5.F;
  std::fill(channel(6), channel(6) + n_pixels, nan);
  channel(6)[0] = std::numeric_limits<float>::denorm_min();

  const Stream stream;
  const auto device_cube = upload(cube);
  // flags left over from an earlier call, which the call must clear
  auto device_flags = upload(std::vector<int>(n_channels, 7));
  breifast::gpu::gpu_any_finite_per_channel(device_cube, stride, n_pixels, n_channels, device_flags, stream);
  const auto flags = download(device_flags, stream);

  for (std::int32_t c = 0; c < n_channels; ++c)
  {
    INFO("channel " << c);
    const bool expected = breifast::plane_lot::detail::any_finite({&*channel(c), n_pixels});
    CHECK((flags[static_cast<std::size_t>(c)] != 0) == expected);
  }
  CHECK(flags == std::vector<int>{1, 0, 0, 1, 1, 1, 1});
}

TEST_CASE("gpu_mask_or with usable flags gives the CPU's or_accept_masks", "[gpu][spectron][accept_mask]")
{
  // 6 channels of 37 x 29 pixels, each pixel true with probability 1/8, in three layouts: channels back to back,
  // channels 41 elements apart, and one mask shared by every channel (stride 0)
  const std::size_t n_pixels = 37 * 29;
  const std::int32_t n_channels = 6;
  std::mt19937 generator(3);
  const auto random_masks = [&](std::size_t n)
  {
    std::vector<std::uint8_t> masks(n);
    for (auto &value : masks)
    {
      value = generator() % 8 == 0 ? 1 : 0;
    }
    return masks;
  };
  struct Layout
  {
    const char *name;
    std::size_t stride;
    std::size_t size;
  };
  const std::vector<Layout> layouts = {{"back to back", n_pixels, n_channels * n_pixels},
                                       {"padded", n_pixels + 41, n_channels * (n_pixels + 41)},
                                       {"shared", 0, n_pixels}};
  // channel 0 unusable, then a band with an unusable channel inside, a single-channel band, a band with no usable
  // channel
  const std::vector<std::uint8_t> usable = {0, 1, 0, 1, 1, 0};
  const std::vector<std::pair<std::int32_t, std::int32_t>> bands = {{0, 4}, {1, 4}, {4, 5}, {5, 6}, {0, 6}};

  const Stream stream;
  for (const auto &layout : layouts)
  {
    const auto masks = random_masks(layout.size);
    const auto device_masks = upload(masks);
    const auto device_usable = upload(usable);
    DeviceVector<std::uint8_t> device_out(n_pixels);
    for (const auto &[band_start, band_stop] : bands)
    {
      INFO(layout.name << ", band [" << band_start << ", " << band_stop << ")");
      std::unique_ptr<bool[]> usable_flags(new bool[n_channels]);
      std::unique_ptr<bool[]> mask_values(new bool[layout.size]);
      std::unique_ptr<bool[]> expected(new bool[n_pixels]);
      std::copy(usable.begin(), usable.end(), usable_flags.get());
      std::copy(masks.begin(), masks.end(), mask_values.get());
      const bool expected_any = breifast::plane_lot::detail::or_accept_masks(
          {mask_values.get(), layout.size}, layout.stride, n_pixels, band_start, band_stop, {expected.get(), n_pixels},
          {usable_flags.get(), static_cast<std::size_t>(n_channels)});

      auto device_any = upload(std::vector<int>{-1});
      breifast::gpu::gpu_mask_or(reinterpret_cast<const bool *>(device_masks.data()), layout.stride, n_pixels,
                                 band_start, band_stop, reinterpret_cast<bool *>(device_out.data()), device_any,
                                 reinterpret_cast<const bool *>(device_usable.data()), stream);
      const auto out = download(device_out, stream);
      const auto any = download(device_any, stream);
      CHECK((any[0] != 0) == expected_any);
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < n_pixels; ++i)
      {
        mismatches += (out[i] != 0) != expected[i] ? 1 : 0;
      }
      CHECK(mismatches == 0);
    }
  }
}

TEST_CASE("gpu_slice_image gives the CPU's slice image and all-zero test", "[gpu][spectron][slice_image]")
{
  // 6 channels of 37 x 29 pixels, 41 floats of padding apart, normal values with the special ones at the start
  const std::size_t n_pixels = 37 * 29;
  const std::size_t stride = n_pixels + 41;
  const std::int32_t n_channels = 6;
  std::vector<float> cube(n_channels * stride);
  for (std::int32_t c = 0; c < n_channels; ++c)
  {
    const auto values = test_values(n_pixels, 3.F, 10 + static_cast<unsigned int>(c));
    std::copy(values.begin(), values.end(), cube.begin() + static_cast<std::ptrdiff_t>(c * stride));
  }
  // channel 5 is all zeros
  std::fill_n(cube.begin() + static_cast<std::ptrdiff_t>(5 * stride), n_pixels, 0.F);
  const std::vector<float> weights = {0.7F, 1.3F, 0.11F, 2.9F, 0.5F, 1.F};
  const std::vector<std::uint8_t> usable = {1, 0, 1, 1, 1, 1};
  std::unique_ptr<bool[]> usable_flags(new bool[n_channels]);
  std::copy(usable.begin(), usable.end(), usable_flags.get());
  // a wide band with an unusable channel, a band of one usable channel among two, single channels, the zero channel
  const std::vector<std::pair<std::int32_t, std::int32_t>> bands = {{0, 5}, {1, 3}, {2, 3}, {3, 4}, {5, 6}, {4, 6}};

  const Stream stream;
  const auto device_cube = upload(cube);
  const auto device_weights = upload(weights);
  const auto device_usable = upload(usable);
  DeviceVector<float> device_out(n_pixels);
  for (const auto &[band_start, band_stop] : bands)
  {
    INFO("band [" << band_start << ", " << band_stop << ")");
    float weights_sum = 0.F;
    std::int32_t n_used = 0;
    for (std::int32_t c = band_start; c < band_stop; ++c)
    {
      weights_sum += usable[static_cast<std::size_t>(c)] ? weights[static_cast<std::size_t>(c)] : 0.F;
      n_used += usable[static_cast<std::size_t>(c)];
    }
    const float inv_weights_sum = 1.F / weights_sum;
    std::vector<float> expected(n_pixels);
    if (band_stop - band_start == 1)
    {
      std::copy_n(cube.begin() + static_cast<std::ptrdiff_t>(band_start * stride), n_pixels, expected.begin());
    }
    else
    {
      breifast::plane_lot::detail::weighted_band_image(cube, stride, weights, {}, 0, n_pixels, band_start, band_stop,
                                                       inv_weights_sum, 1.F / static_cast<float>(n_used), expected,
                                                       {usable_flags.get(), static_cast<std::size_t>(n_channels)});
    }
    const bool expected_any = !std::ranges::all_of(expected, [](float v) { return v == 0.F; });

    auto device_any = upload(std::vector<int>{-1});
    breifast::gpu::gpu_slice_image(device_cube, stride, device_weights,
                                   reinterpret_cast<const bool *>(device_usable.data()), n_pixels, band_start,
                                   band_stop, inv_weights_sum, device_out, device_any, stream);
    const auto out = download(device_out, stream);
    const auto any = download(device_any, stream);
    CHECK((any[0] != 0) == expected_any);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      if (!same_float(out[i], expected[i]))
      {
        if (mismatches < 5)
        {
          UNSCOPED_INFO("pixel " << i << ": gpu " << out[i] << ", cpu " << expected[i]);
        }
        ++mismatches;
      }
    }
    CHECK(mismatches == 0);
  }
}

TEST_CASE("gpu_subtract_band_mean gives the CPU's mean subtraction", "[gpu][spectron][band_mean]")
{
  // 5 mean images of 37 x 29 pixels, padded 41 floats apart or one image shared by every channel (stride 0); the plane
  // and the mean images hold normal values with the special ones at the start
  const std::size_t n_pixels = 37 * 29;
  const std::int32_t n_channels = 5;
  const auto plane = test_values(n_pixels, 2.F, 20);
  const std::vector<std::uint8_t> usable = {1, 0, 1, 1, 1};
  std::unique_ptr<bool[]> usable_flags(new bool[n_channels]);
  std::copy(usable.begin(), usable.end(), usable_flags.get());
  // a wide band with an unusable channel, one usable channel among two, a single channel
  const std::vector<std::pair<std::int32_t, std::int32_t>> bands = {{0, 5}, {1, 3}, {3, 4}, {2, 5}};

  const Stream stream;
  const auto device_usable = upload(usable);
  for (const std::size_t stride : {n_pixels + 41, std::size_t{0}})
  {
    const std::size_t n_images = stride == 0 ? 1 : n_channels;
    std::vector<float> mean_image(stride == 0 ? n_pixels : n_channels * stride);
    for (std::size_t c = 0; c < n_images; ++c)
    {
      const auto values = test_values(n_pixels, 0.5F, 30 + static_cast<unsigned int>(c));
      std::copy(values.begin(), values.end(), mean_image.begin() + static_cast<std::ptrdiff_t>(c * stride));
    }
    const auto device_mean_image = upload(mean_image);
    for (const auto &[band_start, band_stop] : bands)
    {
      INFO("stride " << stride << ", band [" << band_start << ", " << band_stop << ")");
      std::vector<float> expected = plane;
      if (band_stop - band_start == 1)
      {
        // a single-band slice subtracts its channel's mean image
        breifast::plane_lot::detail::subtract_into(
            {mean_image.data() + static_cast<std::size_t>(band_start) * stride, n_pixels}, expected);
      }
      else
      {
        std::vector<float> mean(n_pixels);
        breifast::plane_lot::detail::band_mean<float>(mean_image, stride,
                                                      {usable_flags.get(), static_cast<std::size_t>(n_channels)},
                                                      n_pixels, band_start, band_stop, mean);
        breifast::plane_lot::detail::subtract_into(mean, expected);
      }

      auto device_plane = upload(plane);
      breifast::gpu::gpu_subtract_band_mean(device_mean_image, stride,
                                            reinterpret_cast<const bool *>(device_usable.data()), n_pixels, band_start,
                                            band_stop, device_plane, stream);
      const auto out = download(device_plane, stream);
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < n_pixels; ++i)
      {
        if (!same_float(out[i], expected[i]))
        {
          if (mismatches < 5)
          {
            UNSCOPED_INFO("pixel " << i << ": gpu " << out[i] << ", cpu " << expected[i]);
          }
          ++mismatches;
        }
      }
      CHECK(mismatches == 0);
    }
  }
}

TEST_CASE("gpu_nanmedian_abs gives the CPU's NaN-skipping median", "[gpu][spectron][nanmedian]")
{
  const Stream stream;
  breifast::gpu::MedianScratch scratch;
  scratch.ensure();
  std::vector<std::uint32_t> histogram;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float scale = 1.4826F;

  std::vector<std::vector<float>> cases{
      {1.F},
      {nan},
      {-nan, nan, nan},
      {2.F, nan},
      {nan, -1.F, 3.F},
      {0.F, -0.F, nan, -0.F},
      {inf, -inf, nan, 1.F},
      {inf, inf, -nan, 5.F},
      {7.F, 7.F, 7.F, nan, 7.F, 1.F},
  };
  std::mt19937 generator(11);
  std::bernoulli_distribution is_nan(0.3);
  for (const std::size_t n_values : {std::size_t{1000}, std::size_t{1001}, std::size_t{262144}, std::size_t{262147}})
  {
    // ~30% NaNs of both signs, among normal values and the specials
    auto values = test_values(n_values, 3.F, static_cast<unsigned int>(n_values));
    for (auto &value : values)
    {
      if (is_nan(generator))
      {
        value = is_nan(generator) ? -nan : nan;
      }
    }
    cases.push_back(values);
    cases.push_back(test_values(n_values, 3.F, static_cast<unsigned int>(n_values) + 1)); // a single NaN
    std::vector<float> ties(n_values);
    for (std::size_t i = 0; i < n_values; ++i)
    {
      ties[i] = i % 3 == 0 ? nan : static_cast<float>(i % 5) - 2.F;
    }
    cases.push_back(ties);
    cases.push_back(std::vector<float>(n_values, nan));
  }

  for (std::size_t i_case = 0; i_case < cases.size(); ++i_case)
  {
    const auto &values = cases[i_case];
    INFO("case " << i_case << ", " << values.size() << " values");
    const float expected = breifast::detail::median::radix_nanmedian_of_abs(values, histogram) * scale;

    const auto device_values = upload(values);
    DeviceVector<float> device_out(1);
    breifast::gpu::gpu_nanmedian_abs(device_values, values.size(), device_out.data(), scale, scratch, stream);
    const auto out = download(device_out, stream);
    INFO("gpu " << out[0] << ", cpu " << expected);
    CHECK(same_float(out[0], expected));
  }
}

TEST_CASE("gpu_rms_noise_map leaves the non-finite pixels out, as the CPU rms_noise_map", "[gpu][spectron][rms_nan]")
{
  const Stream stream;
  breifast::gpu::MedianScratch median_scratch;
  median_scratch.ensure();
  std::vector<std::uint32_t> histogram;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  struct Plane
  {
    std::int32_t n_y;
    std::int32_t n_x;
    std::int32_t boxsize;
    double non_finite_fraction;
  };
  // a small plane, a plane of several parts (1536 outputs a side) and an all-NaN plane
  for (const auto &[n_y, n_x, boxsize, non_finite_fraction] :
       {Plane{300, 257, 5, 0.05}, Plane{1700, 1600, 41, 0.01}, Plane{40, 40, 5, 1.}})
  {
    INFO(n_y << " x " << n_x << ", box " << boxsize);
    const auto n_pixels = static_cast<std::size_t>(n_y) * static_cast<std::size_t>(n_x);
    std::mt19937 generator(static_cast<unsigned int>(n_pixels));
    std::normal_distribution<float> normal(0.F, 2.F);
    std::bernoulli_distribution non_finite(non_finite_fraction);
    std::uniform_int_distribution<int> kind(0, 2);
    std::vector<float> plane(n_pixels);
    for (auto &value : plane)
    {
      value = normal(generator);
      if (non_finite(generator))
      {
        const int k = kind(generator);
        value = k == 0 ? nan : (k == 1 ? inf : -inf);
      }
    }
    // a NaN block wider than the box, across the first part's edge on the large plane: windows without a finite pixel
    const std::int32_t block_y0 = n_y > 1536 ? 1500 : n_y / 3;
    const std::int32_t block_x0 = n_x > 1536 ? 1500 : n_x / 3;
    for (std::int32_t y = block_y0; y < std::min(block_y0 + 3 * boxsize, n_y); ++y)
    {
      for (std::int32_t x = block_x0; x < std::min(block_x0 + 3 * boxsize, n_x); ++x)
      {
        plane[static_cast<std::size_t>(y) * static_cast<std::size_t>(n_x) + static_cast<std::size_t>(x)] = nan;
      }
    }

    std::vector<float> row_window_sums(static_cast<std::size_t>(n_x));
    std::vector<std::int32_t> row_window_counts(static_cast<std::size_t>(n_x));
    std::vector<double> column_accumulators(static_cast<std::size_t>(n_x));
    std::vector<std::int64_t> column_counts(static_cast<std::size_t>(n_x));
    std::vector<float> expected(n_pixels);
    breifast::plane_lot::detail::rms_noise_map(plane, n_y, n_x, boxsize, row_window_sums, row_window_counts,
                                               column_accumulators, column_counts, expected);
    const float expected_median = breifast::detail::median::radix_median_of(expected, histogram);

    const auto device_plane = upload(plane);
    DeviceVector<double> device_scratch(breifast::gpu::gpu_rms_noise_map_scratch_size(n_y, n_x, boxsize));
    DeviceVector<float> device_rms(n_pixels);
    DeviceVector<float> device_median(1);
    breifast::gpu::gpu_rms_noise_map(device_plane, n_y, n_x, boxsize, device_scratch, device_rms, device_median,
                                     median_scratch, stream);
    const auto rms = download(device_rms, stream);
    const auto median = download(device_median, stream);

    CHECK(std::count(expected.begin(), expected.end(), 0.F) > 0);
    CHECK_THAT(rms, Catch::Matchers::Approx(expected).epsilon(1e-5F));
    CHECK(median[0] == Catch::Approx(expected_median).epsilon(1e-5));
  }
}

TEST_CASE("gpu_spectron_noise_map gives the CPU's noise map, inverse-variance sums and nanmedian",
          "[gpu][spectron][noise_map]")
{
  namespace cpu = breifast::plane_lot::detail;
  const Stream stream;
  breifast::gpu::MedianScratch median_scratch;
  median_scratch.ensure();
  std::vector<std::uint32_t> histogram;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr std::size_t n_pixels = 10007; // not a multiple of 4: the last values go one by one
  constexpr std::int32_t n_bands = 3;
  constexpr std::size_t band_stride = n_pixels + 5;

  const auto uniform_values = [&](const unsigned int seed, const float low, const float high)
  {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> uniform(low, high);
    std::vector<float> values(n_pixels);
    for (auto &value : values)
    {
      value = uniform(generator);
    }
    return values;
  };
  auto rms = uniform_values(1, 0.F, 2.F);
  rms[3] = 0.F; // windows without a finite pixel
  rms[4] = 0.F;
  auto dde = uniform_values(2, 0.F, 0.5F);
  dde[7] = nan; // a NaN noise term: a NaN noise and no inverse variance
  const auto selfnoise = uniform_values(3, -0.2F, 0.5F);
  const auto model = uniform_values(4, 0.F, 0.3F);
  std::vector<float> band_models(static_cast<std::size_t>(n_bands) * band_stride);
  {
    const auto values = uniform_values(5, 0.F, 0.3F);
    for (std::size_t i = 0; i < band_models.size(); ++i)
    {
      band_models[i] = values[i % n_pixels];
    }
  }
  const std::vector<double> band_coefficients{0.25, 0., 0.5};
  const auto scale = uniform_values(6, 0.5F, 1.5F);
  const auto inverse_variance_start = uniform_values(7, 0.F, 1.F);
  const auto model_excess_start = uniform_values(8, 0.F, 1.F);
  const auto channel_ivar_start = uniform_values(9, 0.F, 1.F);

  const auto device_rms = upload(rms);
  const auto device_dde = upload(dde);
  const auto device_selfnoise = upload(selfnoise);
  const auto device_model = upload(model);
  const auto device_band_models = upload(band_models);
  const auto device_band_coefficients = upload(band_coefficients);
  const auto device_scale = upload(scale);

  struct Case
  {
    bool rms_map;      ///< base from the rms map, else the constant
    bool band_models;  ///< the band models, else the model image
    bool scale_map;    ///< with the scale map
    bool sums;         ///< with the inverse-variance sums
    bool channel_ivar; ///< with pb_ivar's channel
  };
  for (const auto &[rms_map, use_band_models, scale_map, with_sums, with_channel_ivar] :
       {Case{true, true, true, true, true}, Case{false, false, false, true, false},
        Case{true, false, true, false, false}, Case{false, true, false, true, true}})
  {
    INFO("rms " << rms_map << ", band models " << use_band_models << ", scale " << scale_map << ", sums " << with_sums
                << ", pb_ivar " << with_channel_ivar);
    const float base_noise = rms_map ? 0.8F : 1.1F;

    cpu::NoiseTerms terms{.selfnoise_offset = selfnoise,
                          .selfnoise_scale = 1.3F,
                          .dde_noise = dde,
                          .dde_scale = 0.7F,
                          .noise_floor_excess = 0.05};
    breifast::gpu::GpuNoiseTerms device_terms{.selfnoise_offset = device_selfnoise.data(),
                                              .selfnoise_scale = 1.3F,
                                              .dde_noise = device_dde.data(),
                                              .dde_scale = 0.7F,
                                              .noise_floor_excess = 0.05};
    if (use_band_models)
    {
      terms.band_models = band_models;
      terms.band_models_stride = band_stride;
      terms.band_coefficients = band_coefficients;
      device_terms.band_models = device_band_models.data();
      device_terms.band_models_stride = band_stride;
      device_terms.n_bands = n_bands;
      device_terms.band_coefficients = device_band_coefficients.data();
    }
    else
    {
      terms.model = model;
      device_terms.model = device_model.data();
    }
    if (scale_map)
    {
      terms.scale = scale;
      device_terms.scale = device_scale.data();
    }

    std::vector<float> expected(n_pixels);
    std::vector<double> expected_iv(inverse_variance_start.begin(), inverse_variance_start.end());
    std::vector<double> expected_excess(model_excess_start.begin(), model_excess_start.end());
    std::vector<double> expected_channel(channel_ivar_start.begin(), channel_ivar_start.end());
    std::vector<double> band_iv(n_pixels);
    std::optional<cpu::InverseVarianceSums> sums;
    if (with_sums)
    {
      sums = cpu::InverseVarianceSums{expected_iv, expected_excess, band_iv};
    }
    if (rms_map)
    {
      cpu::combine_noise_map_rms(rms, base_noise, terms, expected, sums);
    }
    else
    {
      cpu::combine_noise_map_constant(base_noise, terms, expected, sums);
    }
    if (with_channel_ivar)
    {
      cpu::add_into(band_iv, expected_channel);
    }
    const float expected_median = breifast::detail::median::radix_nanmedian_of(expected, histogram);

    auto device_iv = upload(std::vector<double>(inverse_variance_start.begin(), inverse_variance_start.end()));
    auto device_excess = upload(std::vector<double>(model_excess_start.begin(), model_excess_start.end()));
    auto device_channel = upload(std::vector<double>(channel_ivar_start.begin(), channel_ivar_start.end()));
    const breifast::gpu::GpuInverseVarianceSums device_sums{device_iv.data(), device_excess.data(),
                                                            with_channel_ivar ? device_channel.data() : nullptr};
    const auto device_base_noise = upload(std::vector<float>{base_noise});
    DeviceVector<float> device_noise_map(n_pixels);
    DeviceVector<float> device_median(1);
    breifast::gpu::gpu_spectron_noise_map(rms_map ? device_rms.data() : nullptr, device_base_noise.data(), device_terms,
                                          with_sums ? &device_sums : nullptr, device_noise_map, n_pixels, device_median,
                                          median_scratch, stream);
    const auto noise_map = download(device_noise_map, stream);
    const auto median = download(device_median, stream);
    const auto out_iv = download(device_iv, stream);
    const auto out_excess = download(device_excess, stream);
    const auto out_channel = download(device_channel, stream);

    const auto close = [](const double a, const double b)
    { return a == b || (std::isnan(a) && std::isnan(b)) || std::abs(a - b) <= 1e-5 * std::abs(b); };
    const auto mismatches = [&](const auto &out, const auto &reference, const char *name)
    {
      std::size_t count = 0;
      for (std::size_t i = 0; i < n_pixels; ++i)
      {
        if (!close(out[i], reference[i]))
        {
          if (count < 5)
          {
            UNSCOPED_INFO(name << " pixel " << i << ": gpu " << out[i] << ", cpu " << reference[i]);
          }
          ++count;
        }
      }
      return count;
    };
    CHECK(std::isnan(noise_map[7]));
    CHECK(mismatches(noise_map, expected, "noise map") == 0);
    CHECK(close(median[0], expected_median));
    CHECK(mismatches(out_iv, expected_iv, "inverse variance") == 0);
    CHECK(mismatches(out_excess, expected_excess, "model excess") == 0);
    CHECK(mismatches(out_channel, expected_channel, "pb_ivar channel") == 0);
  }
}

TEST_CASE("gpu_snr_and_filters with usable flags gives the CPU's spectron SNR stage", "[gpu][spectron][snr_cutoff]")
{
  namespace cpu = breifast::plane_lot::detail;
  const Stream stream;
  constexpr std::int32_t n_channels = 8;
  constexpr std::int32_t band_start = 2;
  constexpr std::int32_t band_stop = 7;
  // channels 2, 4 and 6 of the band are usable
  const std::array<bool, n_channels> usable{true, true, true, false, true, false, true, true};
  const auto device_usable = upload(std::vector<bool>(usable.begin(), usable.end()));

  struct Case
  {
    std::size_t n_pixels; ///< a multiple of 4 takes the float4 loads, else the pixels go one by one
    bool shared_cutoff;   ///< one cutoff map for every channel (stride 0), else one per channel
    bool cutoffs;         ///< with the cutoff maps, else none: the NaN SNRs then reach the last mask
  };
  for (const auto &[n_pixels, shared_cutoff, cutoffs] :
       {Case{4096, false, true}, Case{4097, false, true}, Case{4096, true, true}, Case{4097, true, true},
        Case{4096, false, false}})
  {
    INFO(n_pixels << " pixels, shared cutoff " << shared_cutoff << ", cutoffs " << cutoffs);
    std::mt19937 generator(static_cast<unsigned int>(n_pixels) + (shared_cutoff ? 1U : 0U));
    std::normal_distribution<float> normal(0.F, 3.F);
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    std::vector<float> plane(n_pixels);
    std::vector<float> noise(n_pixels);
    std::vector<bool> accept(n_pixels);
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      plane[i] = normal(generator);
      noise[i] = 0.5F + uniform(generator);
      accept[i] = uniform(generator) < 0.9F;
    }
    noise[5] = 0.F; // invalid noise: SNR 0, out of the masks
    noise[6] = std::numeric_limits<float>::quiet_NaN();
    plane[9] = std::numeric_limits<float>::quiet_NaN(); // a NaN SNR under a valid noise: out of every mask
    plane[10] = -std::numeric_limits<float>::quiet_NaN();
    accept[9] = true;
    accept[10] = true;

    const std::size_t cutoff_stride = shared_cutoff ? 0 : n_pixels;
    const std::size_t n_maps = shared_cutoff ? 1 : static_cast<std::size_t>(n_channels);
    std::vector<float> snr_cutoff(n_maps * n_pixels);
    std::vector<float> flux_cutoff(n_maps * n_pixels);
    for (std::size_t i = 0; i < snr_cutoff.size(); ++i)
    {
      snr_cutoff[i] = 3.F * uniform(generator);
      flux_cutoff[i] = 2.F * uniform(generator);
    }

    breifast::common::SnrFilterParams params{.median_noise = 1.F,
                                             .max_sigma_bin = 20,
                                             .histogram_detail = 2,
                                             .reject_noise_threshold = 1.3F,
                                             .threshold = 2.F};
    const std::size_t n_bins = 2 * static_cast<std::size_t>(params.max_sigma_bin);

    // the CPU: the cutoff maps averaged over the usable channels in double, then the one-channel cascade
    std::vector<float> snr_mean(n_pixels);
    std::vector<float> flux_mean(n_pixels);
    cpu::band_mean<float>(snr_cutoff, cutoff_stride, usable, n_pixels, band_start, band_stop, snr_mean);
    cpu::band_mean<float>(flux_cutoff, cutoff_stride, usable, n_pixels, band_start, band_stop, flux_mean);
    std::vector<float> expected_snr(n_pixels);
    const auto expected_mask = std::make_unique<bool[]>(n_pixels);
    std::copy(accept.begin(), accept.end(), expected_mask.get());
    std::array<std::vector<std::int64_t>, 3> expected_histograms;
    for (auto &histogram : expected_histograms)
    {
      histogram.assign(n_bins, 0);
    }
    const auto summary = cpu::snr_and_filters(
        plane, noise, cutoffs ? std::span<const float>(snr_mean) : std::span<const float>(),
        cutoffs ? std::span<const float>(flux_mean) : std::span<const float>(), params, expected_snr,
        {expected_mask.get(), n_pixels}, {expected_histograms[0], expected_histograms[1], expected_histograms[2]});

    // the GPU: the band of the cutoff cubes with the usable flags
    params.band_start = band_start;
    params.band_stop = band_stop;
    const auto device_plane = upload(plane);
    const auto device_noise = upload(noise);
    const auto device_snr_cutoff = upload(snr_cutoff);
    const auto device_flux_cutoff = upload(flux_cutoff);
    const auto device_median_noise = upload(std::vector<float>{params.median_noise});
    const auto device_accept = upload(accept);
    DeviceVector<bool> device_mask(n_pixels);
    DeviceVector<float> device_snr(n_pixels);
    std::array<DeviceVector<unsigned long long>, 3> device_histograms{DeviceVector<unsigned long long>(n_bins),
                                                                      DeviceVector<unsigned long long>(n_bins),
                                                                      DeviceVector<unsigned long long>(n_bins)};
    DeviceVector<float> device_min(1);
    DeviceVector<float> device_max(1);
    DeviceVector<breifast::gpu::IslandLabel> device_labels(n_pixels);
    breifast::gpu::gpu_snr_and_filters(device_plane, device_noise, cutoffs ? device_snr_cutoff.data() : nullptr,
                                       cutoffs ? device_flux_cutoff.data() : nullptr, cutoff_stride, cutoff_stride,
                                       device_usable, device_median_noise, n_pixels, params, device_snr,
                                       device_accept, device_mask, device_histograms[0], device_histograms[1],
                                       device_histograms[2], device_min, device_max, device_labels, stream);
    const auto snr = download(device_snr, stream);
    const auto mask = download(device_mask.data(), n_pixels, stream);
    const auto min_sigma = download(device_min, stream);
    const auto max_sigma = download(device_max, stream);

    std::size_t snr_mismatches = 0;
    std::size_t mask_mismatches = 0;
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      const bool close = same_float(snr[i], expected_snr[i]) ||
                         std::abs(snr[i] - expected_snr[i]) <= 1e-5F * std::abs(expected_snr[i]);
      snr_mismatches += close ? 0 : 1;
      mask_mismatches += mask[i] == expected_mask[i] ? 0 : 1;
    }
    CHECK(snr_mismatches == 0);
    CHECK(mask_mismatches == 0);
    CHECK(std::count(mask.begin(), mask.end(), true) > 0);
    for (std::size_t k = 0; k < 3; ++k)
    {
      const auto histogram = download(device_histograms[k], stream);
      CHECK(std::equal(histogram.begin(), histogram.end(), expected_histograms[k].begin(),
                       [](const unsigned long long a, const std::int64_t b)
                       { return a == static_cast<unsigned long long>(b); }));
    }
    CHECK(min_sigma[0] == Catch::Approx(summary.min_sigma).epsilon(1e-5));
    CHECK(max_sigma[0] == Catch::Approx(summary.max_sigma).epsilon(1e-5));
  }
}

TEST_CASE("gpu_init_labels with values gives the CPU's threshold_mask and its initial labels",
          "[gpu][spectron][threshold_mask]")
{
  const Stream stream;
  constexpr std::size_t n_pixels = 5003;
  constexpr float threshold = 2.5F;
  auto values = test_values(n_pixels, 3.F, 21); // with NaN, infinities and zeros
  values[20] = threshold;                       // kept: |value| >= threshold
  values[21] = -threshold;
  values[22] = std::nextafter(threshold, 0.F); // dropped
  std::mt19937 generator(22);
  std::bernoulli_distribution in_mask(0.8);
  std::vector<bool> mask(n_pixels);
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    mask[i] = in_mask(generator);
  }
  for (std::size_t i = 0; i < 23; ++i)
  {
    mask[i] = true; // the specials are in the mask
  }

  const auto host_mask = std::make_unique<bool[]>(n_pixels);
  std::copy(mask.begin(), mask.end(), host_mask.get());
  const auto expected = std::make_unique<bool[]>(n_pixels);
  breifast::plane_lot::detail::threshold_mask(values, {host_mask.get(), n_pixels}, threshold,
                                              {expected.get(), n_pixels});
  CHECK(std::count(expected.get(), expected.get() + n_pixels, true) > 0);

  const auto device_values = upload(values);
  for (const bool in_place : {false, true})
  {
    INFO("in place " << in_place);
    auto device_mask = upload(mask);
    DeviceVector<bool> device_out(n_pixels);
    bool *const out = in_place ? device_mask.data() : device_out.data();
    DeviceVector<breifast::gpu::IslandLabel> device_labels(n_pixels);
    breifast::gpu::gpu_init_labels(device_mask, n_pixels, device_labels, device_values, threshold, out, stream);
    const auto out_mask = download(out, n_pixels, stream);
    const auto labels = download(device_labels, stream);

    std::size_t mask_mismatches = 0;
    std::size_t label_mismatches = 0;
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      mask_mismatches += out_mask[i] == expected[i] ? 0 : 1;
      const auto label = expected[i] ? static_cast<breifast::gpu::IslandLabel>(i) : breifast::gpu::background_label;
      label_mismatches += labels[i] == label ? 0 : 1;
    }
    CHECK(mask_mismatches == 0);
    CHECK(label_mismatches == 0);
  }
}

TEST_CASE("gpu_fill_islands writes the CPU's fill_island over the kept islands", "[gpu][spectron][fill_islands]")
{
  const Stream stream;
  constexpr std::size_t n_y = 61;
  constexpr std::size_t n_x = 83;
  constexpr std::size_t n_pixels = n_y * n_x;
  std::mt19937 generator(23);
  std::bernoulli_distribution in_mask(0.45);
  xt::xtensor<bool, 2> mask({n_y, n_x});
  for (auto &pixel : mask)
  {
    pixel = in_mask(generator);
  }
  const xt::xtensor<float, 2> image = xt::ones<float>({n_y, n_x});
  const auto islands = breifast::islands::label_islands(mask, image, image);
  const std::size_t n_islands = islands.peak_per_label.size();
  REQUIRE(n_islands > 10);

  // every third island dropped; the values hold NaN, infinities and zeros
  const auto values = test_values(n_islands, 3.F, 24);
  std::vector<bool> kept(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    kept[i] = i % 3 != 1;
  }
  const auto out_before = test_values(n_pixels, 1.F, 25);
  auto expected = out_before;
  const std::span<const breifast::islands::IslandLabel> labels(islands.labels.data(), n_pixels);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    if (kept[i])
    {
      breifast::islands::fill_island(labels, n_x, islands.peak_per_label[i],
                                     static_cast<breifast::islands::IslandLabel>(i + 1), values[i], expected);
    }
  }

  const auto device_labels = upload(std::vector<breifast::gpu::IslandLabel>(labels.begin(), labels.end()));
  const auto device_values = upload(values);
  const auto device_kept = upload(kept);
  auto device_out = upload(out_before);
  breifast::gpu::gpu_fill_islands(device_labels, n_pixels, device_values, device_kept, device_out, stream);
  const auto out = download(device_out, stream);

  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    mismatches += same_float(out[i], expected[i]) ? 0 : 1;
  }
  CHECK(mismatches == 0);
}

TEST_CASE("gpu_stamp_beam_chi2 gives the CPU's stamp_beam_chi2 with NaN pixels and NaN extremes",
          "[gpu][spectron][beam_chi2]")
{
  const Stream stream;
  constexpr std::int32_t n_y = 40;
  constexpr std::int32_t n_x = 50;
  constexpr std::int32_t halfsize = 4;
  constexpr float max_to_std = 3.7F;
  auto plane = test_values(static_cast<std::size_t>(n_y * n_x), 1.F, 26); // row 0 holds NaN, infinities and zeros
  plane[static_cast<std::size_t>(20 * n_x + 21)] = std::numeric_limits<float>::quiet_NaN();
  const xt::xtensor<float, 2> kernel = breifast::build_gaussian_beam_kernel(halfsize, 1.5F, 1.1F, 0.3F);
  const std::span<const float> kernel_span(kernel.data(), kernel.size());
  const float kernel_sum = xt::sum(kernel)();

  // corners, edges, the specials of row 0, a NaN pixel near (20, 20), clean interior peaks
  const std::vector<std::int64_t> peak_y{0, n_y - 1, 0, 2, 20, 20, 30, 12, 25, 33};
  const std::vector<std::int64_t> peak_x{0, n_x - 1, 6, 30, 20, 26, 10, 40, n_x - 2, 25};
  // the extremes of the donuts: finite, 0, and NaN when a donut has a NaN
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> extreme{2.F, 3.F, 4.F, 0.F, nan, 2.5F, 3.5F, 1.F, nan, 4.5F};
  const std::size_t n_islands = peak_y.size();

  std::vector<float> expected(n_islands);
  std::vector<float> stamp(static_cast<std::size_t>((2 * halfsize + 1) * (2 * halfsize + 1)));
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    breifast::plane_lot::detail::stamp_extract(plane, n_y, n_x, static_cast<std::int32_t>(peak_y[i]),
                                               static_cast<std::int32_t>(peak_x[i]), halfsize, stamp);
    expected[i] = breifast::plane_lot::detail::stamp_beam_chi2(stamp, kernel_span, halfsize, extreme[i] / max_to_std);
  }

  const auto device_plane = upload(plane);
  const auto device_peak_y = upload(peak_y);
  const auto device_peak_x = upload(peak_x);
  const auto device_kernel = upload(std::vector<float>(kernel_span.begin(), kernel_span.end()));
  const auto device_extreme = upload(extreme);
  DeviceVector<float> device_chi2(n_islands);
  const breifast::gpu::StampWindows windows{.plane = device_plane.data(),
                                            .n_y = n_y,
                                            .n_x = n_x,
                                            .peak_y = device_peak_y.data(),
                                            .peak_x = device_peak_x.data(),
                                            .radius = halfsize,
                                            .inner_half = -1};
  breifast::gpu::gpu_stamp_beam_chi2(windows, device_kernel, kernel_sum,
                                     static_cast<breifast::gpu::IslandLabel>(n_islands), device_extreme,
                                     1.F / max_to_std, device_chi2, stream);
  const auto chi2 = download(device_chi2, stream);

  for (std::size_t i = 0; i < n_islands; ++i)
  {
    INFO("island " << i << ": " << chi2[i] << " against " << expected[i]);
    if (std::isnan(expected[i]))
    {
      CHECK(std::isnan(chi2[i]));
    }
    else
    {
      CHECK(chi2[i] == Catch::Approx(expected[i]).epsilon(1e-5));
    }
  }
  CHECK(std::count_if(expected.begin(), expected.end(), [](const float value) { return std::isnan(value); }) > 0);
  CHECK(std::count_if(expected.begin(), expected.end(), [](const float value) { return value > 0.F; }) > 0);
}

TEST_CASE("gpu_stamp_psf_shape gives the CPU's stamp_psf_shape", "[gpu][spectron][psf_shape]")
{
  const Stream stream;
  constexpr std::int32_t n_y = 64;
  constexpr std::int32_t n_x = 72;
  constexpr std::size_t n_pixels = static_cast<std::size_t>(n_y * n_x);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto plane = test_values(n_pixels, 1.F, 27); // row 0 holds NaN, infinities and zeros
  plane[static_cast<std::size_t>(30 * n_x + 30)] = nan;
  plane[static_cast<std::size_t>(45 * n_x + 50)] = nan;

  // islands where |plane| > 1, of both signs; the geometry's radius is clipped by the pad
  xt::xtensor<bool, 2> mask({static_cast<std::size_t>(n_y), static_cast<std::size_t>(n_x)});
  const xt::xtensor<float, 2> image = xt::adapt(plane, std::array<std::size_t, 2>{mask.shape(0), mask.shape(1)});
  mask = xt::abs(image) > 1.F;
  const xt::xtensor<float, 2> ones = xt::ones<float>(image.shape());
  const auto islands = breifast::islands::label_islands(mask, image, ones);
  const std::size_t n_islands = islands.peak_per_label.size();
  REQUIRE(n_islands > 20);
  const auto geometry = breifast::plane_lot::detail::build_psf_stamp_geometry(1.2, 0.9, 0.4, 12);

  std::vector<std::int64_t> peak_y(n_islands);
  std::vector<std::int64_t> peak_x(n_islands);
  std::vector<float> flux(n_islands);
  std::vector<double> expected_isolation(n_islands);
  std::vector<double> expected_without_others(n_islands);
  std::vector<double> expected_correlation(n_islands);
  const std::span<const breifast::islands::IslandLabel> labels(islands.labels.data(), n_pixels);
  const auto width = static_cast<std::size_t>(2 * geometry.radius + 1);
  std::vector<float> stamp(width * width);
  std::vector<std::int32_t> distance(width * width);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    const auto [y, x] = islands.peak_per_label[i].coordinates;
    peak_y[i] = static_cast<std::int64_t>(y);
    peak_x[i] = static_cast<std::int64_t>(x);
    flux[i] = plane[y * static_cast<std::size_t>(n_x) + x];
    breifast::plane_lot::detail::stamp_extract(plane, n_y, n_x, static_cast<std::int32_t>(y),
                                               static_cast<std::int32_t>(x), geometry.radius, stamp);
    const auto shape = breifast::plane_lot::detail::stamp_psf_shape(
        stamp, labels, n_y, n_x, static_cast<std::int32_t>(y), static_cast<std::int32_t>(x),
        static_cast<breifast::islands::IslandLabel>(i + 1), flux[i], geometry, distance);
    expected_isolation[i] = shape.isolation;
    expected_without_others[i] = shape.isolation_without_others;
    expected_correlation[i] = shape.core_correlation;
  }

  const auto device_plane = upload(plane);
  const auto device_labels = upload(std::vector<breifast::gpu::IslandLabel>(labels.begin(), labels.end()));
  const auto device_peak_y = upload(peak_y);
  const auto device_peak_x = upload(peak_x);
  const auto device_flux = upload(flux);
  std::vector<std::uint8_t> region(geometry.region.size());
  std::transform(geometry.region.begin(), geometry.region.end(), region.begin(),
                 [](const breifast::plane_lot::detail::PsfRegion value) { return static_cast<std::uint8_t>(value); });
  const auto device_region = upload(region);
  const auto device_core_template = upload(geometry.core_template);
  DeviceVector<double> device_isolation(n_islands);
  DeviceVector<double> device_without_others(n_islands);
  DeviceVector<double> device_correlation(n_islands);
  const breifast::gpu::StampWindows windows{.plane = device_plane.data(),
                                            .n_y = n_y,
                                            .n_x = n_x,
                                            .peak_y = device_peak_y.data(),
                                            .peak_x = device_peak_x.data(),
                                            .radius = geometry.radius,
                                            .inner_half = -1};
  const breifast::gpu::PsfGeometry device_geometry{.region = device_region.data(),
                                                   .core_template = device_core_template.data(),
                                                   .radius = geometry.radius,
                                                   .dilation_steps = geometry.dilation_steps,
                                                   .core_template_sum2 = geometry.core_template_sum2,
                                                   .n_core = static_cast<std::uint32_t>(geometry.n_core)};
  breifast::gpu::gpu_stamp_psf_shape(windows, device_labels, device_flux,
                                     static_cast<breifast::gpu::IslandLabel>(n_islands), device_geometry,
                                     device_isolation, device_without_others, device_correlation, stream);
  const auto isolation = download(device_isolation, stream);
  const auto without_others = download(device_without_others, stream);
  const auto correlation = download(device_correlation, stream);

  const auto mismatches = [](const std::vector<double> &got, const std::vector<double> &expected)
  {
    std::size_t count = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
    {
      const bool same = std::isnan(expected[i]) ? std::isnan(got[i])
                                                : got[i] == Catch::Approx(expected[i]).epsilon(1e-5).margin(1e-6);
      count += same ? 0 : 1;
    }
    return count;
  };
  CHECK(mismatches(isolation, expected_isolation) == 0);
  CHECK(mismatches(without_others, expected_without_others) == 0);
  CHECK(mismatches(correlation, expected_correlation) == 0);

  // the cases are there: NaN correlations, finite ones, and islands whose neighbours change the isolation
  const auto is_nan = [](const double value) { return std::isnan(value); };
  CHECK(std::count_if(expected_correlation.begin(), expected_correlation.end(), is_nan) > 0);
  CHECK(std::count_if(expected_correlation.begin(), expected_correlation.end(), is_nan) <
        static_cast<std::ptrdiff_t>(n_islands));
  std::size_t changed_by_neighbours = 0;
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    changed_by_neighbours += expected_without_others[i] != expected_isolation[i] ? 1 : 0;
  }
  CHECK(changed_by_neighbours > 0);
}

TEST_CASE("gpu_island_dipole gives the CPU's island_dipole", "[gpu][spectron][dipole]")
{
  const Stream stream;
  constexpr std::int32_t n_y = 50;
  constexpr std::int32_t n_x = 60;
  constexpr double radius = 6.;
  auto plane = test_values(static_cast<std::size_t>(n_y * n_x), 1.F, 28); // row 0 holds NaN, infinities and zeros
  const auto at = [](const std::int32_t y, const std::int32_t x) { return static_cast<std::size_t>(y * n_x + x); };
  plane[at(25, 25)] = 0.F; // a peak of flux 0

  // sources: random, plus hand-placed ones for the cases below
  std::mt19937 generator(29);
  std::uniform_real_distribution<double> coordinate_y(-3., n_y + 3.);
  std::uniform_real_distribution<double> coordinate_x(-3., n_x + 3.);
  std::normal_distribution<double> source_flux(0., 2.);
  std::vector<double> source_x;
  std::vector<double> source_y;
  std::vector<double> source_fluxes;
  const auto add_source = [&](const double y, const double x)
  {
    source_y.push_back(y);
    source_x.push_back(x);
    source_fluxes.push_back(source_flux(generator));
  };
  add_source(10.25, 31.25); // mirror of (10, 30) at (10.5, 32.5): halves rounded to even, down on both axes
  add_source(20., 13.);     // two sources at distance 3 of (20, 10): the first one wins
  add_source(20., 7.);
  add_source(2., -1.5);   // mirror of (3, 1) at (1, -4): off the plane
  add_source(25., 27.);   // the peak of flux 0 at (25, 25)
  add_source(48.5, 58.5); // mirror of (47, 57) at (50, 60), off the plane; (46, 56) mirrors on the clipped corner
  add_source(1., 1.);     // mirror windows over row 0's NaN and infinities
  for (int i = 0; i < 40; ++i)
  {
    add_source(coordinate_y(generator), coordinate_x(generator));
  }
  add_source(std::numeric_limits<double>::quiet_NaN(), 5.); // a NaN distance is never the nearest

  // peaks: the hand-placed cases, then random ones
  std::vector<std::int64_t> peak_y{10, 20, 3, 25, 47, 46, 0, 2, 40};
  std::vector<std::int64_t> peak_x{30, 10, 1, 25, 57, 56, 2, 0, 5};
  std::uniform_int_distribution<std::int32_t> row(0, n_y - 1);
  std::uniform_int_distribution<std::int32_t> column(0, n_x - 1);
  for (int i = 0; i < 300; ++i)
  {
    peak_y.push_back(row(generator));
    peak_x.push_back(column(generator));
  }
  const std::size_t n_islands = peak_y.size();
  std::vector<float> flux(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    flux[i] = plane[at(static_cast<std::int32_t>(peak_y[i]), static_cast<std::int32_t>(peak_x[i]))];
  }

  const breifast::islands::DipoleSources sources{source_x, source_y, source_fluxes};
  std::vector<breifast::islands::DipoleMeasure> expected(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    expected[i] = breifast::islands::island_dipole(plane, n_y, n_x, static_cast<std::int32_t>(peak_y[i]),
                                                   static_cast<std::int32_t>(peak_x[i]), flux[i], sources, radius);
  }

  const auto device_plane = upload(plane);
  const auto device_peak_y = upload(peak_y);
  const auto device_peak_x = upload(peak_x);
  const auto device_flux = upload(flux);
  const auto device_source_x = upload(source_x);
  const auto device_source_y = upload(source_y);
  const auto device_source_flux = upload(source_fluxes);
  DeviceVector<double> device_out_flux(n_islands);
  DeviceVector<double> device_out_ratio(n_islands);
  DeviceVector<double> device_out_separation(n_islands);
  const breifast::gpu::GpuDipoleSources device_sources{.x = device_source_x.data(),
                                                       .y = device_source_y.data(),
                                                       .flux = device_source_flux.data(),
                                                       .n = source_x.size()};
  breifast::gpu::gpu_island_dipole(device_plane, n_y, n_x, device_peak_y, device_peak_x, device_flux,
                                   static_cast<breifast::gpu::IslandLabel>(n_islands), device_sources, radius,
                                   device_out_flux, device_out_ratio, device_out_separation, stream);
  const auto out_flux = download(device_out_flux, stream);
  const auto out_ratio = download(device_out_ratio, stream);
  const auto out_separation = download(device_out_separation, stream);

  const auto same = [](const double got, const double expected)
  { return std::isnan(expected) ? std::isnan(got) : got == Catch::Approx(expected).epsilon(1e-12); };
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    const bool island_same = same(out_flux[i], expected[i].source_flux) &&
                             same(out_ratio[i], expected[i].mirror_ratio) &&
                             same(out_separation[i], expected[i].separation);
    if (!island_same)
    {
      UNSCOPED_INFO("island " << i << " at (" << peak_y[i] << ", " << peak_x[i] << ")");
    }
    mismatches += island_same ? 0 : 1;
  }
  CHECK(mismatches == 0);

  // the cases are there: no source within the radius, a NaN ratio with a source, finite ratios
  const auto count = [&](const auto &predicate) { return std::count_if(expected.begin(), expected.end(), predicate); };
  CHECK(count([](const auto &m) { return std::isnan(m.separation); }) > 0);
  CHECK(count([](const auto &m) { return !std::isnan(m.separation) && std::isnan(m.mirror_ratio); }) > 0);
  CHECK(count([](const auto &m) { return std::isfinite(m.mirror_ratio); }) > 0);
  CHECK(expected[1].source_flux == source_fluxes[1]); // the first of the two sources at distance 3
}

TEST_CASE("gpu_island_boost gives the CPU's island_boost with NaN baselines", "[gpu][spectron][boost]")
{
  const Stream stream;
  constexpr std::size_t n_y = 40;
  constexpr std::size_t n_x = 50;
  constexpr std::size_t n_pixels = n_y * n_x;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::mt19937 generator(30);
  std::bernoulli_distribution in_mask(0.4);
  xt::xtensor<bool, 2> mask({n_y, n_x});
  for (auto &pixel : mask)
  {
    pixel = in_mask(generator);
  }
  mask(0, 0) = true; // a one-pixel island whose only ratio is NaN
  mask(0, 1) = false;
  mask(1, 0) = false;
  const xt::xtensor<float, 2> ones = xt::ones<float>({n_y, n_x});
  const auto islands = breifast::islands::label_islands(mask, ones, ones);
  const std::size_t n_islands = islands.peak_per_label.size();
  REQUIRE(n_islands > 20);
  const std::span<const breifast::islands::IslandLabel> labels(islands.labels.data(), n_pixels);

  // NaN baselines at the first pixel of every third island, and at other random pixels
  auto baseline = test_values(n_pixels, 1.F, 31);
  baseline[0] = nan;
  std::vector<bool> seen(n_islands + 1);
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    if (labels[i] != 0 && !seen[labels[i]])
    {
      seen[labels[i]] = true;
      baseline[i] = labels[i] % 3 == 0 ? nan : baseline[i];
    }
  }
  std::bernoulli_distribution nan_pixel(0.05);
  for (std::size_t i = 1; i < n_pixels; ++i)
  {
    baseline[i] = nan_pixel(generator) ? nan : baseline[i];
  }
  const auto flux = test_values(n_islands, 2.F, 32);

  std::vector<float> expected(n_islands);
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    expected[i] = breifast::islands::island_boost(labels, baseline, n_x, islands.peak_per_label[i],
                                                  static_cast<breifast::islands::IslandLabel>(i + 1), flux[i]);
  }

  const auto device_labels = upload(std::vector<breifast::gpu::IslandLabel>(labels.begin(), labels.end()));
  const auto device_baseline = upload(baseline);
  const auto device_flux = upload(flux);
  DeviceVector<float> device_boost(n_islands);
  breifast::gpu::IslandScratch scratch;
  scratch.ensure(n_islands);
  breifast::gpu::gpu_island_boost(device_labels, device_baseline, n_pixels,
                                  static_cast<breifast::gpu::IslandLabel>(n_islands), device_flux, device_boost,
                                  scratch, stream);
  const auto boost = download(device_boost, stream);

  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    mismatches += same_float(boost[i], expected[i]) ? 0 : 1;
  }
  CHECK(mismatches == 0);
  CHECK(std::isnan(expected[0])); // the one-pixel island at (0, 0)
  CHECK(std::count_if(expected.begin(), expected.end(), [](const float value) { return !std::isnan(value); }) >
        static_cast<std::ptrdiff_t>(n_islands / 2));
}

TEST_CASE("gpu_spectral_variance_moments gives the CPU's band squares and adds into the run's accumulators",
          "[gpu][spectron][variance]")
{
  const Stream stream;
  constexpr std::size_t n_pixels = 3001;
  constexpr std::int32_t n_channels = 7;
  constexpr std::size_t n_slots = 2;
  const auto n_cube = static_cast<std::size_t>(n_channels) * n_pixels;
  std::vector<float> cube(n_cube);
  for (std::int32_t c = 0; c < n_channels; ++c)
  {
    const auto values = test_values(n_pixels, 1.F, 40 + static_cast<unsigned int>(c)); // NaN, infinities, zeros
    std::copy(values.begin(), values.end(), cube.begin() + static_cast<std::ptrdiff_t>(c) * n_pixels);
  }
  const std::array<bool, n_channels> usable{true, false, true, true, false, true, true};
  constexpr std::int64_t n_usable = 5;
  const auto device_cube = upload(cube);
  const auto device_usable = upload(std::vector<bool>(usable.begin(), usable.end()));

  // the plane's sums and band squares
  std::vector<float> sum2(n_pixels);
  std::vector<float> sum3(n_pixels);
  std::vector<float> sum4(n_pixels);
  std::vector<float> band_squares(n_cube);
  breifast::plane_lot::detail::spectral_variance_moments(cube, n_pixels, usable, n_pixels, sum2, sum3, sum4,
                                                         band_squares);
  DeviceVector<float> device_sum2(n_pixels);
  DeviceVector<float> device_sum3(n_pixels);
  DeviceVector<float> device_sum4(n_pixels);
  DeviceVector<float> device_band_squares(n_cube);
  breifast::gpu::gpu_spectral_variance_moments(device_cube, device_usable, device_sum2, device_sum3, device_sum4,
                                               n_pixels, n_channels, device_band_squares, nullptr, stream);
  const auto count_mismatches = [](const auto &got, const auto &expected)
  {
    std::size_t count = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
    {
      const bool same = got[i] == expected[i] || (std::isnan(got[i]) && std::isnan(expected[i]));
      count += same ? 0 : 1;
    }
    return count;
  };
  CHECK(count_mismatches(download(device_sum2, stream), sum2) == 0);
  CHECK(count_mismatches(download(device_sum3, stream), sum3) == 0);
  CHECK(count_mismatches(download(device_sum4, stream), sum4) == 0);
  CHECK(count_mismatches(download(device_band_squares, stream), band_squares) == 0);

  // the run's accumulators, from earlier planes: random, with NaN in some maxima
  std::mt19937 generator(41);
  std::normal_distribution<double> normal(0., 3.);
  std::uniform_int_distribution<std::int64_t> earlier_counts(0, 50);
  const auto random_doubles = [&](const std::size_t n)
  {
    std::vector<double> values(n);
    for (auto &value : values)
    {
      value = normal(generator);
    }
    return values;
  };
  const auto start_sum2 = random_doubles(n_pixels);
  const auto start_sum3 = random_doubles(n_pixels);
  const auto start_sum4 = random_doubles(n_pixels);
  std::vector<std::int64_t> start_counts(n_pixels);
  for (auto &count : start_counts)
  {
    count = earlier_counts(generator);
  }
  auto start_max2 = random_doubles(n_slots * n_pixels);
  auto start_max4 = random_doubles(n_slots * n_pixels);
  for (std::size_t i = 100; i < 120; ++i)
  {
    start_max2[i] = std::numeric_limits<double>::quiet_NaN();
    start_max4[n_pixels + i] = std::numeric_limits<double>::quiet_NaN();
  }
  const auto start_band_squares = random_doubles(n_cube);
  const auto inv_var = random_doubles(n_pixels);
  const auto model_excess = random_doubles(n_pixels);
  const auto start_inv_var_sum = random_doubles(n_pixels);
  const auto start_model_excess_sum = random_doubles(n_pixels);
  const auto device_inv_var = upload(inv_var);
  const auto device_model_excess = upload(model_excess);

  for (const bool any_usable : {true, false})
  {
    INFO("any usable channel " << any_usable);
    const std::array<bool, n_channels> flags = any_usable ? usable : std::array<bool, n_channels>{};
    const std::int64_t plane_usable = any_usable ? n_usable : 0;

    auto sum2_expected = start_sum2;
    auto sum3_expected = start_sum3;
    auto sum4_expected = start_sum4;
    auto counts_expected = start_counts;
    auto max2_expected = start_max2;
    auto max4_expected = start_max4;
    auto band_squares_expected = start_band_squares;
    breifast::plane_lot::detail::spectral_variance_moments(cube, n_pixels, flags, n_pixels, sum2, sum3, sum4);
    for (std::size_t c = 0; c < static_cast<std::size_t>(n_channels); ++c)
    {
      if (flags[c])
      {
        breifast::plane_lot::detail::add_squares_into(
            std::span<const float>(cube).subspan(c * n_pixels, n_pixels),
            std::span<double>(band_squares_expected).subspan(c * n_pixels, n_pixels));
      }
    }
    const breifast::plane_lot::detail::VarianceAccumulators accumulators{.sum2 = sum2_expected,
                                                                         .sum3 = sum3_expected,
                                                                         .sum4 = sum4_expected,
                                                                         .counts = counts_expected,
                                                                         .max2 = max2_expected,
                                                                         .max4 = max4_expected,
                                                                         .n_slots = n_slots};
    breifast::plane_lot::detail::add_variance_moments_into(sum2, sum3, sum4, plane_usable, accumulators, 0, n_pixels);
    // added whatever the usable count, as spectron_variance does
    auto inv_var_sum_expected = start_inv_var_sum;
    auto model_excess_sum_expected = start_model_excess_sum;
    breifast::plane_lot::detail::add_into(inv_var, inv_var_sum_expected);
    breifast::plane_lot::detail::add_into(model_excess, model_excess_sum_expected);

    auto device_sum2_run = upload(start_sum2);
    auto device_sum3_run = upload(start_sum3);
    auto device_sum4_run = upload(start_sum4);
    auto device_counts_run = upload(start_counts);
    auto device_max2_run = upload(start_max2);
    auto device_max4_run = upload(start_max4);
    auto device_band_squares_run = upload(start_band_squares);
    auto device_inv_var_sum_run = upload(start_inv_var_sum);
    auto device_model_excess_sum_run = upload(start_model_excess_sum);
    const auto device_flags = upload(std::vector<bool>(flags.begin(), flags.end()));
    const breifast::gpu::GpuVarianceAccumulators device_accumulators{.sum2 = device_sum2_run.data(),
                                                                     .sum3 = device_sum3_run.data(),
                                                                     .sum4 = device_sum4_run.data(),
                                                                     .counts = device_counts_run.data(),
                                                                     .max2 = device_max2_run.data(),
                                                                     .max4 = device_max4_run.data(),
                                                                     .n_slots = n_slots,
                                                                     .band_squares = device_band_squares_run.data(),
                                                                     .n_usable = plane_usable,
                                                                     .inv_var = device_inv_var.data(),
                                                                     .model_excess = device_model_excess.data(),
                                                                     .inv_var_sum = device_inv_var_sum_run.data(),
                                                                     .model_excess_sum =
                                                                         device_model_excess_sum_run.data()};
    breifast::gpu::gpu_spectral_variance_moments(device_cube, device_flags, nullptr, nullptr, nullptr, n_pixels,
                                                 n_channels, nullptr, &device_accumulators, stream);
    CHECK(count_mismatches(download(device_sum2_run, stream), sum2_expected) == 0);
    CHECK(count_mismatches(download(device_sum3_run, stream), sum3_expected) == 0);
    CHECK(count_mismatches(download(device_sum4_run, stream), sum4_expected) == 0);
    CHECK(download(device_counts_run, stream) == counts_expected);
    CHECK(count_mismatches(download(device_max2_run, stream), max2_expected) == 0);
    CHECK(count_mismatches(download(device_max4_run, stream), max4_expected) == 0);
    CHECK(count_mismatches(download(device_band_squares_run, stream), band_squares_expected) == 0);
    CHECK(download(device_inv_var_sum_run, stream) == inv_var_sum_expected);
    CHECK(download(device_model_excess_sum_run, stream) == model_excess_sum_expected);
  }
}

TEST_CASE("gpu_label_stats gives the bounding boxes of the CPU's label_islands", "[gpu][spectron][boxes]")
{
  const Stream stream;
  constexpr std::size_t n_y = 57;
  constexpr std::size_t n_x = 71;
  constexpr std::size_t n_pixels = n_y * n_x;
  std::mt19937 generator(50);
  std::bernoulli_distribution in_mask(0.55);
  xt::xtensor<bool, 2> mask({n_y, n_x});
  for (auto &pixel : mask)
  {
    pixel = in_mask(generator);
  }
  const xt::xtensor<float, 2> ones = xt::ones<float>({n_y, n_x});
  const auto islands = breifast::islands::label_islands(mask, ones, ones);
  const std::size_t n_islands = islands.peak_per_label.size();
  REQUIRE(n_islands > 20);
  const std::span<const breifast::islands::IslandLabel> labels(islands.labels.data(), n_pixels);

  // one label more than the islands: a label with no pixel gets a box of zeros
  const std::size_t n_labels = n_islands + 1;
  const auto device_labels = upload(std::vector<breifast::gpu::IslandLabel>(labels.begin(), labels.end()));
  const auto device_ones = upload(std::vector<float>(n_pixels, 1.F));
  DeviceVector<float> device_value(n_labels);
  DeviceVector<float> device_local_noise(n_labels);
  DeviceVector<std::int64_t> device_peak_y(n_labels);
  DeviceVector<std::int64_t> device_peak_x(n_labels);
  DeviceVector<unsigned int> device_size(n_labels);
  DeviceVector<std::int32_t> device_y_begin(n_labels);
  DeviceVector<std::int32_t> device_y_end(n_labels);
  DeviceVector<std::int32_t> device_x_begin(n_labels);
  DeviceVector<std::int32_t> device_x_end(n_labels);
  breifast::gpu::IslandScratch scratch;
  scratch.ensure(n_labels);
  const breifast::gpu::IslandBoxes boxes{.y_begin = device_y_begin.data(),
                                         .y_end = device_y_end.data(),
                                         .x_begin = device_x_begin.data(),
                                         .x_end = device_x_end.data()};
  breifast::gpu::gpu_label_stats(device_labels, device_ones, device_ones, n_pixels, static_cast<std::int32_t>(n_x),
                                 static_cast<breifast::gpu::IslandLabel>(n_labels), device_value, device_local_noise,
                                 device_peak_y, device_peak_x, device_size, scratch, &boxes, stream);
  const auto y_begin = download(device_y_begin, stream);
  const auto y_end = download(device_y_end, stream);
  const auto x_begin = download(device_x_begin, stream);
  const auto x_end = download(device_x_end, stream);

  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < n_islands; ++i)
  {
    const auto &peak = islands.peak_per_label[i];
    const bool same =
        static_cast<std::size_t>(y_begin[i]) == peak.y_begin && static_cast<std::size_t>(y_end[i]) == peak.y_end &&
        static_cast<std::size_t>(x_begin[i]) == peak.x_begin && static_cast<std::size_t>(x_end[i]) == peak.x_end;
    mismatches += same ? 0 : 1;
  }
  CHECK(mismatches == 0);
  CHECK(y_begin[n_islands] == 0);
  CHECK(y_end[n_islands] == 0);
  CHECK(x_begin[n_islands] == 0);
  CHECK(x_end[n_islands] == 0);
  // the islands of the test are not all single pixels
  CHECK(std::any_of(islands.peak_per_label.begin(), islands.peak_per_label.end(),
                    [](const auto &peak) { return peak.y_end - peak.y_begin > 2 && peak.x_end - peak.x_begin > 2; }));
}

TEST_CASE("upload_run copies the run's groups and download_run gives the sums back", "[gpu][spectron][buffers]")
{
  constexpr std::int32_t n_y = 4;
  constexpr std::int32_t n_x = 5;
  constexpr std::int32_t n_bands = 3;
  constexpr std::size_t n_pixels = static_cast<std::size_t>(n_y) * n_x;
  constexpr std::ptrdiff_t padded_stride = static_cast<std::ptrdiff_t>(n_pixels) + 7;

  breifast::SpectronRun run;
  run.config.ny = n_y;
  run.config.nx = n_x;
  run.config.nfreq = n_bands;
  run.config.subtract_mean = false;
  run.config.dipole_source_x = {1.5, 2.5};
  run.config.dipole_source_y = {0.5, 3.5};
  run.config.dipole_source_flux = {10., 20.};

  // bands with a padded stride, a broadcast band, and 2D images
  std::vector<std::uint8_t> accept_mask(static_cast<std::size_t>(padded_stride) * n_bands, 7);
  for (std::int32_t b = 0; b < n_bands; ++b)
  {
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      accept_mask[b * padded_stride + i] = static_cast<std::uint8_t>((i + b) % 2);
    }
  }
  std::vector<float> snr_cutoff(n_pixels);
  std::vector<float> selfnoise_offset(n_pixels);
  for (std::size_t i = 0; i < n_pixels; ++i)
  {
    snr_cutoff[i] = 0.5F * static_cast<float>(i);
    selfnoise_offset[i] = 3.F - static_cast<float>(i);
  }
  const std::vector<float> mean_image(n_pixels * n_bands, 1.F);

  // each group has its own sums; both share the run's maxima
  constexpr std::int32_t n_slots = 2;
  run.spvar_max = breifast::HostVector<double>(n_pixels * n_slots, 5.);
  run.groups.resize(2);
  for (auto &group : run.groups)
  {
    group.inputs.accept_mask = {.data = accept_mask.data(), .band_stride = padded_stride};
    group.inputs.snr_cutoff = {.data = snr_cutoff.data(), .band_stride = 0};
    group.inputs.mean_image = {.data = mean_image.data(), .band_stride = static_cast<std::ptrdiff_t>(n_pixels)};
    group.inputs.selfnoise_offset = selfnoise_offset.data();
    group.inputs.accumulate = breifast::SpectronPlaneInputs::Accumulators{};
    group.inputs.accumulate->spvar_max = run.spvar_max.data();
    group.inputs.accumulate->nslots = n_slots;
  }
  run.groups[0].spvar_sum = breifast::HostVector<double>(n_pixels, 1.);
  run.groups[0].spvar_counts = breifast::HostVector<std::int64_t>(n_pixels, 4);
  run.groups[1].spvar_sum = breifast::HostVector<double>(n_pixels, 2.);

  const auto gpu_run = breifast::gpu::upload_run(run);
  const cudaStream_t stream = Stream::local_stream();

  REQUIRE(gpu_run->groups.size() == 2);
  const auto &group = gpu_run->groups[0];
  CHECK(group.accept_mask.band_stride == n_pixels);
  for (std::int32_t b = 0; b < n_bands; ++b)
  {
    const auto plane = download(group.accept_mask.plane(b), n_pixels, stream);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      mismatches += plane[i] == (accept_mask[b * padded_stride + i] != 0) ? 0 : 1;
    }
    CHECK(mismatches == 0);
  }
  CHECK(group.snr_cutoff.band_stride == 0);
  CHECK(group.snr_cutoff.plane(2) == group.snr_cutoff.plane(0));
  CHECK(download(group.snr_cutoff.plane(2), n_pixels, stream) == snr_cutoff);
  CHECK(group.mean_image.plane(0) == nullptr); // the config does not subtract it
  CHECK(group.flux_cutoff.plane(0) == nullptr);
  CHECK(download(group.selfnoise_offset, stream) == selfnoise_offset);
  CHECK(group.dde_noise.data() == nullptr);
  CHECK(download(gpu_run->dipole_source_flux, stream) == run.config.dipole_source_flux);

  CHECK(gpu_run->groups[0].spvar_max == gpu_run->spvar_max.data());
  CHECK(gpu_run->groups[1].spvar_max == gpu_run->spvar_max.data());
  CHECK(gpu_run->groups[0].spvar_sum.data() != gpu_run->groups[1].spvar_sum.data());
  CHECK(gpu_run->groups[1].spvar_counts.empty());
  CHECK(gpu_run->groups[0].spskew_sum.empty());
  CHECK(gpu_run->groups[0].n_slots == n_slots);
  CHECK(download(gpu_run->groups[1].spvar_sum, stream) == std::vector<double>(n_pixels, 2.));

  // what the planes would add, then given back to the run's buffers
  const std::vector<double> new_sum(n_pixels, 9.);
  const std::vector<std::int64_t> new_counts(n_pixels, 8);
  const std::vector<double> new_max(n_pixels * n_slots, 6.);
  CHECK_GPU(cudaMemcpyAsync(gpu_run->groups[0].spvar_sum.data(), new_sum.data(), n_pixels * sizeof(double),
                            cudaMemcpyHostToDevice, stream));
  CHECK_GPU(cudaMemcpyAsync(gpu_run->groups[0].spvar_counts.data(), new_counts.data(), n_pixels * sizeof(std::int64_t),
                            cudaMemcpyHostToDevice, stream));
  CHECK_GPU(cudaMemcpyAsync(gpu_run->spvar_max.data(), new_max.data(), n_pixels * n_slots * sizeof(double),
                            cudaMemcpyHostToDevice, stream));
  breifast::gpu::download_run(*gpu_run, run);
  CHECK(std::ranges::equal(run.groups[0].spvar_sum, new_sum));
  CHECK(std::ranges::equal(run.groups[0].spvar_counts, new_counts));
  CHECK(std::ranges::equal(run.spvar_max, new_max));
  CHECK(std::ranges::equal(run.groups[1].spvar_sum, std::vector<double>(n_pixels, 2.)));
}

TEST_CASE("GpuSpectronSlot grows the buffers a plane needs", "[gpu][spectron][buffers]")
{
  breifast::SpectronConfig config;
  config.ny = 6;
  config.nx = 7;
  config.nfreq = 3;
  config.boxsize = 3;
  constexpr std::size_t n_pixels = 42;

  breifast::gpu::GpuSpectronSlot slot;
  // construction allocates nothing: a slot is built on the caller's thread, outside its stream's scope
  CHECK(slot.accept_any.empty());
  CHECK(slot.image_any_nonzero.empty());
  CHECK(slot.workspace.label_count.empty());
  CHECK(slot.workspace.median_scratch.words.empty());
  CHECK(slot.result.min_sigma.empty());
  CHECK(slot.result.global_mad.empty());

  slot.ensure(config, false, true);
  CHECK(slot.accept_any.size() == 1);
  CHECK(slot.image_any_nonzero.size() == 1);
  CHECK(slot.workspace.label_count.size() == 1);
  CHECK(slot.workspace.median_scratch.words.size() == breifast::gpu::MedianScratch::histogram_bins + 6);
  CHECK(slot.result.min_sigma.size() == 1);
  CHECK(slot.result.max_sigma.size() == 1);
  CHECK(slot.result.median_noise.size() == 1);
  CHECK(slot.result.rms_floor.size() == 1);
  CHECK(slot.result.global_mad.size() == 1);
  CHECK(slot.cube.size() >= 3 * n_pixels);
  CHECK(slot.staging.size() == 3 * n_pixels);
  CHECK(slot.cube_u.empty());
  CHECK(slot.staging_u.empty());
  CHECK(slot.usable.size() >= 3);
  CHECK(slot.inv_var.size() >= n_pixels);
  CHECK(slot.band_squares.empty());
  CHECK(slot.accept_mask.size() >= n_pixels);
  CHECK(slot.workspace.labels.size() >= n_pixels);
  CHECK(slot.workspace.rms_map.size() >= n_pixels); // the default estimator is RMS

  // a P plane that keeps its moments
  slot.ensure(config, true, false);
  CHECK(slot.cube_u.size() >= 3 * n_pixels);
  CHECK(slot.staging_u.size() == 3 * n_pixels);
  CHECK(slot.sum4.size() >= n_pixels);
  CHECK(slot.band_squares.size() >= 3 * n_pixels);

  slot.islands.ensure(5);
  CHECK(slot.islands.kept.size() >= 5);
  CHECK(slot.islands.separation.size() >= 5);

  // the MAD estimator has no RMS map
  config.noise_estimator = breifast::SpectronConfig::NoiseEstimator::mad;
  breifast::gpu::GpuSpectronSlot mad_slot;
  mad_slot.ensure(config, false, true);
  CHECK(mad_slot.workspace.rms_map.empty());
  CHECK(mad_slot.workspace.rms_scratch.empty());
  CHECK(mad_slot.workspace.noise_map.size() >= n_pixels);
}
