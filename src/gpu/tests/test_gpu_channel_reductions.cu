#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "gpu_kernels.hpp"
#include "gpu_test_utils.hpp"

namespace mask_or_tests
{
using breifast::gpu::DeviceVector;
using breifast::gpu::gpu_mask_or;
using breifast::gpu::Stream;
using breifast::gpu::test::download;
using breifast::gpu::test::download_scalar;
using breifast::gpu::test::upload;
using Catch::Matchers::Equals;

namespace
{
struct Result
{
  bool any;
  std::string mask; ///< one '0' or '1' per pixel
};

/**
 * \brief Runs gpu_mask_or on channel-major masks given as one string of '0' and '1' per channel.
 *
 * `out_any` is pre-filled with a nonzero sentinel, so the call's own zeroing is exercised too.
 *
 * \param channels  one string of '0' and '1' per channel, all of the same length (the number of pixels)
 * \param band_start  first channel of the band
 * \param band_stop  one past the last channel of the band
 * \return the any flag and the OR of the band's channels as a string of '0' and '1'
 */
Result run_gpu_mask_or(const std::vector<std::string> &channels, int band_start, int band_stop)
{
  const size_t n_pixels = channels.front().size();
  const size_t n_channels = channels.size();

  std::vector<bool> host_mask(n_channels * n_pixels);
  for (size_t i_channel = 0; i_channel < n_channels; ++i_channel)
  {
    for (size_t i_pixel = 0; i_pixel < n_pixels; ++i_pixel)
    {
      host_mask[i_channel * n_pixels + i_pixel] = channels[i_channel][i_pixel] == '1';
    }
  }

  const auto device_mask = upload(host_mask);
  DeviceVector<bool> device_out(n_pixels);
  auto device_any = upload(std::vector<int>{-1}); // nonzero sentinel: the call must zero it itself

  const Stream stream;
  gpu_mask_or(device_mask, n_pixels, n_pixels, band_start, band_stop, device_out, device_any, nullptr, stream);
  const auto out = download(device_out, stream);
  const int any = download_scalar(device_any.data(), stream);

  std::string mask;
  mask.reserve(n_pixels);
  for (const bool value : out)
  {
    mask += value ? '1' : '0';
  }
  return {any != 0, mask};
}
} // namespace

TEST_CASE("gpu_mask_or matches a fixed 4x37 mask with a band that skips channel 0", "[gpu][mask_or]")
{
  // Same mask and expected output as the CPU or_accept_masks case (numpy seed 42, p(true) = 0.15):
  // np.any(mask[1:4], axis=0). 37 pixels is not a multiple of the 256-thread block.
  const std::vector<std::string> channels = {
      "0000100010000000010000000001000000001",
      "0000000000001010000001100000000100000",
      "1000000000110000000000011000000000100",
      "0000000000010100110000001000100000000",
  };
  const std::string expected = "1000000000111110110001111000100100100";

  const Result result = run_gpu_mask_or(channels, 1, 4);

  CHECK(result.any);
  CHECK_THAT(result.mask, Equals(expected));
}

TEST_CASE("gpu_mask_or ignores channels outside the band and zeroes a stale out_any", "[gpu][mask_or]")
{
  // The channels around the band [1, 3) are all true, and out_any starts nonzero (the harness pre-fills it with a
  // sentinel). Neither may leak into the result.
  const std::vector<std::string> channels = {
      "1111111111111111111",
      "0000000000000000000",
      "0000000000000000000",
      "1111111111111111111",
  };

  const Result result = run_gpu_mask_or(channels, 1, 3);

  CHECK(result.any == false);
  CHECK_THAT(result.mask, Equals("0000000000000000000"));
}

TEST_CASE("gpu_mask_or handles a single-channel band", "[gpu][mask_or]")
{
  // band [2, 3) is one channel: the result is exactly channel 2, and the true pixels of the other channels are ignored.
  const std::vector<std::string> channels = {
      "1111111111111111",
      "0000111100001111",
      "0010000000000100",
      "1111000000000000",
  };

  const Result result = run_gpu_mask_or(channels, 2, 3);

  CHECK(result.any);
  CHECK_THAT(result.mask, Equals("0010000000000100"));
}

TEST_CASE("gpu_mask_or covers the partial last block of a 1000-pixel plane", "[gpu][mask_or]")
{
  // 1000 pixels is 3 full 256-thread blocks plus a tail of 232. The only true pixels are in the last block, one of
  // them the very last pixel of the channel.
  constexpr size_t n_pixels = 1000;
  std::string channel0(n_pixels, '0');
  std::string channel1(n_pixels, '0');
  std::string channel2(n_pixels, '0');
  channel0[5] = '1';
  channel1[256] = '1';
  channel2[n_pixels - 1] = '1';

  std::string expected(n_pixels, '0');
  expected[5] = '1';
  expected[256] = '1';
  expected[n_pixels - 1] = '1';

  const Result result = run_gpu_mask_or({channel0, channel1, channel2}, 0, 3);

  CHECK(result.any);
  CHECK_THAT(result.mask, Equals(expected));
}

TEST_CASE("gpu_mask_or covers a plane that is an exact multiple of the block size", "[gpu][mask_or]")
{
  // 512 pixels is exactly 2 blocks, so there is no partial tail block. The true pixels sit in different channels.
  constexpr size_t n_pixels = 512;
  std::string channel0(n_pixels, '0');
  std::string channel1(n_pixels, '0');
  channel0[n_pixels - 1] = '1';
  channel1[256] = '1';

  std::string expected(n_pixels, '0');
  expected[256] = '1';
  expected[n_pixels - 1] = '1';

  const Result result = run_gpu_mask_or({channel0, channel1}, 0, 2);

  CHECK(result.any);
  CHECK_THAT(result.mask, Equals(expected));
}

TEST_CASE("gpu_mask_or covers a plane spanning many blocks", "[gpu][mask_or]")
{
  // 70001 pixels is 273 blocks plus a tail, so the atomic OR into out_any is fed by many blocks.
  constexpr size_t n_pixels = 70001;
  std::string channel0(n_pixels, '0');
  std::string channel1(n_pixels, '0');
  channel0[n_pixels - 1] = '1';
  channel1[0] = '1';

  std::string expected(n_pixels, '0');
  expected[0] = '1';
  expected[n_pixels - 1] = '1';

  const Result result = run_gpu_mask_or({channel0, channel1}, 0, 2);

  CHECK(result.any);
  CHECK_THAT(result.mask, Equals(expected));
}
} // namespace mask_or_tests

namespace spectral_variance_moments_tests
{
using breifast::gpu::gpu_spectral_variance_moments;
using breifast::gpu::Stream;
using breifast::gpu::test::download;
using breifast::gpu::test::upload;
using Catch::Matchers::Equals;
using Catch::Approx;

namespace
{
constexpr size_t n_pixels = 19;
constexpr size_t n_channels = 4;

/**
 * \brief Three channels generated by numpy, 19 pixels each.
 *
 * Generated with default_rng seed 42, standard normal, float32. The cube puts them in channels 0, 2 and 3; channel 1
 * is all NaN and flagged false, so reading it would poison every
 * sum. Same values as the CPU test_spectral_variance_moments case.
 */
const std::vector<float> channel0 = {
    0.304717094F, -1.03998411F, 0.750451207F, 0.940564692F, -1.95103514F, -1.30217946F, 0.1278404F,
    -0.316242605F, -0.016801158F, -0.853043914F, 0.879397988F, 0.777791917F, 0.066030696F, 1.12724125F,
    0.467509329F, -0.859292448F, 0.368750781F, -0.95888263F, 0.878450274F,
};
const std::vector<float> channel2 = {
    -0.824481189F, 0.650592804F, 0.743254185F, 0.54315424F, -0.665509701F, 0.232161328F, 0.116685808F,
    0.218688592F, 0.871428788F, 0.223595545F, 0.678913534F, 0.0675790682F, 0.289119393F, 0.63128823F,
    -1.45715582F, -0.319671214F, -0.470372647F, -0.638877869F, -0.275142252F,
};
const std::vector<float> channel3 = {
    1.49494135F, -0.865831137F, 0.968278348F, -1.68286979F, -0.334885031F, 0.16275306F, 0.586222351F,
    0.711226583F, 0.793347239F, -0.34872508F, -0.462351799F, 0.8579759F, -0.191304326F, -1.27568626F,
    -1.13328719F, -0.91945231F, 0.497160733F, 0.142425731F, 0.690485358F,
};

std::vector<float> make_cube()
{
  std::vector<float> cube(channel0);
  cube.insert(cube.end(), n_pixels, std::numeric_limits<float>::quiet_NaN());
  cube.insert(cube.end(), channel2.begin(), channel2.end());
  cube.insert(cube.end(), channel3.begin(), channel3.end());
  return cube;
}

const std::array<uint8_t, n_channels> channel_flags = {1, 0, 1, 1};

struct Sums
{
  std::vector<float> sum2;
  std::vector<float> sum3;
  std::vector<float> sum4;
};

/**
 * \brief Runs gpu_spectral_variance_moments on a channel-major cube with one flag per channel.
 *
 * The three device outputs start filled with `prefill`, like per-thread scratch holding an earlier plane.
 *
 * \param cube_values  channel-major cube
 * \param flags  one flag per channel, nonzero for the channels that are summed
 * \param n_plane_pixels  number of pixels per channel
 * \param n_plane_channels  number of channels of the cube
 * \param prefill  value the three device outputs start filled with
 * \return the sums of the second, third and fourth powers over the flagged channels
 */
Sums run_gpu_spectral_variance_moments(const std::vector<float> &cube_values, const std::vector<uint8_t> &flags,
                                       size_t n_plane_pixels, std::int32_t n_plane_channels, float prefill = 0.F)
{
  const auto device_cube = upload(cube_values);
  const auto device_flags = upload(std::vector<bool>(flags.begin(), flags.end()));
  auto device_sum2 = upload(std::vector<float>(n_plane_pixels, prefill));
  auto device_sum3 = upload(std::vector<float>(n_plane_pixels, prefill));
  auto device_sum4 = upload(std::vector<float>(n_plane_pixels, prefill));

  const Stream stream;
  gpu_spectral_variance_moments(device_cube, device_flags, device_sum2, device_sum3, device_sum4, n_plane_pixels,
                                n_plane_channels, nullptr, nullptr, stream);
  return {download(device_sum2, stream), download(device_sum3, stream), download(device_sum4, stream)};
}

/**
 * \brief A deterministic three-channel plane for the coverage cases.
 *
 * A hand-written expected array would be unwieldy there. Channels 0 and 2 hold IEEE-exact quarter-integer values in
 * [-3.5, 3.25]; channel 1 is all NaN and flagged false, so a
 * kernel that reads it before checking the flag poisons every sum at scale.
 *
 * \param n_plane_pixels  number of pixels per channel
 * \return the channel-major cube of three channels
 */
std::vector<float> make_pattern_cube(size_t n_plane_pixels)
{
  std::vector<float> values(3 * n_plane_pixels);
  for (size_t i_pixel = 0; i_pixel < n_plane_pixels; ++i_pixel)
  {
    values[0 * n_plane_pixels + i_pixel] = 0.25F * static_cast<float>(static_cast<int>((i_pixel * 13) % 29) - 14);
    values[1 * n_plane_pixels + i_pixel] = std::numeric_limits<float>::quiet_NaN();
    values[2 * n_plane_pixels + i_pixel] = 0.25F * static_cast<float>(static_cast<int>((i_pixel * 7) % 29) - 14);
  }
  return values;
}

const std::vector<uint8_t> pattern_flags = {1, 0, 1};

/**
 * \brief Reference computed on the host with the documented formula.
 *
 * Adds the flagged channels in channel order. Independent of the kernel.
 *
 * \param cube  channel-major cube
 * \param flags  one flag per channel, nonzero for the channels that are summed
 * \param n_plane_pixels  number of pixels per channel
 * \param n_plane_channels  number of channels of the cube
 * \return the sums of the second, third and fourth powers over the flagged channels
 */
Sums host_spectral_variance_moments(const std::vector<float> &cube, const std::vector<uint8_t> &flags,
                                    size_t n_plane_pixels, size_t n_plane_channels)
{
  Sums sums{std::vector<float>(n_plane_pixels, 0.F), std::vector<float>(n_plane_pixels, 0.F),
            std::vector<float>(n_plane_pixels, 0.F)};
  for (size_t i_channel = 0; i_channel < n_plane_channels; ++i_channel)
  {
    if (flags[i_channel] == 0)
    {
      continue;
    }
    for (size_t i_pixel = 0; i_pixel < n_plane_pixels; ++i_pixel)
    {
      const float value = cube[i_channel * n_plane_pixels + i_pixel];
      const float value2 = value * value;
      const float value3 = value2 * value;
      const float value4 = value3 * value;
      sums.sum2[i_pixel] += value2;
      sums.sum3[i_pixel] += value3;
      sums.sum4[i_pixel] += value4;
    }
  }
  return sums;
}

void check_sums_match_host(size_t n_plane_pixels)
{
  const std::vector<float> pattern = make_pattern_cube(n_plane_pixels);

  const auto expected = host_spectral_variance_moments(pattern, pattern_flags, n_plane_pixels, 3);
  const auto sums = run_gpu_spectral_variance_moments(pattern, pattern_flags, n_plane_pixels, 3);

  REQUIRE(sums.sum2.size() == n_plane_pixels);
  CHECK_THAT(sums.sum2, Catch::Matchers::Approx(expected.sum2).epsilon(1e-5).margin(1e-5));
  CHECK_THAT(sums.sum3, Catch::Matchers::Approx(expected.sum3).epsilon(1e-5).margin(1e-5));
  CHECK_THAT(sums.sum4, Catch::Matchers::Approx(expected.sum4).epsilon(1e-5).margin(1e-5));
}
} // namespace

TEST_CASE("gpu_spectral_variance_moments matches a seeded-random cube against a numpy reference and never reads a "
          "skipped channel",
          "[gpu][spectral_variance_moments]")
{
  // numpy in float64: sum over the flagged channels 0, 2 and 3 of cube^k for k = 2, 3, 4. Channel 1 is NaN.
  const std::vector<float> expected2 = {
      3.00747139F, 2.2545015F,   2.05316676F, 4.0117292F,  4.36158927F, 1.77605878F, 0.37361539F,
      0.653677338F, 1.38907025F, 0.899288068F, 1.44803359F, 1.34564984F, 0.124547421F, 3.29657312F,
      3.62620793F, 1.68596574F,  0.60439636F,  1.34790592F, 1.32414817F,
  };
  const std::vector<float> expected3 = {
      2.80880597F,   -1.49851742F, 1.7410523F,  -3.77365137F, -7.75900268F, -2.19124405F, 0.205137268F,
      0.338600655F,  1.16108056F,  -0.651975858F, 0.894165056F, 1.10241732F, 0.0174541636F, -0.392081616F,
      -4.44732822F,  -1.44445261F, 0.0689541457F, -1.13952871F, 0.986251574F,
  };
  const std::vector<float> expected4 = {
      5.46526076F, 1.91094084F, 1.501368F,   8.89017288F, 14.6984729F, 2.87890801F, 0.118552372F,
      0.268166474F, 0.972814576F, 0.546812176F, 0.856203844F, 0.90787433F, 0.00834566771F, 4.42178235F,
      6.20571555F, 1.2703415F,   0.128533946F, 1.01240924F, 0.828522773F,
  };

  const std::vector<uint8_t> flags(channel_flags.begin(), channel_flags.end());
  const auto sums = run_gpu_spectral_variance_moments(make_cube(), flags, n_pixels, n_channels);

  REQUIRE(sums.sum2.size() == n_pixels);
  CHECK_THAT(sums.sum2, Catch::Matchers::Approx(expected2).epsilon(1e-5).margin(1e-6));
  CHECK_THAT(sums.sum3, Catch::Matchers::Approx(expected3).epsilon(1e-5).margin(1e-6));
  CHECK_THAT(sums.sum4, Catch::Matchers::Approx(expected4).epsilon(1e-5).margin(1e-6));
}

TEST_CASE("gpu_spectral_variance_moments overwrites the stale values of the sums", "[gpu][spectral_variance_moments]")
{
  // The sums are per-thread scratch holding the previous plane: the result may not depend on them.
  const std::vector<uint8_t> flags(channel_flags.begin(), channel_flags.end());
  const std::vector<float> cube = make_cube();

  const auto from_zero = run_gpu_spectral_variance_moments(cube, flags, n_pixels, n_channels);
  for (const float prefill : {std::numeric_limits<float>::quiet_NaN(), 1.0e30F})
  {
    const auto sums = run_gpu_spectral_variance_moments(cube, flags, n_pixels, n_channels, prefill);
    CHECK_THAT(sums.sum2, Equals(from_zero.sum2));
    CHECK_THAT(sums.sum3, Equals(from_zero.sum3));
    CHECK_THAT(sums.sum4, Equals(from_zero.sum4));
  }
}

TEST_CASE("gpu_spectral_variance_moments leaves every sum at 0 when no channel is flagged",
          "[gpu][spectral_variance_moments]")
{
  const std::vector<uint8_t> none(n_channels, 0);

  const auto sums = run_gpu_spectral_variance_moments(make_cube(), none, n_pixels, n_channels, 1.0e30F);

  const std::vector<float> zeros(n_pixels, 0.F);
  CHECK_THAT(sums.sum2, Equals(zeros));
  CHECK_THAT(sums.sum3, Equals(zeros));
  CHECK_THAT(sums.sum4, Equals(zeros));
}

TEST_CASE("gpu_spectral_variance_moments covers the partial last block of a 1000-pixel plane",
          "[gpu][spectral_variance_moments]")
{
  // 1000 pixels is 3 full 256-thread blocks plus a tail of 232.
  check_sums_match_host(1000);
}

TEST_CASE("gpu_spectral_variance_moments covers a plane that is an exact multiple of the block size",
          "[gpu][spectral_variance_moments]")
{
  // 512 pixels is exactly 2 blocks, so there is no partial tail block.
  check_sums_match_host(512);
}

TEST_CASE("gpu_spectral_variance_moments covers a plane spanning many blocks", "[gpu][spectral_variance_moments]")
{
  // 70001 pixels is 273 blocks plus a tail.
  check_sums_match_host(70001);
}
} // namespace spectral_variance_moments_tests
