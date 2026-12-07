#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace breifast::gpu
{
/**
 * \brief Order-preserving key of a float: `key(a) < key(b)` iff `a < b`.
 *
 * -0 sorts just below +0, NaN beyond +-inf. Twin of SignedKey in src/cpu/order_statistics.cpp.
 *
 * \param value  the float to turn into a key
 * \return the key of `value`
 */
__host__ __device__ inline uint32_t signed_key(float value)
{
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000U);
}

/**
 * \brief Inverse of signed_key().
 *
 * \param key  a key made by signed_key()
 * \return the float whose key is `key`
 */
__host__ __device__ inline float signed_value(uint32_t key)
{
  const uint32_t bits = key ^ ((key & 0x80000000U) ? 0x80000000U : 0xFFFFFFFFU);
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

/**
 * \brief Key of `|value|`.
 *
 * The bits of a non-negative float already sort like its value. Twin of AbsKey.
 *
 * \param value  the float whose absolute value is keyed
 * \return the key of `|value|`
 */
__host__ __device__ inline uint32_t abs_key(float value)
{
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits & 0x7FFFFFFFU;
}

/**
 * \brief Inverse of abs_key().
 *
 * \param key  a key made by abs_key()
 * \return the absolute value whose key is `key`
 */
__host__ __device__ inline float abs_value(uint32_t key)
{
  float value;
  memcpy(&value, &key, sizeof(value));
  return value;
}

/**
 * \brief Bins of one radix-select digit: keys are selected one byte at a time, most significant first.
 */
inline constexpr uint32_t radix_bins = 256;

/**
 * \brief One digit of a radix select: finds the bin that holds rank `rank`.
 *
 * Advances `below` past the bins before it, and extends `prefix` and `coverage` with it.
 *
 * \param histogram  counts of the current digit (at `shift`) of the keys that match `prefix` on `coverage`
 * \param rank       rank of the key to select
 * \param shift      bit position of the current digit
 * \param below      [in,out] count of the keys ordered before `prefix`; advanced past the bins before the found one
 * \param prefix     [in,out] digits of the selected key found so far; extended with the found bin
 * \param coverage   [in,out] bits of `prefix` that are known; extended with the current digit
 */
__device__ inline void select_radix_digit(const uint32_t *histogram, const size_t rank, const std::int32_t shift,
                                          uint32_t &below, uint32_t &prefix, uint32_t &coverage)
{
  size_t cumulative = below;
  uint32_t bin = 0;
  for (; bin < radix_bins; ++bin)
  {
    if (cumulative + histogram[bin] > rank)
    {
      break;
    }
    cumulative += histogram[bin];
  }
  below = static_cast<uint32_t>(cumulative);
  prefix |= bin << shift;
  coverage |= 0xFFU << shift;
}

/**
 * \brief Median of `n` keys, from the key of rank n / 2 and the count of keys strictly smaller than it.
 *
 * Odd n: hi_key's value. Even n: averaged with rank n / 2 - 1, which is hi_key again when it repeats below rank n / 2
 * (below < n / 2), else `lower_max`, the largest key smaller than hi_key.
 *
 * \param n          number of keys
 * \param below      count of keys strictly smaller than `hi_key`
 * \param hi_key     key of rank n / 2
 * \param lower_max  largest key smaller than `hi_key`
 * \param abs_mode   whether the keys are abs_key()s (else signed_key()s)
 * \return the median, as a float
 */
__device__ inline float median_of_keys(const size_t n, const uint32_t below, const uint32_t hi_key,
                                       const uint32_t lower_max, const bool abs_mode)
{
  const auto value = [abs_mode](const uint32_t key) { return abs_mode ? abs_value(key) : signed_value(key); };
  const float hi = value(hi_key);
  if (n % 2 == 1)
  {
    return hi;
  }
  const uint32_t lo_key = n / 2 > below ? hi_key : lower_max;
  return (value(lo_key) + hi) / 2.F;
}
} // namespace breifast::gpu
