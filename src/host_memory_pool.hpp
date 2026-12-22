#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <new>
#include <vector>

namespace breifast
{
/**
 * \brief Host blocks reused by exact size, so that one call's planes take no new allocation when the previous call had
 *        the same shapes.
 *
 * Blocks come from `allocate_block`, the heap by default; the GPU module replaces it with page-locked memory, which the
 * GPU copies from at full speed. Blocks are reused, and freed only when an allocation fails.
 *
 * Standard headers only: the GPU code that nvcc compiles includes it.
 */
class HostMemoryPool
{
public:
  /**
   * \brief Returns a block of at least `bytes` bytes, or nullptr on failure.
   *
   * \param bytes  minimum size of the block, in bytes
   * \return the block, or nullptr on failure
   */
  using AllocateBlock = void *(*)(std::size_t bytes);
  using FreeBlock = void (*)(void *block);

  static HostMemoryPool &instance()
  {
    static HostMemoryPool pool;
    return pool;
  }

  /**
   * \brief The default AllocateBlock: 64-byte aligned heap memory.
   *
   * \param bytes  size of the block, in bytes
   * \return the block, or nullptr when the allocation fails
   */
  static void *heap_block(const std::size_t bytes)
  {
    return ::operator new(bytes, std::align_val_t{64}, std::nothrow);
  }

  /**
   * \brief Sets the function that allocates the blocks the pool does not have yet, and the one that frees them.
   *
   * Call it before the pool's first take(): memory from the old allocate function would be freed with the new free
   * function.
   *
   * \param allocate_block  the new allocation function
   * \param free_block      the function that frees what `allocate_block` returns
   */
  void set_block_functions(AllocateBlock allocate_block, FreeBlock free_block)
  {
    const std::lock_guard lock{mutex_};
    allocate_block_ = allocate_block;
    free_block_ = free_block;
  }

  void *take(std::size_t bytes)
  {
    AllocateBlock allocate_block = nullptr;
    {
      const std::lock_guard lock{mutex_};
      if (auto &blocks = free_blocks_[bytes]; !blocks.empty())
      {
        void *const block = blocks.back();
        blocks.pop_back();
        return block;
      }
      allocate_block = allocate_block_;
    }
    void *block = allocate_block(std::max<std::size_t>(bytes, 1)); // outside the lock: pinning is slow
    if (block == nullptr)
    {
      free_cached();
      block = allocate_block(std::max<std::size_t>(bytes, 1));
    }
    if (block == nullptr)
    {
      throw std::bad_alloc{};
    }
    return block;
  }

  void give_back(void *const block, const std::size_t bytes)
  {
    const std::lock_guard lock{mutex_};
    free_blocks_[bytes].push_back(block);
  }

private:
  void free_cached()
  {
    const std::lock_guard lock{mutex_};
    for (const auto &[bytes, blocks] : free_blocks_)
    {
      for (void *const block : blocks)
      {
        free_block_(block);
      }
    }
    free_blocks_.clear();
  }

  std::mutex mutex_;
  AllocateBlock allocate_block_ = &heap_block;
  FreeBlock free_block_ = [](void *const block) { ::operator delete(block, std::align_val_t{64}); };
  std::map<std::size_t, std::vector<void *>> free_blocks_;
};

/**
 * \brief Standard allocator over HostMemoryPool.
 */
template <typename T> struct HostAllocator
{
  using value_type = T;

  HostAllocator() = default;
  template <typename U> HostAllocator(const HostAllocator<U> &) noexcept
  {
  }

  T *allocate(const std::size_t n)
  {
    return static_cast<T *>(HostMemoryPool::instance().take(n * sizeof(T)));
  }
  void deallocate(T *const pointer, const std::size_t n)
  {
    HostMemoryPool::instance().give_back(pointer, n * sizeof(T));
  }

  friend bool operator==(const HostAllocator &, const HostAllocator &) noexcept
  {
    return true;
  }
};
} // namespace breifast
