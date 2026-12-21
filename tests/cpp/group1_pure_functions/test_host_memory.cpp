#include <cstddef>
#include <new>

#include <catch2/catch_test_macros.hpp>

#include "host_memory.hpp"

using breifast::HostCube;
using breifast::HostMemoryPool;

// The pool is process-wide: each case uses sizes of its own, so that blocks left by another case do not interfere.

namespace
{
void free_heap_block(void *const block)
{
  ::operator delete(block, std::align_val_t{64});
}
} // namespace

TEST_CASE("HostMemoryPool hands a given-back block to the next request of the same size", "[host_memory]")
{
  auto &pool = HostMemoryPool::instance();
  void *const block = pool.take(1001);
  pool.give_back(block, 1001);
  CHECK(pool.take(1001) == block);
  void *const other = pool.take(1002);
  CHECK(other != block);
  pool.give_back(block, 1001);
  pool.give_back(other, 1002);
}

TEST_CASE("HostMemoryPool throws bad_alloc when its allocate function fails", "[host_memory]")
{
  auto &pool = HostMemoryPool::instance();
  pool.set_block_functions([](std::size_t) -> void * { return nullptr; }, &free_heap_block);
  CHECK_THROWS_AS(pool.take(1003), std::bad_alloc);
  pool.set_block_functions(&HostMemoryPool::heap_block, &free_heap_block);
  void *const block = pool.take(1003);
  CHECK(block != nullptr);
  pool.give_back(block, 1003);
}

TEST_CASE("HostMemoryPool frees its cached blocks and tries again when an allocation fails", "[host_memory]")
{
  // the block functions are plain function pointers: they count in statics
  static int failures = 0;
  static int allocations = 0;
  static int frees = 0;
  auto &pool = HostMemoryPool::instance();
  pool.give_back(pool.take(1004), 1004);

  failures = 1;
  pool.set_block_functions(
      [](const std::size_t bytes) -> void *
      {
        if (failures > 0)
        {
          --failures;
          return nullptr;
        }
        ++allocations;
        return HostMemoryPool::heap_block(bytes);
      },
      [](void *const block)
      {
        ++frees;
        free_heap_block(block);
      });
  void *const block = pool.take(1005);
  CHECK(block != nullptr);
  CHECK(failures == 0);
  CHECK(frees >= 1); // the 1004 block, and what the other cases left in the pool
  CHECK(allocations == 1);

  // the 1004 block was freed: taking that size allocates
  void *const again = pool.take(1004);
  CHECK(allocations == 2);
  pool.give_back(block, 1005);
  pool.give_back(again, 1004);
  pool.set_block_functions(&HostMemoryPool::heap_block, &free_heap_block);
}

TEST_CASE("A HostCube reuses the memory of a destroyed cube of the same shape", "[host_memory]")
{
  const float *first_data = nullptr;
  {
    HostCube cube = HostCube::from_shape({3, 5, 7});
    cube.fill(1.F);
    first_data = cube.data();
  }
  HostCube cube = HostCube::from_shape({3, 5, 7});
  CHECK(cube.data() == first_data);
}
