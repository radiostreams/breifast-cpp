#include <stdexcept>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "common/check.hpp"

TEST_CASE("BREIFAST_CHECK does nothing when its condition holds", "[check]")
{
  CHECK_NOTHROW(BREIFAST_CHECK(1 + 1 == 2, "arithmetic works"));
}

TEST_CASE("BREIFAST_CHECK throws a logic_error naming the file, the message and the condition", "[check]")
{
  const int size = 3;
  try
  {
    BREIFAST_CHECK(size == 4, "the scratch holds one value per pixel");
    FAIL("BREIFAST_CHECK did not throw");
  }
  catch (const std::logic_error &error)
  {
    const std::string what = error.what();
    CHECK_THAT(what, Catch::Matchers::ContainsSubstring("test_check.cpp:"));
    CHECK_THAT(what, Catch::Matchers::EndsWith(": the scratch holds one value per pixel (size == 4 is false)"));
  }
}
