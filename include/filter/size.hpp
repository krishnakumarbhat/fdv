// filter/size.hpp — File size filter parsing (+10k, -5M, ==2M, 100..300k).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace fdv {

enum class SizeOp { Any, Min, Max, Exact, Range };

struct SizeFilter {
  SizeOp op = SizeOp::Any;
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool valid = false;
};

// Parses fd-style size syntax. Returns invalid filter for empty input.
SizeFilter parse_size_filter(const std::string& spec);

// Returns true if the given byte count passes the filter.
bool size_matches(const SizeFilter& f, uint64_t bytes);

}  // namespace fdv