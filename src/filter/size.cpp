// filter/size.cpp — fd-compatible size filter parsing.
#include "filter/size.hpp"

#include <cctype>
#include <cstdlib>

namespace fdv {

namespace {
// Multipliers: b, k, m, g, t (KiB base like fd/GNU).
uint64_t multiplier(char c) {
  switch (std::tolower(c)) {
    case 'k': return 1024ULL;
    case 'm': return 1024ULL * 1024;
    case 'g': return 1024ULL * 1024 * 1024;
    case 't': return 1024ULL * 1024 * 1024 * 1024;
    default: return 1;
  }
}
}  // namespace

SizeFilter parse_size_filter(const std::string& spec) {
  SizeFilter f;
  if (spec.empty()) return f;
  bool range = false;
  if (spec.find("..") != std::string::npos) range = true;
  if (range) {
    f.op = SizeOp::Range;
    size_t dot = spec.find("..");
    std::string lo = spec.substr(0, dot);
    std::string hi = spec.substr(dot + 2);
    if (lo.empty()) { f.op = SizeOp::Max; }
    else if (hi.empty()) { f.op = SizeOp::Min; }
    else {
      f.lo = std::strtoull(lo.c_str(), nullptr, 10);
      f.hi = std::strtoull(hi.c_str(), nullptr, 10);
    }
    if (lo.empty()) { f.hi = std::strtoull(hi.c_str(), nullptr, 10); }
    if (hi.empty()) { f.lo = std::strtoull(lo.c_str(), nullptr, 10); }
    if (f.op == SizeOp::Max && f.hi == 0) f.hi = std::strtoull(hi.c_str(), nullptr, 10);
    if (f.op == SizeOp::Min && f.lo == 0) f.lo = std::strtoull(lo.c_str(), nullptr, 10);
    f.valid = true;
    return f;
  }
  char op = spec[0];
  size_t start = 0;
  if (op == '+' || op == '-' || op == '=') {
    if (op == '+') f.op = SizeOp::Min;
    else if (op == '-') f.op = SizeOp::Max;
    else f.op = SizeOp::Exact;
    start = 1;
    if (spec.size() > 1 && spec[1] == '=') { f.op = SizeOp::Exact; start = 2; }
  } else {
    f.op = SizeOp::Exact;  // bare number == exact
  }
  std::string num;
  size_t j = start;
  while (j < spec.size() && (std::isdigit(static_cast<unsigned char>(spec[j])))) {
    num.push_back(spec[j++]);
  }
  if (num.empty()) return f;
  uint64_t base = std::strtoull(num.c_str(), nullptr, 10);
  char unit = j < spec.size() ? spec[j] : 'b';
  uint64_t bytes = base * multiplier(unit);
  f.lo = bytes;
  f.hi = bytes;
  f.valid = true;
  return f;
}

bool size_matches(const SizeFilter& f, uint64_t bytes) {
  if (!f.valid) return true;
  switch (f.op) {
    case SizeOp::Any: return true;
    case SizeOp::Min: return bytes >= f.lo;
    case SizeOp::Max: return bytes <= f.hi;
    case SizeOp::Exact: return bytes == f.lo;
    case SizeOp::Range: return bytes >= f.lo && bytes <= f.hi;
  }
  return true;
}

}  // namespace fdv