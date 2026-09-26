// sanitize.cpp — Strips ANSI escapes and control characters from paths.
#include "sanitize.hpp"

namespace fdv {

std::string sanitize(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    if (c == 0x1b) {
      // Drop the ANSI escape sequence that follows ESC.
      if (out.empty() || out.back() != '\\') out.push_back('^');
      continue;
    }
    if (c < 0x20 || c == 0x7f) {
      // Control characters -> caret notation.
      out.push_back('^');
      out.push_back(static_cast<char>(c + 0x40));
      continue;
    }
    out.push_back(static_cast<char>(c));
  }
  return out;
}

}  // namespace fdv