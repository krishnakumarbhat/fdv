// sanitize.hpp — Prevents terminal escape-code / control-char injection when
// printing user-controlled file paths.
#pragma once

#include <string>

namespace fdv {

// Removes or escapes control characters and ANSI escape sequences from a path.
// Mirrors fd's sanitize() behavior: 0x1b sequences are dropped, other control
// chars are replaced with their caret notation.
std::string sanitize(const std::string& raw);

}  // namespace fdv