// output.hpp — Terminal rendering: LS_COLORS formatting, OSC-8 hyperlinks,
// streaming result printer and progress display.
#pragma once

#include <string>
#include <vector>

#include "config.hpp"

namespace fdv {

struct Candidate;  // fwd from walk.hpp

// Resolves the effective color policy from --color / NO_COLOR / TTY state.
ColorMode resolve_color_mode(const RuntimeConfig& cfg, bool stdout_is_tty);

// Parses LS_COLORS env var into a lookup for extension -> ANSI SGR code.
std::string ls_color_for(const std::string& path, bool is_dir, bool is_link,
                         bool is_exec);

// Renders one result line. Returns the sanitized, colorized, hyperlinked text
// (without trailing newline).
std::string render_line(const Candidate& c, const RuntimeConfig& cfg,
                        const std::string& cwd, const std::string& root);

// Streaming writer: prints result lines to stdout under a lock so parallel
// producers never interleave. Returns the number of lines printed.
void print_results(const std::vector<std::string>& lines, bool print0);

// Progress bar on stderr, updated in place with \r. Clears on finish.
void progress_update(size_t done, size_t total, const char* phase);
void progress_finish();

}  // namespace fdv