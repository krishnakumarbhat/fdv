// exec/runner.hpp — Parallel (-x) and batch (-X) external command execution.
#pragma once

#include <string>
#include <vector>

namespace fdv {

struct ExecResult {
  int status = 0;
  std::string command;
};

// Runs a template once per path using a worker pool (fd -x semantics).
// Returns per-command results.
std::vector<ExecResult> run_parallel(const std::string& template_str,
                                     const std::vector<std::string>& paths,
                                     size_t threads);

// Runs a template once with all paths as arguments (fd -X semantics).
ExecResult run_batch(const std::string& template_str,
                     const std::vector<std::string>& paths);

}  // namespace fdv