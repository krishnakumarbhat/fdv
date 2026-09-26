// walk.hpp — Parallel directory walker with a work-stealing thread pool,
// hierarchical ignore propagation, and Tier-0 heuristic scheduling.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "config.hpp"
#include "filter/exif.hpp"

namespace fdv {

// A file system entry surviving the filesystem-level filters.
struct Candidate {
  std::string path;       // absolute path
  std::string rel_path;   // path relative to the search root (for display)
  std::string name;       // basename
  std::string parent;     // parent directory path
  bool is_dir = false;
  bool is_symlink = false;
  bool is_hidden = false;
  uint64_t size = 0;
  std::int64_t mtime = 0;  // epoch seconds
  int depth = 0;           // depth relative to search root
  ImageInfo image;         // Tier-1 header inspection result (files only)
  double heuristic_score = 0.0;  // Tier-0 path/name score
};

// Result envelope with per-stage counters for --stats reporting.
struct WalkStats {
  std::atomic<uint64_t> dirs_scanned{0};
  std::atomic<uint64_t> entries_seen{0};
  std::atomic<uint64_t> files_emitted{0};
  std::atomic<uint64_t> dirs_pruned{0};      // pruned by ignore/depth
  std::atomic<uint64_t> files_pruned{0};     // pruned by size/time/ext filters
  std::atomic<uint64_t> hidden_pruned{0};
  std::atomic<uint64_t> image_header_reads{0};
  std::atomic<uint64_t> image_magic_rejected{0};
  std::atomic<uint64_t> image_too_small{0};
};

struct WalkOptions {
  const RuntimeConfig* cfg = nullptr;
  std::vector<std::string> query_tokens;  // Tier-0 scoring tokens
  WalkStats* stats = nullptr;
  std::function<void(Candidate&&)> on_file;   // sink for candidate files
  std::function<void(std::string&&)> on_dir;  // sink for candidate dirs
  bool semantic_mode = false;                  // enable Tier-0 ordering
  std::vector<std::string> initial_roots;      // absolute root paths
};

// Runs the parallel traversal. Blocks until every reachable directory is
// scanned. Calls on_file/on_dir from worker threads; sinks must be thread-safe.
void walk(const WalkOptions& opts);

}  // namespace fdv