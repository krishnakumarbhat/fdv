// config.hpp — Runtime configuration container mirroring fd(1) semantics plus
// fdv vision extensions. Central struct passed through the whole pipeline.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace fdv {

// Hardware execution backend selected at runtime.
enum class Device { Auto, Cpu, Cuda, TensorRt };

// Vision model tier.
enum class ModelTier { MobileClipS0, ClipVitB32 };

// Result/entry type filter (mirrors fd -t).
enum class FileType { Any, File, Dir, Symlink, Image };

// Color output policy.
enum class ColorMode { Auto, Always, Never };

// ls/plain output style.
enum class OutputFormat { Plain, WithIcons, Long };

struct RuntimeConfig {
  // --- fd(1) core ---------------------------------------------------------
  std::string pattern;                    // search pattern / semantic query
  std::vector<std::string> search_paths;  // roots to traverse
  std::vector<std::string> extensions;    // -e / --ext
  std::vector<std::string> globs;         // -g / --glob
  std::vector<std::string> excludes;      // -E / --exclude (glob-style)
  std::vector<FileType> types;            // -t / --type
  std::vector<std::string> raw_types;     // raw -t tokens (positional rescue)
  std::vector<std::string> exec_templates; // -x / --exec
  std::string exec_batch;                 // -X / --exec-batch
  bool hidden = false;                    // -H include hidden
  bool no_ignore = false;                 // -I / -u
  bool no_ignore_vcs = false;             // --no-ignore-vcs
  bool no_ignore_parent = false;          // --no-ignore-parent
  bool case_sensitive = false;            // -s
  bool ignore_case = false;               // -i
  bool follow_links = false;              // -L
  bool print0 = false;                    // -0
  bool list_details = false;              // -l
  int max_depth = -1;                     // -d
  int min_depth = -1;                     // --min-depth
  bool exact_depth = false;               // --exact-depth
  std::string size_filter;                // -S  (+10k, -5M)
  std::string changed_within;             // --changed-within
  std::string changed_before;             // --changed-before
  std::string after;                      // --after
  std::string before;                     // --before
  int max_results = 0;                    // --max-results (0 = unlimited)
  bool max_results_set = false;           // --max-results was given
  bool quiet = false;                     // -q
  std::string color_when;                 // --color auto/always/never
  std::string format;                     // --format template
  bool strip_cwd_prefix = false;          // --strip-cwd-prefix
  bool full_path = false;                 // --full-path
  std::string path_separator;             // --path-separator
  std::string base_directory;             // --base-directory
  std::vector<std::string> extra_ignore_files; // --ignore-file

  // --- fdv vision extensions ----------------------------------------------
  bool vision = false;                    // force semantic search mode
  std::string similar_image;              // --similar <path> reverse search
  double threshold = 0.0;                 // --threshold cosine cutoff (0 = off)
  bool threshold_set = false;             // --threshold was given
  std::string device_str;                 // --device auto|cpu|cuda|trt
  std::string model_str;                  // --model mobileclip|clip
  std::string model_var;                  // --model-var fp32|int8
  bool show_stats = false;                // --stats timing report
  int vision_batch = 8;                   // --batch images per infer call
  size_t threads = 0;                     // --threads (0 = hw_concurrency)
  bool serve = false;                     // --serve persistent query loop (stdin)
};

constexpr double kSimilarThreshold = 0.85;  // --similar without --threshold
constexpr int kTextMaxResults = 20;         // text query without any limit

// Purpose: fill in --threshold and --max-results where the user gave neither.
//          A text query is only ranked: its scores are low even for a perfect
//          match and no fixed cutoff fits every collection.
// Inputs:  the parsed options; `semantic` is false for a plain file listing.
// Outputs: `cfg`, changed in place.
void apply_result_limits(RuntimeConfig& cfg, bool semantic);

}  // namespace fdv