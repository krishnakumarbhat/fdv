// ignore.hpp — Hierarchical .gitignore / .fdignore / .ignore matcher with git
// semantics (negation, dir-only rules, anchored patterns, ** globs).
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace fdv {

struct IgnoreRule {
  bool negated = false;
  bool dir_only = false;
  bool anchored = false;
  bool dir_match_children = false;  // trailing /** matches everything below
  std::vector<std::string> parts;   // glob components (no leading slash)
};

// A rule set assembled from one ignore file, relative to its directory.
struct IgnoreFile {
  std::string dir;  // absolute directory the file governs
  std::vector<IgnoreRule> rules;
};

// Stack of ignore files encountered on the traversal path (root-first order).
// Rules from files deeper in the tree take precedence over shallower ones.
class IgnoreStack {
 public:
  void push(const IgnoreFile& file);
  void pop(const std::string& dir);
  bool ignore(const std::string& abs_path, bool is_dir) const;
  bool is_ignored(const std::string& abs_path, bool is_dir) const;

 private:
  std::vector<IgnoreFile> stack_;
};

// Parses a gitignore-style file's contents into rules.
std::vector<IgnoreRule> parse_ignore_file(const std::string& contents);

// Loads an ignore file (returns nullopt if unreadable).
std::optional<IgnoreFile> load_ignore_file(const std::string& abs_dir,
                                           const std::string& filename);

// Glob match supporting * ? [...] ** with '/' semantics (git-style).
bool glob_match(const std::vector<std::string>& parts,
                const std::string& rel_path, bool* is_dir_match = nullptr);

// Whether a path should be treated as hidden (dotfile) for -H semantics.
bool is_hidden_name(const std::string& name);

}  // namespace fdv