// walk.cpp — Parallel directory traversal with a work-stealing thread pool.
#include "ignore.hpp"

#include <fstream>
#include <sstream>

namespace fdv {

namespace {

// Splits a pattern like "a/**/b" into components.
std::vector<std::string> split_glob(const std::string& pat) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= pat.size()) {
    size_t slash = pat.find('/', start);
    if (slash == std::string::npos) {
      parts.push_back(pat.substr(start));
      break;
    }
    parts.push_back(pat.substr(start, slash - start));
    start = slash + 1;
  }
  if (parts.size() == 1 && parts[0].empty()) parts.clear();  // trailing slash
  return parts;
}

// Two-pointer wildcard match of a single glob component against one path
// segment. Supports `*` (any run), `?` (single char), and `[abc]`/`[a-z]`
// classes with `!`/`^` negation.
bool wild_match(const std::string& part, const std::string& s) {
  size_t pi = 0, si = 0;
  size_t star_pi = std::string::npos, star_si = 0;
  while (si < s.size()) {
    if (pi < part.size() && part[pi] == '?') { pi++; si++; }
    else if (pi < part.size() && part[pi] == '[') {
      size_t close = part.find(']', pi + 1);
      if (close == std::string::npos) { if (s[si] != '[') return false; pi++; si++; }
      else {
        char c = s[si];
        bool neg = part[pi + 1] == '!' || part[pi + 1] == '^';
        size_t k = pi + 1 + (neg ? 1 : 0);
        bool hit = false;
        while (k < close) {
          if (k + 2 < close && part[k + 1] == '-') {
            if (c >= part[k] && c <= part[k + 2]) hit = true;
            k += 3;
          } else {
            if (c == part[k]) hit = true;
            k++;
          }
        }
        if (hit == neg) return false;
        pi = close + 1;
        si++;
      }
    }
    else if (pi < part.size() && part[pi] == '*') { star_pi = pi++; star_si = si; }
    else if (pi < part.size() && part[pi] == s[si]) { pi++; si++; }
    else if (star_pi != std::string::npos) { pi = star_pi + 1; si = ++star_si; }
    else return false;
  }
  while (pi < part.size() && part[pi] == '*') pi++;
  return pi == part.size();
}

// Recursive glob matcher over components. `**` matches zero or more dirs.
bool match_rec(size_t pi, const std::vector<std::string>& parts,
               size_t si, const std::vector<std::string>& segs) {
  if (pi == parts.size()) return si == segs.size();
  const std::string& part = parts[pi];
  if (part == "**") {
    for (size_t k = si; k <= segs.size(); ++k)
      if (match_rec(pi + 1, parts, k, segs)) return true;
    return false;
  }
  if (si >= segs.size()) return false;
  if (!wild_match(part, segs[si])) return false;
  return match_rec(pi + 1, parts, si + 1, segs);
}

}  // namespace

bool glob_match(const std::vector<std::string>& parts, const std::string& rel_path,
                bool* is_dir_match) {
  std::vector<std::string> segs;
  size_t start = 0;
  while (start <= rel_path.size()) {
    size_t slash = rel_path.find('/', start);
    if (slash == std::string::npos) {
      segs.push_back(rel_path.substr(start));
      break;
    }
    segs.push_back(rel_path.substr(start, slash - start));
    start = slash + 1;
  }
  if (is_dir_match) {
    *is_dir_match = false;
    // If pattern ends with "/**", it also matches the parent dir itself.
    if (parts.size() >= 2 && parts.back() == "**") *is_dir_match = true;
  }
  bool ok = match_rec(0, parts, 0, segs);
  // git: "dir/" (dir_only) matches dir and children; "dir/**" matches children.
  if (!ok && parts.back() == "**") {
    std::vector<std::string> base(parts.begin(), parts.end() - 1);
    ok = match_rec(0, base, 0, segs);
    if (ok && is_dir_match) *is_dir_match = true;
  }
  return ok;
}

std::vector<IgnoreRule> parse_ignore_file(const std::string& contents) {
  std::vector<IgnoreRule> rules;
  std::istringstream in(contents);
  std::string line;
  while (std::getline(in, line)) {
    // Strip CR and trailing whitespace (git does not strip trailing ws except
    // with `\` continuation, which we do not support).
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    // Comments and escaped '#'.
    if (line[0] == '#' && !(line.size() > 1 && line[1] == '#')) continue;
    if (line.size() > 1 && line[0] == '\\') line.erase(0, 1);
    if (line.empty()) continue;
    // Whitespace-only lines ignored.
    bool all_ws = true;
    for (char c : line)
      if (c != ' ' && c != '\t') { all_ws = false; break; }
    if (all_ws) continue;

    IgnoreRule rule;
    size_t idx = 0;
    if (line[idx] == '!') { rule.negated = true; idx++; }
    if (idx < line.size() && line[idx] == '/') { rule.anchored = true; idx++; }
    size_t end = line.size();
    while (end > idx && (line[end - 1] == ' ' || line[end - 1] == '\t')) end--;
    if (end > idx && line[end - 1] == '/') { rule.dir_only = true; end--; }
    std::string body = line.substr(idx, end - idx);
    if (body.empty()) continue;
    // Unescape trailing space if escaped by backslash.
    if (body.size() >= 2 && body[body.size() - 2] == '\\' && body[body.size() - 1] == ' ') {
      body.pop_back();
      body.back() = ' ';
    }
    // Trailing "/**" implies dir-only semantics in git.
    rule.dir_match_children = body.size() >= 3 && body.substr(body.size() - 3) == "/**";
    rule.parts = split_glob(body);
    rules.push_back(std::move(rule));
  }
  return rules;
}

std::optional<IgnoreFile> load_ignore_file(const std::string& abs_dir,
                                           const std::string& filename) {
  std::ifstream f(abs_dir + "/" + filename);
  if (!f) return std::nullopt;
  std::ostringstream ss;
  ss << f.rdbuf();
  IgnoreFile file{abs_dir, parse_ignore_file(ss.str())};
  if (file.rules.empty()) return std::nullopt;
  return file;
}

void IgnoreStack::push(const IgnoreFile& file) { stack_.push_back(file); }

void IgnoreStack::pop(const std::string& dir) {
  while (!stack_.empty() && stack_.back().dir == dir) stack_.pop_back();
}

bool IgnoreStack::ignore(const std::string& abs_path, bool is_dir) const {
  // Later (deeper) rules override earlier ones; find the last match.
  std::optional<bool> verdict;
  for (const auto& file : stack_) {
    if (abs_path.size() <= file.dir.size() + 1) continue;
    std::string rel = abs_path.substr(file.dir.size() + 1);
    for (const auto& rule : file.rules) {
      if (rule.dir_only && !is_dir && !rule.dir_match_children) continue;
      if (rule.anchored) {
        if (glob_match(rule.parts, rel, nullptr)) verdict = !rule.negated;
      } else {
        // Unanchored rules match at any depth.
        size_t pos = 0;
        while (true) {
          bool dm = false;
          if (glob_match(rule.parts, rel.substr(pos), &dm)) {
            if (!rule.dir_only || dm || is_dir) verdict = !rule.negated;
            break;
          }
          size_t slash = rel.find('/', pos);
          if (slash == std::string::npos) break;
          pos = slash + 1;
        }
      }
    }
  }
  return verdict.value_or(false);
}

bool IgnoreStack::is_ignored(const std::string& abs_path, bool is_dir) const {
  return ignore(abs_path, is_dir);
}

bool is_hidden_name(const std::string& name) {
  return name.size() > 1 && name[0] == '.';
}

}  // namespace fdv