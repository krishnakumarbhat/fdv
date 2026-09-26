// filter/heuristics.cpp — Tier-0 name/path scoring for traversal scheduling.
#include "filter/heuristics.hpp"

#include <cctype>

namespace fdv {

std::vector<std::string> tokenize_query(const std::string& query) {
  std::vector<std::string> tokens;
  std::string cur;
  for (char c : query) {
    unsigned char u = static_cast<unsigned char>(c);
    if (std::isalnum(u)) cur.push_back(static_cast<char>(std::tolower(u)));
    else {
      if (!cur.empty()) { tokens.push_back(cur); cur.clear(); }
    }
  }
  if (!cur.empty()) tokens.push_back(cur);
  return tokens;
}

namespace {
std::string lowercase(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}
}  // namespace

double score_name(const std::string& name, const std::vector<std::string>& tokens) {
  if (tokens.empty()) return 0.0;
  std::string lname = lowercase(name);
  double best = 0.0;
  for (const auto& t : tokens) {
    if (lname == t) {
      best = std::max(best, 1.0);
    } else if (lname.find(t) != std::string::npos) {
      best = std::max(best, 0.8 * static_cast<double>(t.size()) / lname.size());
    } else {
      // Partial subsequence / camel-case bonus.
      size_t pos = 0, matched = 0;
      for (char c : t) {
        size_t p = lname.find(c, pos);
        if (p == std::string::npos) break;
        matched++;
        pos = p + 1;
      }
      if (matched == t.size() && t.size() >= 3) {
        best = std::max(best, 0.3 + 0.2 * static_cast<double>(t.size()) / lname.size());
      }
    }
  }
  return best;
}

double score_path(const std::string& rel_path, const std::vector<std::string>& tokens) {
  if (tokens.empty()) return 0.0;
  // Split path and score the most recent (closest to file) components more.
  double total = 0.0;
  size_t start = 0;
  double weight = 1.0;
  std::vector<std::string> comps;
  while (start <= rel_path.size()) {
    size_t slash = rel_path.find('/', start);
    if (slash == std::string::npos) {
      if (!rel_path.substr(start).empty()) comps.push_back(rel_path.substr(start));
      break;
    }
    if (slash > start) comps.push_back(rel_path.substr(start, slash - start));
    start = slash + 1;
  }
  for (int i = static_cast<int>(comps.size()) - 1; i >= 0; --i) {
    total += score_name(comps[static_cast<size_t>(i)], tokens) * weight;
    weight *= 0.6;
  }
  return total;
}

bool has_token_hit(const std::string& path, const std::vector<std::string>& tokens) {
  std::string lp = lowercase(path);
  for (const auto& t : tokens)
    if (lp.find(t) != std::string::npos) return true;
  return false;
}

}  // namespace fdv