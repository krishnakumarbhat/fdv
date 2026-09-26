// filter/heuristics.hpp — Tier-0 path/name scoring and priority ordering used
// by the walker to schedule high-value directories first.
#pragma once

#include <string>
#include <vector>

namespace fdv {

// Tokenizes a query into lowercase word tokens (space/punct separated).
std::vector<std::string> tokenize_query(const std::string& query);

// Scores a path component (directory name or file name) against query tokens.
// Returns a value in [0, 1]; higher is a stronger heuristic match.
double score_name(const std::string& name, const std::vector<std::string>& tokens);

// Scores a full path against query tokens by aggregating component scores.
double score_path(const std::string& rel_path,
                  const std::vector<std::string>& tokens);

// Whether at least one query token appears verbatim in the path (case-folded).
bool has_token_hit(const std::string& path,
                   const std::vector<std::string>& tokens);

}  // namespace fdv