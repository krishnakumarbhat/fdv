// config.cpp — Defaults that depend on the kind of search.
#include "config.hpp"

namespace fdv {

void apply_result_limits(RuntimeConfig& cfg, bool semantic) {
  if (!semantic || cfg.threshold_set) return;
  if (!cfg.similar_image.empty()) {
    cfg.threshold = kSimilarThreshold;
  } else if (!cfg.max_results_set && !cfg.serve) {
    cfg.max_results = kTextMaxResults;
  }
}

}  // namespace fdv
