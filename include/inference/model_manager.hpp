// inference/model_manager.hpp — Automatic model/tokenizer downloader and
// cache manager. Downloads to FDV_CACHE_DIR (default ~/.cache/fdv) or the
// user-provided directory; files persist for incremental re-use.
#pragma once

#include <string>

#include "config.hpp"
#include "inference/engine.hpp"

namespace fdv {

struct ModelSet {
  ModelSpec spec;
  std::string dir;  // cache directory containing all artifacts
};

// Resolves the cache directory: $FDV_CACHE_DIR else $HOME/.cache/fdv.
std::string default_cache_dir();

// Ensures the requested model tier is present locally, downloading from
// Hugging Face with a terminal progress bar on first use.
// `variant` is the user's --model-var choice ("fp32"/"int8", or empty for
// auto); `device_cuda` reports whether the runtime can host int8 kernels.
// Throws std::runtime_error if download fails.
ModelSet ensure_model(ModelTier tier, const std::string& cache_dir,
                      const std::string& variant = "",
                      bool device_cuda = false);

// Downloads a single file with a progress bar. Returns true on success.
bool download_with_progress(const std::string& url, const std::string& dest,
                            size_t expected_bytes);

}  // namespace fdv