// model_manager.cpp — First-run model auto-download with terminal progress
// bar, storing artifacts in the fdv cache directory.
#include "inference/model_manager.hpp"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#ifdef FDV_HAVE_LIBCURL
#include <curl/curl.h>
#endif

namespace fs = std::filesystem;

namespace fdv {

namespace {

struct DownloadCtx {
  FILE* fp = nullptr;
  size_t total = 0;
  size_t done = 0;
};

#ifdef FDV_HAVE_LIBCURL
size_t write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
  auto* ctx = static_cast<DownloadCtx*>(userdata);
  return fwrite(ptr, size, nmemb, ctx->fp);
}
int progress_cb(void* userdata, curl_off_t dltotal, curl_off_t dlnow,
                curl_off_t, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
  auto* ctx = static_cast<DownloadCtx*>(userdata);
  if (dltotal > 0) {
    ctx->total = static_cast<size_t>(dltotal);
    ctx->done = static_cast<size_t>(dlnow);
    int pct = static_cast<int>(100 * dlnow / dltotal);
    std::fprintf(stderr, "\r  [%3d%%] %zu / %zu MB", pct,
                 ctx->done / (1024 * 1024), ctx->total / (1024 * 1024));
  } else {
    std::fprintf(stderr, "\r  [...] %zu MB downloaded",
                 static_cast<size_t>(dlnow) / (1024 * 1024));
  }
  std::fflush(stderr);
  return 0;
}
#endif

bool run_curl_binary(const std::string& url, const std::string& dest) {
  // Fallback path when libcurl is unavailable at build time.
  pid_t pid = fork();
  if (pid == 0) {
    execlp("curl", "curl", "-sL", "-o", dest.c_str(), url.c_str(),
           (char*)nullptr);
    execlp("wget", "wget", "-q", "-O", dest.c_str(), url.c_str(),
           (char*)nullptr);
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return false;
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool ensure_dir(const std::string& dir) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  return !ec;
}

bool file_exists(const std::string& p) { return fs::exists(p); }

bool has_int8_variant(ModelTier tier, const std::string& cache_dir) {
  const bool mobileclip = (tier == ModelTier::MobileClipS0);
  std::string dir = cache_dir + (mobileclip ? "/mobileclip-s0" : "/clip-vit-b32");
  return file_exists(dir + "/vision_model_int8.onnx") &&
         file_exists(dir + "/text_model_int8.onnx");
}

}  // namespace

std::string default_cache_dir() {
  if (const char* env = std::getenv("FDV_CACHE_DIR")) return env;
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "/tmp") + "/.cache/fdv";
}

bool download_with_progress(const std::string& url, const std::string& dest,
                            size_t expected_bytes) {
  std::fprintf(stderr, "fdv: downloading %s\n  -> %s\n", url.c_str(), dest.c_str());
  std::fflush(stderr);
#ifdef FDV_HAVE_LIBCURL
  CURL* curl = curl_easy_init();
  if (!curl) return run_curl_binary(url, dest);
  DownloadCtx ctx;
  FILE* fp = std::fopen((dest + ".part").c_str(), "wb");
  if (!fp) { curl_easy_cleanup(curl); return false; }
  ctx.fp = fp;
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
  curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress_cb);
  curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &ctx);
  curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 3600L);
  CURLcode rc = curl_easy_perform(curl);
  curl_easy_cleanup(curl);
  fclose(fp);
  if (rc != CURLE_OK) {
    std::remove((dest + ".part").c_str());
    std::fprintf(stderr, "\r  download failed: %s\n", curl_easy_strerror(rc));
    return false;
  }
#else
  if (!run_curl_binary(url, dest + ".part")) {
    std::remove((dest + ".part").c_str());
    return false;
  }
#endif
  std::fprintf(stderr, "\r  [100%%] done\n");
  std::rename((dest + ".part").c_str(), dest.c_str());
  if (expected_bytes > 0) {
    struct stat sb{};
    if (stat(dest.c_str(), &sb) == 0 &&
        static_cast<size_t>(sb.st_size) != expected_bytes) {
      std::fprintf(stderr, "fdv: size mismatch (got %zu, want %zu)\n",
                   static_cast<size_t>(sb.st_size), expected_bytes);
      return false;
    }
  }
  return true;
}

ModelSet ensure_model(ModelTier tier, const std::string& cache_dir,
                      const std::string& variant, bool device_cuda) {
  const bool mobileclip = (tier == ModelTier::MobileClipS0);
  std::string dir = cache_dir + (mobileclip ? "/mobileclip-s0" : "/clip-vit-b32");
  if (!ensure_dir(dir)) throw std::runtime_error("cannot create model dir " + dir);

  ModelSet ms;
  ms.dir = dir;
  auto& s = ms.spec;
  s.image_size = mobileclip ? 256 : 224;
  s.normalize = !mobileclip;
  if (!mobileclip) {
    s.mean[0] = 0.48145466f; s.mean[1] = 0.4578275f; s.mean[2] = 0.40821073f;
    s.std[0] = 0.26862954f; s.std[1] = 0.26130258f; s.std[2] = 0.27577711f;
  }
  s.embed_dim = 512;
  s.ctx_len = 77;

  // Precision variant: fp32 exports run on every EP; the *_int8 variants use
  // ConvInteger-style quantized kernels, which the ORT CPU execution provider
  // does not implement, so they require a CUDA-capable runtime.
  //
  // Selection precedence:
  //   1. explicit --model-var flag (fp32|int8) always wins;
  //   2. FDV_MODEL_INT8 env override (bench harness);
  //   3. auto-detect int8 files only when the runtime can host them
  //      (CUDA EP available at build time).
  const bool env_int8 = getenv("FDV_MODEL_INT8") != nullptr;
  const bool auto_mode = variant.empty() || variant == "auto";
  const bool int8 = auto_mode ? (env_int8 || (has_int8_variant(tier, cache_dir) && device_cuda))
                              : (variant == "int8");
  const std::string vision_name = int8 ? "vision_model_int8.onnx" : "vision_model.onnx";
  const std::string text_name = int8 ? "text_model_int8.onnx" : "text_model.onnx";
  const std::string tok_name = "tokenizer.json";
  s.vision_path = dir + "/" + vision_name;
  s.text_path = dir + "/" + text_name;
  s.tokenizer_path = dir + "/" + tok_name;

  const std::string base = mobileclip
      ? "https://huggingface.co/Xenova/mobileclip_s0/resolve/main"
      : "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main";

  // Expected sizes (bytes) to catch truncated downloads. Variant-aware:
// the quantized int8 exports are much smaller than their fp32 originals.
  const size_t want_vision = mobileclip ? (int8 ? 11846808 : 45543630)
                                        : 88648877;
  const size_t want_text = mobileclip ? (int8 ? 42799230 : 169807789)
                                      : 42799230;
  const size_t want_tok = mobileclip ? 2224081 : 2224119;

  if (!file_exists(s.vision_path) || !file_exists(s.text_path) || !file_exists(s.tokenizer_path)) {
    std::fprintf(stderr, "fdv: first run - downloading %s model weights.\n",
                 mobileclip ? "MobileCLIP-S0 (FP32)" : "CLIP ViT-B/32 (INT8)");
  }
  if (!file_exists(s.vision_path))
    if (!download_with_progress(base + "/onnx/" + vision_name, s.vision_path, want_vision))
      throw std::runtime_error("failed to download vision model");
  if (!file_exists(s.text_path))
    if (!download_with_progress(base + "/onnx/" + text_name, s.text_path, want_text))
      throw std::runtime_error("failed to download text model");
  if (!file_exists(s.tokenizer_path))
    if (!download_with_progress(base + "/" + tok_name, s.tokenizer_path, want_tok))
      throw std::runtime_error("failed to download tokenizer");
  return ms;
}

}  // namespace fdv