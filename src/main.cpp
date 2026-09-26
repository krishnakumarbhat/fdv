// main.cpp — fdv entrypoint: CLI parsing, signal handling, cascaded search
// pipeline (Tier 0 path heuristics -> Tier 1 EXIF -> Tier 2 vector cache ->
// Tier 3 quantized neural inference), rendering and exec handoff.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <atomic>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <CLI/CLI.hpp>

#include "cli.hpp"
#include "config.hpp"
#include "db/vector_store.hpp"
#include "exec/command.hpp"
#include "exec/runner.hpp"
#include "filter/heuristics.hpp"
#include "hardware.hpp"
#include "inference/engine.hpp"
#include "inference/model_manager.hpp"
#include "inference/preprocessor.hpp"
#include "inference/tokenizer.hpp"
#include "output.hpp"
#include "sanitize.hpp"
#include "walk.hpp"

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_interrupted{false};
void handle_sigint(int) { g_interrupted = true; }

using fdv::Candidate;

// Thread-safe sink collecting walk results.
struct Collector {
  std::mutex mu;
  std::vector<Candidate> items;
  std::vector<std::string> dirs;
  void file(Candidate&& c) {
    std::lock_guard<std::mutex> lk(mu);
    items.push_back(std::move(c));
  }
};

struct Timing {
  double walk_ms = 0, tier1_ms = 0, tier2_ms = 0, tier3_ms = 0, score_ms = 0;
};

double now_ms() {
  struct timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// Tier-1: reject tiny (icon/thumbnail) images and non-image files in semantic
// mode using the already-inspected header metadata (zero extra I/O).
bool tier1_accept(const Candidate& c, bool semantic) {
  if (!semantic) return true;
  if (c.image.kind == fdv::ImageKind::NotImage) return false;
  if (c.image.width >= 400 && c.image.height >= 400) return true;
  // Unknown dimensions (e.g. truncated header) -> keep; inference will drop.
  if (c.image.width == 0 || c.image.height == 0) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace fdv;
  std::signal(SIGINT, handle_sigint);
  std::signal(SIGTERM, handle_sigint);

  RuntimeConfig cfg;
  try {
    cfg = parse_cli(argc, argv);
  } catch (const CLI::ParseError& e) {
    return CLI::App(argv[0]).exit(e);
  }

  // CLI11 multi-value options greedily consume following tokens, so
  // "fdv -e jpg . dir" lands "." and "dir" inside --ext. Rescue trailing
  // tokens that exist on the filesystem back into the path list (patterns,
  // globs and type letters never exist as paths, so this is unambiguous for
  // realistic fd-style invocations).
  auto rescue_trailing = [&](std::vector<std::string>& v) {
    while (!v.empty()) {
      std::error_code ec;
      if (!fs::exists(v.back(), ec)) break;
      cfg.search_paths.insert(cfg.search_paths.begin(), v.back());
      v.pop_back();
    }
  };
  rescue_trailing(cfg.exec_templates);
  rescue_trailing(cfg.extra_ignore_files);
  rescue_trailing(cfg.excludes);
  rescue_trailing(cfg.globs);
  rescue_trailing(cfg.extensions);
  rescue_trailing(cfg.raw_types);

  // CLI11 feeds ALL positional args to the trailing variadic "path" option,
  // starving the optional "pattern". Recover fd(1) semantics:
  //   - 2+ positionals: FIRST is the pattern, rest are roots;
  //   - exactly 1 positional: existing directory -> root (plain listing),
  //     otherwise it is the pattern.
  if (!cfg.search_paths.empty()) {
    if (cfg.search_paths.size() >= 2 && cfg.pattern.empty()) {
      cfg.pattern = cfg.search_paths[0];
      cfg.search_paths.erase(cfg.search_paths.begin());
    } else if (cfg.search_paths.size() == 1 && cfg.pattern.empty() &&
               !fs::exists(cfg.search_paths[0])) {
      cfg.pattern = cfg.search_paths[0];
      cfg.search_paths.erase(cfg.search_paths.begin());
    }
  }

  const bool match_all = cfg.pattern.empty() || cfg.pattern == ".";
  const bool semantic = !cfg.similar_image.empty() || cfg.vision ||
                         !match_all || cfg.serve;

  // Resolve roots.
  std::vector<std::string> roots;
  if (!cfg.search_paths.empty()) {
    for (const auto& p : cfg.search_paths) {
      std::error_code ec;
      roots.push_back(fs::absolute(p, ec).string());
    }
  } else {
    roots.push_back(fs::absolute(".").string());
  }
  if (roots.empty() || roots[0].empty()) roots.push_back(fs::current_path().string());

  // Hardware report + stats counters. ONNX Runtime lib dir: env override,
  // else resolve relative to the executable. The full probe (dlopen of the
  // ORT runtime + GPU enumeration) costs ~100ms; skip it entirely on the
  // plain-find fast path where no inference device is needed.
  std::string ort_lib_dir;
  HardwareInfo hw;
  if (semantic || cfg.device_str == "cuda" || cfg.device_str == "trt") {
    ort_lib_dir = getenv("FDV_ORT_LIB_DIR") ? getenv("FDV_ORT_LIB_DIR") : "";
    if (ort_lib_dir.empty()) {
      std::error_code ec;
      std::string exe = fs::read_symlink("/proc/self/exe", ec).string();
      if (ec) exe = argv[0];
      fs::path exe_dir = fs::path(exe).parent_path();
      std::error_code ec2;
      for (const auto& cand : {exe_dir / "third_party" / "onnxruntime-linux-x64-1.20.1" / "lib",
                               exe_dir.parent_path() / "third_party" / "onnxruntime-linux-x64-1.20.1" / "lib"}) {
        if (fs::exists(cand, ec2)) { ort_lib_dir = cand.string(); break; }
      }
    }
    hw = query_hardware(ort_lib_dir);
  } else {
    hw.cpu = detect_cpu_features();
    hw.hw_concurrency = std::thread::hardware_concurrency();
  }

  WalkStats stats;
  Collector collector;

  Timing t;
  double t0 = now_ms();

  // ------------------------------------------------------------------
  // Phase 1: parallel traversal with Tier-0 heuristic scheduling.
  // ------------------------------------------------------------------
  WalkOptions wopts;
  wopts.cfg = &cfg;
  wopts.query_tokens = tokenize_query(cfg.pattern);
  wopts.stats = &stats;
  wopts.semantic_mode = semantic;
  wopts.initial_roots = roots;
  wopts.on_file = [&](Candidate&& c) {
    if (g_interrupted) return;
    collector.file(std::move(c));
  };
  wopts.on_dir = [](std::string&&) {};
  walk(wopts);
  t.walk_ms = now_ms() - t0;

  std::vector<Candidate> items;
  {
    std::lock_guard<std::mutex> lk(collector.mu);
    items = std::move(collector.items);
  }

  if (cfg.quiet) {
    std::fprintf(stderr, "fdv: %zu files matched filesystem filters\n", items.size());
  }

  // ------------------------------------------------------------------
  // Semantic pipeline: Tiers 1-3 + scoring.
  // ------------------------------------------------------------------
  if (semantic) {
    double t1 = now_ms();

    // Tier-1 filter.
    std::vector<Candidate> tier1;
    tier1.reserve(items.size());
    for (auto& c : items) {
      if (tier1_accept(c, true)) tier1.push_back(std::move(c));
    }
    t.tier1_ms = now_ms() - t1;

    // Model + cache setup.
    ModelTier tier = (cfg.model_str == "clip") ? ModelTier::ClipVitB32 : ModelTier::MobileClipS0;
    std::string cache = default_cache_dir();
    Device device = resolve_device(cfg.device_str, hw);
    bool device_cuda = (device == Device::Cuda) && hw.ort_cuda_provider;
    ModelSet models = ensure_model(tier, cache, cfg.model_var, device_cuda);
    std::string db_path = cache + "/vectors-" +
                          std::string(tier == ModelTier::MobileClipS0 ? "mobileclip" : "clip") +
                          ".db";

    ClipTokenizer tokenizer;
    if (!tokenizer.load(models.spec.tokenizer_path)) {
      std::fprintf(stderr, "fdv: failed to load tokenizer %s\n",
                   models.spec.tokenizer_path.c_str());
      return 1;
    }

    InferenceEngine engine(models.spec, device, cfg.threads, ort_lib_dir);
    VectorStore store(db_path);

    // Query embedding: text prompt or --similar image.
    std::vector<float> query_emb;
    PreprocessParams pp{models.spec.image_size, models.spec.normalize,
                        models.spec.mean[0], models.spec.mean[1], models.spec.mean[2],
                        models.spec.std[0], models.spec.std[1], models.spec.std[2]};
    if (!cfg.similar_image.empty()) {
      std::vector<float> pixels;
      if (!preprocess_image(cfg.similar_image, pp, pixels, hw.cpu.avx2)) {
        std::fprintf(stderr, "fdv: cannot decode query image %s\n",
                     cfg.similar_image.c_str());
        return 1;
      }
      std::vector<float> qe(512);
      engine.encode_images(pixels.data(), 1, qe.data());
      query_emb = std::move(qe);
    } else {
      query_emb = engine.encode_text(cfg.pattern, tokenizer);
    }

    // ------------------------------------------------------------------
    // Phase 2: Tier-2 vector cache lookups.
    // ------------------------------------------------------------------
    double t2 = now_ms();
    struct Scored { size_t idx; float score; };
    std::vector<float> emb(512);
    std::vector<Scored> scored;
    scored.reserve(tier1.size());
    std::vector<size_t> to_infer;
    size_t cache_hits = 0;

    for (size_t i = 0; i < tier1.size(); ++i) {
      Candidate& c = tier1[i];
      bool hit = store.lookup(c.path, c.mtime, c.size, emb);
      if (hit) {
        cache_hits++;
        float s = VectorStore::cosine(query_emb.data(), emb.data(), 512);
        scored.push_back({i, s});
      } else {
        to_infer.push_back(i);
      }
    }
    t.tier2_ms = now_ms() - t2;

    // ------------------------------------------------------------------
    // Phase 3: Tier-3 neural inference for cache misses.
    // ------------------------------------------------------------------
    double t3 = now_ms();
    size_t n_infer = to_infer.size();
    if (n_infer > 0 && !g_interrupted) {
      // Parallel decode + preprocess.
      std::vector<std::vector<float>> pixels(n_infer);
      std::vector<bool> ok(n_infer, false);
      std::atomic<size_t> next{0};
      size_t workers = std::max(1u, std::thread::hardware_concurrency());
      std::vector<std::thread> pool;
      for (size_t w = 0; w < workers && w < 16; ++w) {
        pool.emplace_back([&] {
          for (;;) {
            size_t i = next.fetch_add(1);
            if (i >= n_infer) break;
            ok[i] = preprocess_image(tier1[to_infer[i]].path, pp, pixels[i], hw.cpu.avx2);
          }
        });
      }
      for (auto& th : pool) th.join();

      // Batched inference. Each slot records which to_infer index it holds so
      // results are mapped back to candidates exactly.
      size_t batch = std::max<size_t>(1, static_cast<size_t>(cfg.vision_batch));
      std::vector<float> batch_pixels(batch * 3 * pp.size * pp.size);
      std::vector<float> batch_emb(batch * 512);
      std::vector<size_t> batch_idx(batch);
      size_t b = 0;
      auto flush = [&] {
        engine.encode_images(batch_pixels.data(), b, batch_emb.data());
        for (size_t k = 0; k < b; ++k) {
          size_t idx = batch_idx[k];
          store.put(tier1[idx].path, tier1[idx].mtime, tier1[idx].size,
                    batch_emb.data() + k * 512, 512);
          float s = VectorStore::cosine(query_emb.data(), batch_emb.data() + k * 512, 512);
          scored.push_back({idx, s});
        }
        b = 0;
      };
      for (size_t i = 0; i < n_infer; ++i) {
        if (!ok[i]) continue;
        size_t idx = to_infer[i];
        std::memcpy(batch_pixels.data() + b * 3 * pp.size * pp.size,
                    pixels[i].data(), pixels[i].size() * sizeof(float));
        batch_idx[b] = idx;
        b++;
        if (b == batch) flush();
        if (g_interrupted) break;
      }
      if (b > 0) flush();
    }
    t.tier3_ms = now_ms() - t3;

    // ------------------------------------------------------------------
    // Serve mode: persistent query loop. One query per stdin line; ranked
    // results scored against the (warm) vector store. Eliminates the
    // per-query model-load cost -> ~10-50x higher query throughput.
    // ------------------------------------------------------------------
    if (cfg.serve) {
      std::string line;
      std::vector<float> emb(512);
      while (std::getline(std::cin, line)) {
        if (line.empty()) break;
        std::vector<float> qe = engine.encode_text(line, tokenizer);
        struct Scored { float score; std::string path; };
        std::vector<Scored> out;
        out.reserve(tier1.size());
        for (const auto& c : tier1) {
          if (store.lookup(c.path, c.mtime, c.size, emb))
            out.push_back({VectorStore::cosine(qe.data(), emb.data(), 512), c.path});
        }
        std::sort(out.begin(), out.end(),
                  [](const Scored& a, const Scored& b) { return a.score > b.score; });
        std::printf("Q\t%s\n", line.c_str());
        size_t emit = (cfg.max_results > 0) ? std::min(out.size(), static_cast<size_t>(cfg.max_results))
                                            : out.size();
        for (size_t i = 0; i < emit; ++i)
          std::printf("%.6f\t%s\n", out[i].score, sanitize(out[i].path).c_str());
        std::printf("ENDQ\n");
        std::fflush(stdout);
      }
      return 0;
    }

    // ------------------------------------------------------------------
    // Phase 4: rank + threshold + emit.
    // ------------------------------------------------------------------
    double t4 = now_ms();
    std::sort(scored.begin(), scored.end(),
              [](const Scored& a, const Scored& b) { return a.score > b.score; });

    std::vector<std::string> lines;
    int emitted = 0;
    for (const auto& s : scored) {
      if (g_interrupted) break;
      if (cfg.threshold > 0 && s.score < cfg.threshold) continue;
      if (cfg.max_results > 0 && emitted >= cfg.max_results) break;
      const Candidate& c = tier1[s.idx];
      std::string display = c.rel_path.empty() ? c.name : c.rel_path;
      if (cfg.full_path) display = c.path;
      if (cfg.show_stats) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "%.4f  %s", s.score, display.c_str());
        lines.emplace_back(buf);
      } else {
        lines.emplace_back(sanitize(display));
      }
      emitted++;
    }
    print_results(lines, cfg.print0);
    t.score_ms = now_ms() - t4;

    // ------------------------------------------------------------------
    // Exec handoff (-x / -X).
    // ------------------------------------------------------------------
    if (!cfg.exec_templates.empty() && !lines.empty()) {
      std::vector<std::string> paths;
      for (const auto& s : scored) {
        if (cfg.max_results > 0 && paths.size() >= static_cast<size_t>(cfg.max_results)) break;
        paths.push_back(tier1[s.idx].path);
      }
      for (const auto& tpl : cfg.exec_templates) {
        auto res = run_parallel(tpl, paths, cfg.threads);
        int bad = 0;
        for (const auto& r : res) if (r.status != 0) bad++;
        if (bad > 0)
          std::fprintf(stderr, "fdv: %d command(s) failed\n", bad);
      }
    }

    // Stats report.
    if (cfg.show_stats) {
      std::fprintf(stderr,
                   "\n=== fdv stats ===\n"
                   "dirs scanned       : %llu\n"
                   "entries seen       : %llu\n"
                   "files emitted (T0) : %llu\n"
                   "hidden pruned      : %llu\n"
                   "ignore/depth pruned: %llu\n"
                   "size/time pruned   : %llu\n"
                   "header reads (T1)  : %llu\n"
                   "non-image dropped  : %llu\n"
                   "T1 survived        : %zu\n"
                   "cache hits (T2)    : %zu\n"
                   "neural infer (T3)  : %zu\n"
                   "engine text calls  : %zu\n"
                   "engine image calls : %zu\n"
                   "timings: walk %.1f ms | T1 %.1f ms | T2 %.1f ms | T3 %.1f ms | rank %.1f ms\n",
                   (unsigned long long)stats.dirs_scanned.load(),
                   (unsigned long long)stats.entries_seen.load(),
                   (unsigned long long)stats.files_emitted.load(),
                   (unsigned long long)stats.hidden_pruned.load(),
                   (unsigned long long)(stats.dirs_pruned.load() + stats.files_pruned.load()),
                   (unsigned long long)stats.files_pruned.load(),
                   (unsigned long long)stats.image_header_reads.load(),
                   (unsigned long long)stats.image_magic_rejected.load(),
                   tier1.size(), cache_hits, n_infer,
                   engine.stats().text_calls, engine.stats().image_calls,
                   t.walk_ms, t.tier1_ms, t.tier2_ms, t.tier3_ms, t.score_ms);
    }
    return 0;
  }

  // ------------------------------------------------------------------
  // Classic fd mode: filesystem-only output.
  // ------------------------------------------------------------------
  {
    std::vector<std::string> lines;
    for (const auto& c : items) {
      std::string display = c.rel_path.empty() ? c.name : c.rel_path;
      if (cfg.full_path) display = c.path;
      if (cfg.strip_cwd_prefix && display.rfind("./", 0) == 0) display.erase(0, 2);
      lines.emplace_back(sanitize(display));
      if (cfg.max_results > 0 && lines.size() >= static_cast<size_t>(cfg.max_results)) break;
    }
    print_results(lines, cfg.print0);

    if (!cfg.exec_templates.empty() && !lines.empty()) {
      std::vector<std::string> paths;
      for (const auto& c : items) {
        if (cfg.max_results > 0 && paths.size() >= static_cast<size_t>(cfg.max_results)) break;
        paths.push_back(c.path);
      }
      for (const auto& tpl : cfg.exec_templates) {
        auto res = run_parallel(tpl, paths, cfg.threads);
        int bad = 0;
        for (const auto& r : res) if (r.status != 0) bad++;
        if (bad > 0) std::fprintf(stderr, "fdv: %d command(s) failed\n", bad);
      }
    }

    if (cfg.show_stats) {
      std::fprintf(stderr,
                   "\n=== fdv stats ===\n"
                   "dirs scanned   : %llu\n"
                   "entries seen   : %llu\n"
                   "files emitted  : %llu\n"
                   "walk time      : %.1f ms\n",
                   (unsigned long long)stats.dirs_scanned.load(),
                   (unsigned long long)stats.entries_seen.load(),
                   (unsigned long long)stats.files_emitted.load(), t.walk_ms);
    }
  }
  return 0;
}