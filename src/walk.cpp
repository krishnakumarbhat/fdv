// walk.cpp — Work-stealing parallel directory traversal with Tier-0
// heuristic scheduling and hierarchical .gitignore propagation.
#include "walk.hpp"

#include <fnmatch.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <thread>
#include <vector>

#include "config.hpp"
#include "filter/heuristics.hpp"
#include "filter/size.hpp"
#include "filter/time.hpp"
#include "ignore.hpp"

namespace fs = std::filesystem;

namespace fdv {

namespace {

// One pending directory to be processed.
struct DirJob {
  std::string abs;
  std::string rel;   // relative to the search root
  int depth = 0;
  IgnoreStack ignores;  // snapshot of inherited ignore rules
};

// Work-stealing pool: each worker owns a local deque; idles steal from
// the shared queue or from other workers' deques. All deques are guarded by
// one mutex (critical sections are tiny) which keeps the design simple and
// correct without sacrificing throughput.
class ThreadPool {
 public:
  explicit ThreadPool(size_t n, std::function<void(DirJob&&)> work)
      : workers_(n), work_(std::move(work)) {
    local_.resize(n);
    for (size_t i = 0; i < n; ++i)
      threads_.emplace_back([this, i] { worker_loop(i); });
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) if (t.joinable()) t.join();
  }

  void submit(DirJob job) {
    {
      std::lock_guard<std::mutex> lk(m_);
      shared_.push_back(std::move(job));
      outstanding_++;
    }
    cv_.notify_one();
  }

  // Waits until all outstanding jobs are processed.
  void wait_all() {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [&] { return outstanding_ == 0; });
  }

 private:
  void worker_loop(size_t tid) {
    for (;;) {
      DirJob job;
      bool got = false;
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] {
          return stop_ || !shared_.empty() || !local_[tid].empty() || outstanding_ == 0;
        });
        if (stop_ && outstanding_ == 0 && shared_.empty() && local_[tid].empty()) return;
        if (!local_[tid].empty()) {
          job = std::move(local_[tid].back());  // LIFO: depth-first locality
          local_[tid].pop_back();
          got = true;
        } else if (!shared_.empty()) {
          job = std::move(shared_.front());
          shared_.pop_front();
          got = true;
        } else {
          // Steal from the front of another worker's deque.
          for (size_t k = 1; k < local_.size(); ++k) {
            size_t victim = (tid + k) % local_.size();
            if (!local_[victim].empty()) {
              job = std::move(local_[victim].front());
              local_[victim].pop_front();
              got = true;
              break;
            }
          }
        }
      }
      if (got) {
        work_(std::move(job));
        {
          std::lock_guard<std::mutex> lk(m_);
          if (--outstanding_ == 0) cv_.notify_all();
        }
      }
    }
  }

  size_t workers_;
  std::function<void(DirJob&&)> work_;
  std::vector<std::thread> threads_;
  std::vector<std::deque<DirJob>> local_;
  std::deque<DirJob> shared_;
  std::mutex m_;
  std::condition_variable cv_;
  std::atomic<int> outstanding_{0};
  bool stop_ = false;
};

// ---------------------------------------------------------------------------
// Filesystem-level filters.
// ---------------------------------------------------------------------------
bool pass_extensions(const std::vector<std::string>& exts, const std::string& name) {
  if (exts.empty()) return true;
  size_t dot = name.rfind('.');
  if (dot == std::string::npos) return false;
  std::string ext = name.substr(dot + 1);
  for (const auto& e : exts) {
    std::string want = e;
    if (!want.empty() && want[0] == '.') want.erase(0, 1);
    if (ext == want) return true;
  }
  return false;
}

bool pass_globs(const std::vector<std::string>& globs, const std::string& name,
                const std::string& rel) {
  if (globs.empty()) return true;
  for (const auto& g : globs) {
    // Real glob semantics (fd-like): *, ?, [...] via fnmatch, case-insensitive,
    // matched against the file name and the root-relative path.
    if (::fnmatch(g.c_str(), name.c_str(), FNM_CASEFOLD) == 0 ||
        ::fnmatch(g.c_str(), rel.c_str(), FNM_CASEFOLD) == 0)
      return true;
  }
  return false;
}

bool pass_type(const std::vector<FileType>& types, const Candidate& c) {
  if (types.empty()) return true;
  for (auto t : types) {
    if (t == FileType::Dir && c.is_dir) return true;
    if (t == FileType::File && !c.is_dir && !c.is_symlink) return true;
    if (t == FileType::Symlink && c.is_symlink) return true;
    if (t == FileType::Image && !c.is_dir && c.image.kind != ImageKind::NotImage) return true;
  }
  return false;
}

bool pass_time_filters(const RuntimeConfig& cfg, std::int64_t mtime) {
  std::time_t now = std::time(nullptr);
  if (!cfg.changed_within.empty() && !within_period(cfg.changed_within, mtime, now))
    return false;
  if (!cfg.changed_before.empty() && !before_period(cfg.changed_before, mtime, now))
    return false;
  if (!cfg.after.empty() && !after_absolute(cfg.after, mtime)) return false;
  if (!cfg.before.empty() && !before_absolute(cfg.before, mtime)) return false;
  return true;
}

}  // namespace

void walk(const WalkOptions& opts) {
  const RuntimeConfig& cfg = *opts.cfg;
  const size_t nthreads = cfg.threads > 0
      ? cfg.threads
      : std::max(1u, std::thread::hardware_concurrency());

  SizeFilter sfilter = parse_size_filter(cfg.size_filter);

  // fd(1)-style name matching for the plain-find path: the positional pattern
  // is a case-insensitive regex over the root-relative path ("" and "." match
  // everything). Compiled once; falls back to substring on invalid regex.
  bool use_name_re = !opts.semantic_mode && !cfg.pattern.empty() &&
                     cfg.pattern != ".";
  std::optional<std::regex> name_re;
  if (use_name_re) {
    try {
      name_re.emplace(cfg.pattern, std::regex::optimize | std::regex::icase);
    } catch (const std::regex_error&) {
      name_re.reset();
    }
  }

  // Header inspection is only needed for semantic scoring or -t image; run it
  // after the cheap filters so plain listings never pay an open() per file.
  bool need_header = opts.semantic_mode;
  for (auto t : cfg.types) {
    if (t == FileType::Image) need_header = true;
  }

  // Shared state referenced by worker threads; the pool is created afterwards,
  // so submission happens through a late-bound function.
  struct Ctx {
    const WalkOptions* opts;
    const RuntimeConfig* cfg;
    SizeFilter sfilter;
    bool use_name_re = false;
    std::optional<std::regex> name_re;
    bool need_header = false;
    std::function<void(DirJob&&)> push;  // bound to pool.submit
  } ctx{&opts, &cfg, sfilter, use_name_re, std::move(name_re), need_header, {}};

  auto scan_dir = [&ctx](DirJob&& job) {
    const WalkOptions& opts = *ctx.opts;
    const RuntimeConfig& cfg = *ctx.cfg;
    if (opts.stats) opts.stats->dirs_scanned++;
    std::error_code ec;
    fs::directory_iterator it(job.abs, fs::directory_options::skip_permission_denied, ec);
    if (ec) return;

    // Load hierarchical ignore files for this directory (unless -I).
    if (!cfg.no_ignore && !cfg.no_ignore_vcs) {
      if (auto f = load_ignore_file(job.abs, ".gitignore")) job.ignores.push(*f);
      if (auto f = load_ignore_file(job.abs, ".fdignore")) job.ignores.push(*f);
    }
    if (!cfg.no_ignore) {
      if (auto f = load_ignore_file(job.abs, ".ignore")) job.ignores.push(*f);
    }
    for (const auto& extra : cfg.extra_ignore_files)
      if (auto f = load_ignore_file(job.abs, extra)) job.ignores.push(*f);

    struct SubDir { std::string abs, rel; double score; };
    std::vector<SubDir> subdirs;
    subdirs.reserve(64);

    for (const auto& entry : it) {
      if (opts.stats) opts.stats->entries_seen++;
      std::string name = entry.path().filename().string();
      bool is_hidden = is_hidden_name(name);
      if (is_hidden && !cfg.hidden) { opts.stats->hidden_pruned++; continue; }
      if (!cfg.hidden && (name == ".git" || name == ".hg" || name == ".svn")) {
        opts.stats->dirs_pruned++;
        continue;
      }

      std::error_code ec2;
      bool is_dir = entry.is_directory(ec2);
      bool is_link = entry.is_symlink(ec2);

      std::string abs = entry.path().string();
      std::string rel = job.rel.empty() ? name : job.rel + "/" + name;

      if (!cfg.no_ignore && job.ignores.is_ignored(abs, is_dir)) {
        if (is_dir) opts.stats->dirs_pruned++;
        else opts.stats->files_pruned++;
        continue;
      }
      if (!is_dir && (name == ".gitignore" || name == ".fdignore" || name == ".ignore")) {
        opts.stats->files_pruned++;
        continue;
      }

      if (is_dir && (!is_link || cfg.follow_links)) {
        if (cfg.max_depth >= 0 && job.depth + 1 > cfg.max_depth) {
          opts.stats->dirs_pruned++;
          continue;
        }
        if (cfg.min_depth >= 0 && job.depth + 1 < cfg.min_depth && cfg.exact_depth) {
          opts.stats->dirs_pruned++;
          continue;
        }
        double score = opts.semantic_mode ? score_name(name, opts.query_tokens) : 0.0;
        subdirs.push_back(SubDir{abs, rel, score});
        continue;
      }

      // Candidate file.
      Candidate c;
      c.path = abs;
      c.rel_path = rel;
      c.name = name;
      c.parent = job.abs;
      c.is_dir = false;
      c.is_symlink = is_link;
      c.is_hidden = is_hidden;
      c.depth = job.depth + 1;
      c.heuristic_score = opts.semantic_mode ? score_path(rel, opts.query_tokens) : 0.0;

      if (!is_link) {
        // Single stat syscall for size+mtime (fs::file_size +
        // fs::last_write_time would issue two).
        struct stat sb{};
        if (::stat(abs.c_str(), &sb) == 0) {
          c.size = static_cast<uint64_t>(sb.st_size);
          c.mtime = static_cast<std::int64_t>(sb.st_mtime);
        }
      } else {
        struct stat sb{};
        if (::stat(abs.c_str(), &sb) == 0) {
          c.size = static_cast<uint64_t>(sb.st_size);
          c.mtime = static_cast<std::int64_t>(sb.st_mtime);
        }
      }

      // Cheap filters first: extension/glob/size/time reject without I/O.
      if (!pass_extensions(cfg.extensions, name)) { opts.stats->files_pruned++; continue; }
      if (!pass_globs(cfg.globs, name, rel)) { opts.stats->files_pruned++; continue; }
      if (ctx.use_name_re && !ctx.name_re) {
        // Invalid regex pattern: fall back to case-insensitive substring.
        std::string lower_rel, lower_pat = ctx.cfg->pattern;
        for (char& ch : lower_pat) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        lower_rel.reserve(rel.size());
        for (char ch : rel) lower_rel.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        if (lower_rel.find(lower_pat) == std::string::npos) { opts.stats->files_pruned++; continue; }
      } else if (ctx.name_re && !std::regex_search(rel, *ctx.name_re)) {
        opts.stats->files_pruned++;
        continue;
      }
      if (!size_matches(ctx.sfilter, c.size)) { opts.stats->files_pruned++; continue; }
      if (!pass_time_filters(cfg, c.mtime)) { opts.stats->files_pruned++; continue; }

      // Tier-1 zero-decode header inspection — only when actually needed
      // (semantic scoring or -t image), and only for filter survivors.
      if (ctx.need_header && !is_link) {
        c.image = inspect_image_header(c.path);
        if (opts.stats) opts.stats->image_header_reads++;
        if (!is_image_magic(c.image)) {
          opts.stats->image_magic_rejected++;
        }
      }
      if (!pass_type(cfg.types, c)) { opts.stats->files_pruned++; continue; }
      if (cfg.min_depth >= 0 && c.depth < cfg.min_depth && !cfg.exact_depth) {
        opts.stats->files_pruned++; continue;
      }
      if (cfg.exact_depth && cfg.max_depth >= 0 && c.depth != cfg.max_depth) {
        opts.stats->files_pruned++; continue;
      }

      if (opts.stats) opts.stats->files_emitted++;
      opts.on_file(std::move(c));
    }

    // Tier-0 scheduling: emit subdirectories highest score first so workers
    // dive into semantically promising branches early.
    std::sort(subdirs.begin(), subdirs.end(),
              [](const SubDir& a, const SubDir& b) { return a.score > b.score; });
    for (auto& sd : subdirs) {
      DirJob nj;
      nj.abs = std::move(sd.abs);
      nj.rel = std::move(sd.rel);
      nj.depth = job.depth + 1;
      nj.ignores = job.ignores;
      ctx.push(std::move(nj));
    }
  };

  // Create the pool; bind its submit() into the scan context so workers can
  // schedule subdirectories.
  auto pool = std::make_shared<ThreadPool>(nthreads, scan_dir);
  ctx.push = [pool](DirJob&& j) { pool->submit(std::move(j)); };
  for (const auto& root : opts.initial_roots) {
    DirJob j;
    j.abs = root;
    j.rel = "";
    j.depth = 0;
    pool->submit(std::move(j));
  }
  pool->wait_all();
}

}  // namespace fdv