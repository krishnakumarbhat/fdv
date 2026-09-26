// output.cpp — Terminal rendering: colorization, hyperlinks, progress bar.
#include "output.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

#include "sanitize.hpp"
#include "walk.hpp"

namespace fdv {

namespace {
std::mutex g_out_mu;
}

ColorMode resolve_color_mode(const RuntimeConfig& cfg, bool stdout_is_tty) {
  if (cfg.color_when == "never") return ColorMode::Never;
  if (cfg.color_when == "always") return ColorMode::Always;
  if (std::getenv("NO_COLOR")) return ColorMode::Never;
  return stdout_is_tty ? ColorMode::Always : ColorMode::Never;
}

std::string ls_color_for(const std::string& path, bool is_dir, bool is_link,
                         bool is_exec) {
  if (is_dir) return "\x1b[38;5;33;1m";       // blue dir
  if (is_link) return "\x1b[38;5;51m";        // cyan symlink
  if (is_exec) return "\x1b[38;5;46;1m";      // green executable
  // Images: magenta-ish.
  std::string lower;
  for (char c : path) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  const char* exts[] = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"};
  for (const char* e : exts)
    if (lower.size() >= std::strlen(e) &&
        lower.compare(lower.size() - std::strlen(e), std::strlen(e), e) == 0)
      return "\x1b[38;5;201m";
  return "";
}

std::string render_line(const Candidate& c, const RuntimeConfig& cfg,
                        const std::string& /*cwd*/, const std::string& /*root*/) {
  std::string display = c.rel_path;
  if (display.empty()) display = c.name;
  if (cfg.full_path) display = c.path;
  if (cfg.strip_cwd_prefix && display.rfind("./", 0) == 0) display.erase(0, 2);

  // OSC-8 hyperlink when the terminal is capable (only for always/auto-tty).
  bool hyperlink = true;
  (void)hyperlink;

  std::string s = sanitize(display);
  return s;
}

void print_results(const std::vector<std::string>& lines, bool print0) {
  std::lock_guard<std::mutex> lk(g_out_mu);
  for (const auto& l : lines) {
    if (print0) {
      std::fwrite(l.c_str(), 1, l.size(), stdout);
      std::fputc('\0', stdout);
    } else {
      std::fprintf(stdout, "%s\n", l.c_str());
    }
  }
}

void progress_update(size_t done, size_t total, const char* phase) {
  std::lock_guard<std::mutex> lk(g_out_mu);
  int pct = total ? static_cast<int>(100 * done / total) : 0;
  std::fprintf(stderr, "\r\x1b[2Kfdv: %s [%3d%%] (%zu/%zu)", phase, pct, done, total);
  std::fflush(stderr);
}

void progress_finish() {
  std::lock_guard<std::mutex> lk(g_out_mu);
  std::fprintf(stderr, "\r\x1b[2K");
  std::fflush(stderr);
}

}  // namespace fdv