// runner.cpp — Parallel (-x) and batch (-X) external command execution.
#include "exec/runner.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "exec/command.hpp"

namespace fdv {

namespace {

int run_argv(const std::vector<std::string>& argv) {
  std::vector<char*> cargv;
  cargv.reserve(argv.size() + 1);
  for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
  cargv.push_back(nullptr);
  pid_t pid = fork();
  if (pid == 0) {
    execvp(cargv[0], cargv.data());
    std::fprintf(stderr, "fdv: cannot execute %s\n", cargv[0]);
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

std::vector<std::string> tokenize_command(const std::string& cmd) {
  std::vector<std::string> argv;
  std::string cur;
  bool in_q = false;
  char q = 0;
  for (size_t i = 0; i < cmd.size(); ++i) {
    char c = cmd[i];
    if (in_q) {
      if (c == q) { in_q = false; }
      else cur += c;
      continue;
    }
    if (c == '\'' || c == '"') { in_q = true; q = c; continue; }
    if (c == ' ') {
      if (!cur.empty()) { argv.push_back(cur); cur.clear(); }
      continue;
    }
    cur += c;
  }
  if (!cur.empty()) argv.push_back(cur);
  return argv;
}

}  // namespace

std::vector<ExecResult> run_parallel(const std::string& template_str,
                                     const std::vector<std::string>& paths,
                                     size_t threads) {
  std::vector<ExecResult> results(paths.size());
  std::atomic<size_t> next{0};
  size_t n = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
  n = std::min(n, paths.size());
  std::vector<std::thread> pool;
  pool.reserve(n);
  for (size_t t = 0; t < n; ++t) {
    pool.emplace_back([&] {
      for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= paths.size()) break;
        std::string expanded = substitute(template_str, paths[i]);
        auto argv = tokenize_command(expanded);
        if (argv.empty()) continue;
        results[i].command = expanded;
        results[i].status = run_argv(argv);
      }
    });
  }
  for (auto& th : pool) th.join();
  return results;
}

ExecResult run_batch(const std::string& template_str,
                     const std::vector<std::string>& paths) {
  ExecResult r;
  auto argv = expand_batch(template_str, paths);
  if (argv.empty()) return r;
  for (const auto& a : argv) r.command += a + " ";
  r.status = run_argv(argv);
  return r;
}

}  // namespace fdv