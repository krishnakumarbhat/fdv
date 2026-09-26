// command.cpp — fd placeholder substitution for exec templates.
#include "exec/command.hpp"

#include <filesystem>

namespace fs = std::filesystem;

namespace fdv {

std::string substitute(const std::string& tpl, const std::string& path) {
  fs::path p(path);
  std::string parent = p.parent_path().string();
  std::string base = p.filename().string();
  std::string stem = p.stem().string();
  std::string parent_stem = p.parent_path().empty()
      ? std::string()
      : p.parent_path().stem().string();

  std::string out;
  out.reserve(tpl.size() + 16);
  size_t i = 0;
  while (i < tpl.size()) {
    if (tpl[i] == '{') {
      size_t close = tpl.find('}', i + 1);
      if (close != std::string::npos) {
        std::string tok = tpl.substr(i + 1, close - i - 1);
        if (tok.empty()) { out += path; i = close + 1; continue; }
        if (tok == "/") { out += base; i = close + 1; continue; }
        if (tok == "//") { out += parent; i = close + 1; continue; }
        if (tok == ".") { out += parent.empty() ? stem : parent + "/" + stem; i = close + 1; continue; }
        if (tok == "/.") { out += stem; i = close + 1; continue; }
        if (tok == "//.") { out += parent + "/" + parent_stem; i = close + 1; continue; }
        // Unknown placeholder: keep literal.
        out += "{";
        i += 1;
        continue;
      }
    }
    out += tpl[i];
    i++;
  }
  return out;
}

std::vector<std::string> expand_batch(const std::string& tpl,
                                      const std::vector<std::string>& paths) {
  std::vector<std::string> argv;
  // Split the template on whitespace into argv tokens, expanding {} to all
  // paths (fd -X semantics).
  std::string cur;
  auto push_tok = [&](const std::string& tok) {
    if (!tok.empty()) {
      if (tok == "{}") {
        for (const auto& p : paths) argv.push_back(p);
      } else if (tok == "{/}") {
        for (const auto& p : paths)
          argv.push_back(fs::path(p).filename().string());
      } else if (tok == "{.}") {
        for (const auto& p : paths) argv.push_back(fs::path(p).stem().string());
      } else if (tok == "{/.}") {
        for (const auto& p : paths) argv.push_back(fs::path(p).stem().string());
      } else {
        argv.push_back(tok);
      }
    }
  };
  for (size_t i = 0; i < tpl.size(); ++i) {
    if (tpl[i] == ' ') { push_tok(cur); cur.clear(); }
    else cur += tpl[i];
  }
  push_tok(cur);
  return argv;
}

}  // namespace fdv