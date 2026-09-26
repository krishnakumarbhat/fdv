// exec/command.hpp — Command template substitution with fd placeholders.
#pragma once

#include <string>
#include <vector>

namespace fdv {

// Substitutes fd placeholders in a command template for a single path:
//   {}  full path         {/} basename
//   {//} parent dir       {.} path without extension
//   {/.} basename w/o ext
std::string substitute(const std::string& template_str, const std::string& path);

// Expands a template into argv for a batch (-X) run: {} expands to all paths.
std::vector<std::string> expand_batch(const std::string& template_str,
                                      const std::vector<std::string>& paths);

}  // namespace fdv