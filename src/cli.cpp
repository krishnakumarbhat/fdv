// cli.cpp — CLI11 wiring: every fd(1) flag plus fdv vision extensions.
#include "cli.hpp"

#include <CLI/CLI.hpp>
#include <cstdlib>

#include "config.hpp"

namespace fdv {

namespace {

// fd-compatible entry type mapping.
FileType parse_type(const std::string& t) {
  if (t == "f") return FileType::File;
  if (t == "d") return FileType::Dir;
  if (t == "l") return FileType::Symlink;
  if (t == "image" || t == "img") return FileType::Image;
  return FileType::File;  // unknown types degrade to files
}

[[maybe_unused]] std::vector<FileType> parse_types(const std::vector<std::string>& raw) {
  std::vector<FileType> out;
  for (const auto& t : raw) out.push_back(parse_type(t));
  return out;
}
// ponytail: parse_types kept for upcoming multi-type -t parsing; silenced
// until wired. Delete if -t stays single-valued.
}  // namespace

RuntimeConfig parse_cli(int argc, char** argv) {
  RuntimeConfig cfg;

  CLI::App app{
      "fdv - find files AND find meaning. Fast, local-first semantic image "
      "search with the ergonomics of fd(1).\n\n"
      "Usage examples:\n"
      "  fdv -e png -S +10k --changed-within 2d          # classic fd filters\n"
      "  fdv \"sunset over snowy mountains\" ~/Pictures    # semantic query\n"
      "  fdv --similar sample.jpg ~/Pictures --threshold 0.85  # reverse search\n"
      "  fdv --device cpu \"birthday party\"              # force CPU\n"};
  app.set_help_flag("-h,--help", "Print help information");
  app.set_version_flag("--version", [] { return std::string("fdv ") + FDV_VERSION; });

  app.add_option("pattern", cfg.pattern, "Search pattern (or visual query).")
      ->expected(0, 40);
  app.add_option("path", cfg.search_paths,
                 "Root directories to search (default: current directory).");
  app.add_option("-e,--ext", cfg.extensions, "Filter by file extension.")
      ->expected(0, 40);
  app.add_option("-E,--exclude", cfg.excludes, "Exclude entries matching glob.")
      ->expected(0, 40);
  app.add_option("-g,--glob", cfg.globs, "Include entries matching glob.")
      ->expected(0, 40);
app.add_option("-t,--type", "Filter by type (f,d,l,image).")
      ->expected(0, 10)
      ->each([&](const std::string& v) {
        cfg.raw_types.push_back(v);
        cfg.types.push_back(parse_type(v));
      });
  app.add_option("-x,--exec", cfg.exec_templates,
                 "Execute command for each result (placeholders {} {/} {//} {.} {/.}).")
      ->expected(0, 40);
  app.add_option("-X,--exec-batch", cfg.exec_batch,
                 "Execute command once with all results as arguments.");
  app.add_flag("-H,--hidden", cfg.hidden, "Include hidden entries.");
  app.add_flag("-I,--no-ignore", cfg.no_ignore, "Do not respect .gitignore/.fdignore.");
  app.add_flag("--no-ignore-vcs", cfg.no_ignore_vcs, "Do not respect .gitignore.");
  app.add_flag("--no-ignore-parent", cfg.no_ignore_parent,
               "Do not respect ignore files in parent directories.");
  app.add_flag("-s,--case-sensitive", cfg.case_sensitive, "Case-sensitive matching.");
  app.add_flag("-i,--ignore-case", cfg.ignore_case, "Case-insensitive matching.");
  app.add_flag("-L,--follow", cfg.follow_links, "Follow symbolic links.");
  app.add_flag("-0,--print0", cfg.print0, "Separate results by NUL byte.");
  app.add_flag("-l,--list-details", cfg.list_details, "Long listing with metadata.");
  app.add_option("-d,--max-depth", cfg.max_depth, "Maximum search depth (-1 = no limit).");
  app.add_option("--min-depth", cfg.min_depth, "Minimum search depth.");
  app.add_flag("--exact-depth", cfg.exact_depth, "Only match entries at exactly --max-depth.");
  app.add_option("-S,--size", cfg.size_filter,
                 "Size filter: +10k, -5M, ==2M, 3k..10k.");
  app.add_option("--changed-within", cfg.changed_within,
                 "Files modified within the given period (2d, 5h, 30min).");
  app.add_option("--changed-before", cfg.changed_before,
                 "Files modified before the given period.");
  app.add_option("--after", cfg.after, "Files modified after an absolute date (ISO 8601).");
  app.add_option("--before", cfg.before, "Files modified before an absolute date.");
  auto* max_results = app.add_option(
      "--max-results", cfg.max_results,
      "Limit number of results, 0 = all (default: 20 for a text query without "
      "--threshold, otherwise all).");
  app.add_flag("-q,--quiet", cfg.quiet, "Suppress non-error output.");
  app.add_option("--color", cfg.color_when, "When to use color: auto|always|never.");
  app.add_option("--format", cfg.format, "Custom output format ({{path}} etc.).");
  app.add_flag("--strip-cwd-prefix", cfg.strip_cwd_prefix, "Strip ./ prefix from paths.");
  app.add_flag("--full-path", cfg.full_path, "Print full absolute paths.");
  app.add_option("--path-separator", cfg.path_separator, "Separator between path elements.");
  app.add_option("--base-directory", cfg.base_directory, "Base directory for relative output.");
  app.add_option("--ignore-file", cfg.extra_ignore_files, "Additional ignore files.");

  // --- fdv vision extensions ---------------------------------------------
  app.add_flag("--vision", cfg.vision,
               "Force semantic (embedding) search for the given pattern.");
  app.add_option("--similar", cfg.similar_image,
                 "Reverse image search: find images visually similar to this file.");
  auto* threshold = app.add_option(
      "--threshold", cfg.threshold,
      "Minimum cosine similarity, 0 = off (default: off for a text query, 0.85 "
      "for --similar). Even good text matches often score below 0.3.");
  app.add_option("--device", cfg.device_str,
                 "Inference device: auto|cpu|cuda|trt.")
      ->default_val("auto");
  app.add_option("--model", cfg.model_str,
                 "Vision model: mobileclip (default) or clip (ViT-B/32).")
      ->default_val("mobileclip");
  app.add_option("--model-var", cfg.model_var,
                 "Model variant: fp32 (default), int8 (CUDA EP only), or auto.")
      ->default_val("auto");
  app.add_flag("--stats", cfg.show_stats, "Print timing breakdown to stderr.");
  app.add_option("--batch", cfg.vision_batch, "Images per inference batch.")
      ->default_val(8);
  app.add_option("--threads", cfg.threads, "Worker threads (0 = auto).")
      ->default_val(0);
  app.add_flag("--serve", cfg.serve,
               "Persistent daemon: read one query per stdin line, emit ranked "
               "results, stay alive (kills per-query model reload cost).");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    std::exit(app.exit(e));
  }
  cfg.max_results_set = max_results->count() > 0;
  cfg.threshold_set = threshold->count() > 0;
  return cfg;
}

}  // namespace fdv