// cli_search_test.cpp — Runs the real fdv binary on small generated PNG files
// with a tiny generated ONNX model, so semantic search is tested end to end
// without a download. Needs only the standard library.
//
// Usage: cli_search_test <path to fdv>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                          \
    }                                                                      \
  } while (0)

// ---------------------------------------------------------------------------
// Just enough protobuf to write an ONNX file.
// ---------------------------------------------------------------------------
static std::string varint(uint64_t v) {
  std::string s;
  for (; v >= 0x80; v >>= 7) s.push_back(static_cast<char>(v | 0x80));
  s.push_back(static_cast<char>(v));
  return s;
}
static std::string field_int(int id, uint64_t v) { return varint(id << 3) + varint(v); }
static std::string field_bytes(int id, const std::string& v) {
  return varint(id << 3 | 2) + varint(v.size()) + v;
}

constexpr int kFloat = 1;
constexpr int kInt64 = 7;

static std::string node(const std::string& op, const std::vector<std::string>& in,
                        const std::string& out, const std::string& attributes = "") {
  std::string s;
  for (const auto& i : in) s += field_bytes(1, i);
  return field_bytes(1, s + field_bytes(2, out) + field_bytes(4, op) + attributes);
}
static std::string attr_int(const std::string& name, uint64_t v) {
  return field_bytes(5, field_bytes(1, name) + field_int(3, v) + field_int(20, 2));
}
static std::string attr_ints(const std::string& name, const std::vector<uint64_t>& v) {
  std::string s = field_bytes(1, name);
  for (uint64_t x : v) s += field_int(8, x);
  return field_bytes(5, s + field_int(20, 7));
}
static std::string constant(const std::string& name, const std::vector<uint64_t>& dims,
                            const std::vector<float>& values) {
  std::string s;
  for (uint64_t d : dims) s += field_int(1, d);
  std::string raw(values.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), values.data(), raw.size());
  return field_bytes(5, s + field_int(2, kFloat) + field_bytes(8, name) + field_bytes(9, raw));
}
// A dimension of 0 stands for the variable batch size.
static std::string value_info(int id, const std::string& name, int type,
                              const std::vector<uint64_t>& dims) {
  std::string shape;
  for (uint64_t d : dims)
    shape += field_bytes(1, d ? field_int(1, d) : field_bytes(2, "batch"));
  return field_bytes(id, field_bytes(1, name) +
                             field_bytes(2, field_bytes(1, field_int(1, type) +
                                                               field_bytes(2, shape))));
}
static void write_file(const fs::path& p, const std::string& data) {
  std::ofstream(p, std::ios::binary) << data;
}
static void write_model(const fs::path& p, const std::string& graph) {
  write_file(p, field_int(1, 7) + field_bytes(7, field_bytes(2, "g") + graph) +
                    field_bytes(8, field_int(2, 13)));
}

// Image embedding = (mean red, mean green, mean blue, 0, ...).
// Every text prompt = (0.31, 0, 0, 0.95, 0, ...), so a pure red image scores
// 0.31, the best score measured on real photos, and a pure green one scores 0.
static void write_fake_models(const fs::path& cache) {
  const fs::path dir = cache / "mobileclip-s0";
  fs::create_directories(dir);
  std::vector<float> eye(3 * 512, 0.0f);
  for (size_t c = 0; c < 3; ++c) eye[c * 512 + c] = 1.0f;
  write_model(dir / "vision_model.onnx",
              node("ReduceMean", {"x"}, "m", attr_ints("axes", {2, 3}) + attr_int("keepdims", 0)) +
                  node("MatMul", {"m", "w"}, "y") + constant("w", {3, 512}, eye) +
                  value_info(11, "x", kFloat, {0, 3, 256, 256}) +
                  value_info(12, "y", kFloat, {0, 512}));
  std::vector<float> query(512, 0.0f);
  query[0] = 0.31f;
  query[3] = 0.9507f;
  write_model(dir / "text_model.onnx",
              node("Cast", {"x"}, "f", attr_int("to", kFloat)) +
                  node("MatMul", {"f", "w"}, "z") + node("Add", {"z", "q"}, "y") +
                  constant("w", {77, 512}, std::vector<float>(77 * 512, 0.0f)) +
                  constant("q", {512}, query) + value_info(11, "x", kInt64, {1, 77}) +
                  value_info(12, "y", kFloat, {1, 512}));
  write_file(dir / "tokenizer.json",
             R"({"model":{"vocab":{"!":0,"<|startoftext|>":1,"<|endoftext|>":2},"merges":[]}})");
}

// ---------------------------------------------------------------------------
// A 400x400 one-colour PNG (1 bit per pixel, stored without compression).
// The checksums stay zero: neither fdv nor stb_image checks them.
// ---------------------------------------------------------------------------
static std::string be32(uint32_t v) {
  return {static_cast<char>(v >> 24), static_cast<char>(v >> 16), static_cast<char>(v >> 8),
          static_cast<char>(v)};
}
static std::string png_chunk(const std::string& type, const std::string& data) {
  return be32(static_cast<uint32_t>(data.size())) + type + data + be32(0);
}
static void write_png(const fs::path& p, int r, int g, int b) {
  const std::string rows(400 * (1 + 400 / 8), '\0');
  const auto n = static_cast<uint16_t>(rows.size());
  const auto inv = static_cast<uint16_t>(~n);
  std::string z = {'\x78', '\x01', '\x01', static_cast<char>(n), static_cast<char>(n >> 8),
                   static_cast<char>(inv), static_cast<char>(inv >> 8)};
  z += rows + be32(0);
  const std::string rgb = {static_cast<char>(r), static_cast<char>(g), static_cast<char>(b)};
  write_file(p, "\x89PNG\r\n\x1a\n" +
                    png_chunk("IHDR", be32(400) + be32(400) + std::string("\x01\x03\0\0\0", 5)) +
                    png_chunk("PLTE", rgb) + png_chunk("IDAT", z) + png_chunk("IEND", ""));
}

// ---------------------------------------------------------------------------
static std::string g_fdv;

// Runs fdv, checks its exit status, and returns the lines printed on stdout.
static std::vector<std::string> run(const std::string& args, int want_status = 0) {
  const std::string cmd = g_fdv + " --device cpu --threads 2 " + args;
  FILE* p = popen(cmd.c_str(), "r");
  std::string out;
  std::array<char, 4096> buf;
  while (size_t n = std::fread(buf.data(), 1, buf.size(), p)) out.append(buf.data(), n);
  const int status = pclose(p);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != want_status) {
    std::fprintf(stderr, "FAIL wait status %d, expected exit code %d: %s\n", status, want_status,
                 cmd.c_str());
    failures++;
  }
  std::vector<std::string> lines;
  for (size_t pos = 0, nl; (nl = out.find('\n', pos)) != std::string::npos; pos = nl + 1)
    lines.push_back(out.substr(pos, nl - pos));
  return lines;
}

using Lines = std::vector<std::string>;

// A new image that scores better than cached ones must still take first place:
// the ranking has to happen after all images are scored.
static void test_late_better_image_wins(const fs::path& root) {
  const fs::path dir = root / "late";
  fs::create_directories(dir);
  write_png(dir / "old1.png", 40, 200, 0);
  write_png(dir / "old2.png", 80, 200, 0);
  const std::string args = "--threshold 0 --max-results 2 'red thing' " + dir.string();
  CHECK((run(args) == Lines{"old2.png", "old1.png"}));
  write_png(dir / "new.png", 255, 0, 0);
  CHECK((run(args) == Lines{"new.png", "old2.png"}));
}

// Text and image embeddings of a perfect match score about 0.3, so a search
// without options must not hide results behind a higher limit.
static void test_text_search_finds_images_by_default(const fs::path& root) {
  const fs::path dir = root / "text";
  fs::create_directories(dir);
  write_png(dir / "green.png", 0, 255, 0);
  write_png(dir / "red.png", 255, 0, 0);
  const std::string query = "'red thing' " + dir.string();
  CHECK((run(query) == Lines{"red.png", "green.png"}));
  CHECK((run("--threshold 0.2 " + query) == Lines{"red.png"}));
  CHECK(run("--threshold 0.85 " + query).empty());
}

// Without --threshold and --max-results the best 20 are shown. Either option
// switches that limit off, and a plain file listing never had one.
static void test_text_search_shows_best_20_by_default(const fs::path& root) {
  const fs::path dir = root / "many";
  fs::create_directories(dir);
  for (int i = 0; i < 25; ++i)
    write_png(dir / ("p" + std::to_string(i) + ".png"), 10 * i + 1, 100, 0);
  const std::string query = "'red thing' " + dir.string();
  const Lines best = run(query);
  CHECK(best.size() == 20);
  CHECK(!best.empty() && best.front() == "p24.png" && best.back() == "p5.png");
  CHECK(run("--threshold 0 " + query).size() == 25);
  CHECK(run("--max-results 0 " + query).size() == 25);
  CHECK(run("--max-results 3 " + query).size() == 3);
  CHECK(run(". " + dir.string()).size() == 25);
}

// -x runs on the printed results only, never on images below the threshold.
static void test_exec_runs_on_printed_results_only(const fs::path& root) {
  const fs::path dir = root / "exec";
  fs::create_directories(dir);
  write_png(dir / "green.png", 0, 255, 0);
  write_png(dir / "red.png", 255, 0, 0);
  Lines out = run("--threshold 0.2 'red thing' " + dir.string() + " -x 'echo ran {/}'");
  std::sort(out.begin(), out.end());  // the command prints from another process
  CHECK((out == Lines{"ran red.png", "red.png"}));
}

// The default "best 20" may contain poor matches, so a text query must not run
// a command on them unless the user chose a limit. A file listing needs none.
static void test_exec_needs_an_explicit_limit(const fs::path& root) {
  const fs::path dir = root / "exec_limit";
  fs::create_directories(dir);
  write_png(dir / "green.png", 0, 255, 0);
  write_png(dir / "red.png", 255, 0, 0);
  const fs::path ran = root / "ran";
  const std::string exec = " -x 'touch " + ran.string() + "'";
  const std::string query = "'red thing' " + dir.string() + exec;
  CHECK(run(query, 1).empty());
  CHECK(!fs::exists(ran));
  for (const std::string args : {"--max-results 1 " + query, "--threshold 0.2 " + query,
                                 ". " + dir.string() + exec}) {
    CHECK(!run(args).empty());
    CHECK(fs::remove(ran));  // the command did run
  }
}

// Image-to-image scores use the whole range up to 1, so --similar keeps 0.85.
static void test_similar_keeps_its_threshold(const fs::path& root) {
  const fs::path dir = root / "similar";
  fs::create_directories(dir);
  write_png(dir / "green.png", 0, 255, 0);
  write_png(dir / "red.png", 255, 0, 0);
  write_png(dir / "reddish.png", 255, 60, 0);
  const std::string query = "--similar " + (dir / "red.png").string() + " . " + dir.string();
  CHECK((run(query) == Lines{"red.png", "reddish.png"}));
  CHECK(run("--threshold 0 " + query).size() == 3);
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  g_fdv = argv[1];
  std::string root = (fs::temp_directory_path() / "fdv_cli_XXXXXX").string();
  if (!mkdtemp(root.data())) return 2;
  const fs::path cache = fs::path(root) / "cache";
  write_fake_models(cache);
  setenv("FDV_CACHE_DIR", cache.c_str(), 1);

  test_late_better_image_wins(root);
  test_text_search_finds_images_by_default(root);
  test_text_search_shows_best_20_by_default(root);
  test_exec_runs_on_printed_results_only(root);
  test_exec_needs_an_explicit_limit(root);
  test_similar_keeps_its_threshold(root);

  fs::remove_all(root);
  std::printf("cli_search_test: %d failure(s)\n", failures);
  return failures ? 1 : 0;
}
