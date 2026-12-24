// test_main.cpp — Unit + integration smoke tests for fdv core modules.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "config.hpp"
#include "db/vector_store.hpp"
#include "exec/command.hpp"
#include "filter/exif.hpp"
#include "filter/size.hpp"
#include "filter/time.hpp"
#include "hardware.hpp"
#include "ignore.hpp"
#include "output.hpp"
#include "walk.hpp"

namespace fs = std::filesystem;
using namespace fdv;

static int failures = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                          \
    }                                                                      \
  } while (0)

static void test_size_filter() {
  auto f = parse_size_filter("+10k");
  CHECK(f.valid && f.op == SizeOp::Min && f.lo == 10 * 1024);
  CHECK(size_matches(f, 10240) && !size_matches(f, 9999));
  auto g = parse_size_filter("-5M");
  CHECK(g.op == SizeOp::Max && g.hi == 5 * 1024 * 1024);
  CHECK(size_matches(g, 5 * 1024 * 1024) && !size_matches(g, 5 * 1024 * 1024 + 1));
  auto h = parse_size_filter("==2M");
  CHECK(h.op == SizeOp::Exact && h.lo == 2 * 1024 * 1024);
}

static void test_time_filter() {
  auto s = parse_period_seconds("2d");
  CHECK(s && *s == 2 * 86400);
  auto m = parse_period_seconds("15min");
  CHECK(m && *m == 15 * 60);
  auto t = parse_absolute_time("2024-01-01");
  CHECK(t.has_value());
  time_t now = time(nullptr);
  CHECK(within_period("2d", now - 3600, now));
  CHECK(!within_period("2d", now - 3 * 86400, now));
  CHECK(before_period("2d", now - 3 * 86400, now));
}

static void test_exif_header() {
  // Write a minimal PNG and a minimal JPEG-like header to temp files.
  // 8-byte signature + IHDR chunk (len, type, 13 data bytes, 4-byte CRC) = 33.
  // The CRC is zero-filled: the header sniffer never checks it.
  static const char png[] =
      "\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x02\x80\x00\x00\x01\xe0\x08\x06\x00\x00\x00"
      "\x00\x00\x00\x00";
  static_assert(sizeof(png) - 1 == 33, "PNG fixture must be 33 bytes");
  std::string dir = (fs::temp_directory_path() / "fdv_test").string();
  fs::create_directories(dir);
  std::string png_path = dir + "/t.png";
  std::string jpg_path = dir + "/t.jpg";
  std::string txt_path = dir + "/t.txt";
  {
    std::ofstream f(png_path, std::ios::binary);
    f.write(png, sizeof(png) - 1);
  }
  {
    // JPEG: SOI + APP1(Exif) + SOF0 with 800x600.
    unsigned char jpg[40] = {0xFF, 0xD8, 0xFF};
    // APP1: 0xE1, len 30, "Exif\0\0"
    jpg[3] = 0xE1;
    jpg[4] = 0x00; jpg[5] = 0x1E;
    std::memcpy(jpg + 6, "Exif\0\0", 6);
    std::ofstream f(jpg_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(jpg), 40);
  }
  {
    std::ofstream f(txt_path);
    f << "plain text\n";
  }
  auto p = inspect_image_header(png_path);
  CHECK(p.kind == ImageKind::Png && p.width == 640 && p.height == 480);
  auto j = inspect_image_header(jpg_path);
  CHECK(j.kind == ImageKind::Jpeg);
  CHECK(is_image_magic(j));
  auto t = inspect_image_header(txt_path);
  CHECK(t.kind == ImageKind::NotImage && !is_image_magic(t));
  fs::remove_all(dir);
}

static void test_ignore_parser() {
  auto rules = parse_ignore_file("*.log\n!keep.log\nbuild/\n/rooted.txt\n");
  CHECK(rules.size() == 4);
  CHECK(rules[0].negated == false && rules[0].parts.size() == 1);
  CHECK(rules[1].negated == true);
  CHECK(rules[2].dir_only == true);
  CHECK(rules[3].anchored == true);
  bool dm = false;
  // Pattern components match basenames; unanchored multi-level matching is
  // applied by IgnoreStack at walk time, not by glob_match.
  CHECK(glob_match(rules[0].parts, "a.log", &dm));
  CHECK(!glob_match(rules[0].parts, "sub/a.log", &dm));
  // A negated rule still MATCHES the pattern; negation is the stack's job.
  CHECK(glob_match(rules[1].parts, "keep.log"));
  CHECK(glob_match(rules[3].parts, "rooted.txt"));
  CHECK(!glob_match(rules[3].parts, "sub/rooted.txt"));
  CHECK(glob_match({"**"}, "a/b/c", &dm));
}

static void test_command_substitution() {
  CHECK(substitute("echo {}", "/a/b/c.png") == "echo /a/b/c.png");
  CHECK(substitute("cat {/}", "/a/b/c.png") == "cat c.png");
  CHECK(substitute("cd {//}", "/a/b/c.png") == "cd /a/b");
  CHECK(substitute("open {.}", "/a/b/c.png") == "open /a/b/c");
  CHECK(substitute("x {/.}", "/a/b/c.png") == "x c");
}

static void test_vector_store() {
  std::string db = (fs::temp_directory_path() / "fdv_vec_test.db").string();
  fs::remove(db);
  {
    VectorStore store(db);
    float emb[4] = {1, 0, 0, 0};
    float emb2[4] = {0.707f, 0.707f, 0, 0};
    store.put("/x/a.jpg", 100, 50, emb, 4);
    std::vector<float> out;
    CHECK(store.lookup("/x/a.jpg", 100, 50, out) && out.size() == 4);
    CHECK(!store.lookup("/x/a.jpg", 999, 50, out));  // stale mtime -> miss
    float c = VectorStore::cosine(emb, emb2, 4);
    CHECK(c > 0.7f && c < 0.72f);
  }
  {
    VectorStore store(db);  // reopen persists
    std::vector<float> out;
    CHECK(store.lookup("/x/a.jpg", 100, 50, out));
  }
  fs::remove(db);
}

static void test_hardware() {
  auto f = detect_cpu_features();
  CHECK(f.avx2 == true);  // build machine is AVX2-capable
}

static std::string capture_print_results(const std::vector<std::string>& lines, bool print0) {
  std::fflush(stdout);
  char* buffer = nullptr;
  size_t size = 0;
  FILE* mem = open_memstream(&buffer, &size);
  CHECK(mem != nullptr);
  FILE* saved = stdout;
  stdout = mem;
  print_results(lines, print0);
  std::fflush(stdout);
  std::fclose(mem);
  stdout = saved;
  std::string out(buffer != nullptr ? buffer : "", size);
  std::free(buffer);
  return out;
}

static void test_print_results() {
  const std::vector<std::string> lines = {"a/b", "c"};
  CHECK(capture_print_results(lines, false) == "a/b\nc\n");
  const std::string nul = capture_print_results(lines, true);
  CHECK(nul.size() == 6);
  CHECK(std::memcmp(nul.data(), "a/b\0c\0", 6) == 0);
}

int main() {
  test_size_filter();
  test_time_filter();
  test_exif_header();
  test_ignore_parser();
  test_command_substitution();
  test_vector_store();
  test_hardware();
  test_print_results();
  if (failures == 0) {
    std::printf("fdv tests: ALL PASSED\n");
    return 0;
  }
  std::printf("fdv tests: %d FAILURES\n", failures);
  return 1;
}