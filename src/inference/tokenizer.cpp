// tokenizer.cpp — CLIP BPE tokenizer with a minimal JSON parser for HF
// tokenizer.json files. Implements OpenAI's bytes-to-unicode byte-level BPE.
#include "inference/tokenizer.hpp"

#include <cctype>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace fdv {

namespace {

// Minimal recursive-descent JSON parser producing a variant tree.
struct Json;
using JsonPtr = std::shared_ptr<Json>;
struct Json {
  enum class T { Null, Bool, Num, Str, Arr, Obj } t = T::Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<JsonPtr> arr;
  std::vector<std::pair<std::string, JsonPtr>> obj;
  const JsonPtr* find(const std::string& key) const {
    for (const auto& kv : obj)
      if (kv.first == key) return &kv.second;
    return nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}
  JsonPtr parse() {
    skip_ws();
    auto v = value();
    skip_ws();
    return v;
  }

 private:
  const std::string& s_;
  size_t i_ = 0;

  void skip_ws() {
    while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) i_++;
  }
  [[noreturn]] void err(const char* m) {
    std::string msg = std::string(m) + " at offset " + std::to_string(i_) +
                      " (char 0x" + [&] {
                        std::ostringstream o;
                        o << std::hex << static_cast<int>(static_cast<unsigned char>(peek()));
                        return o.str();
                      }() + ")";
    throw std::runtime_error(msg);
  }
  char peek() { return i_ < s_.size() ? s_[i_] : '\0'; }

  JsonPtr value() {
    char c = peek();
    switch (c) {
      case '{': return object();
      case '[': return array();
      case '"': { auto j = std::make_shared<Json>(); j->t = Json::T::Str; j->s = str(); return j; }
      case 't': expect("true"); { auto j = std::make_shared<Json>(); j->t = Json::T::Bool; j->b = true; return j; }
      case 'f': expect("false"); { auto j = std::make_shared<Json>(); j->t = Json::T::Bool; j->b = false; return j; }
      case 'n': expect("null"); return std::make_shared<Json>();
      default:
        if (c == '-' || (c >= '0' && c <= '9')) {
          auto j = std::make_shared<Json>();
          j->t = Json::T::Num;
          size_t start = i_;
          if (peek() == '-') i_++;
          while (i_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[i_])) || s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E' || s_[i_] == '+' || s_[i_] == '-')) i_++;
          j->n = std::stod(s_.substr(start, i_ - start));
          return j;
        }
        err("bad json value");
    }
  }
  void expect(const char* lit) {
    size_t n = 0;
    while (lit[n]) {
      if (i_ >= s_.size() || s_[i_] != lit[n]) err("bad literal");
      i_++;
      n++;
    }
  }
  std::string str() {
    if (peek() != '"') err("expected string");
    i_++;
    std::string out;
    while (i_ < s_.size()) {
      char c = s_[i_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (i_ >= s_.size()) err("bad escape");
        char e = s_[i_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (i_ + 4 > s_.size()) err("bad unicode escape");
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
              char h = s_[i_++];
              code <<= 4;
              if (h >= '0' && h <= '9') code |= (h - '0');
              else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
              else err("bad unicode escape");
            }
            if (code < 0x80) out.push_back(static_cast<char>(code));
            else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default: err("bad escape");
        }
      } else {
        out.push_back(c);
      }
    }
    err("unterminated string");
  }
  JsonPtr array() {
    auto j = std::make_shared<Json>();
    j->t = Json::T::Arr;
    i_++;  // [
    skip_ws();
    if (peek() == ']') { i_++; return j; }
    for (;;) {
      j->arr.push_back(value());
      skip_ws();
      char c = peek();
      if (c == ',') { i_++; skip_ws(); continue; }
      if (c == ']') { i_++; return j; }
      err("bad array");
    }
  }
  JsonPtr object() {
    auto j = std::make_shared<Json>();
    j->t = Json::T::Obj;
    i_++;  // {
    skip_ws();
    if (peek() == '}') { i_++; return j; }
    for (;;) {
      skip_ws();
      std::string key = str();
      skip_ws();
      if (peek() != ':') err("expected colon");
      i_++;
      skip_ws();
      auto v = value();
      j->obj.emplace_back(std::move(key), std::move(v));
      skip_ws();
      char c = peek();
      if (c == ',') { i_++; continue; }
      if (c == '}') { i_++; return j; }
      err("bad object");
    }
  }
};

std::string load_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// OpenAI's bytes_to_unicode: maps every byte to a printable unicode char to
// avoid whitespace/control collisions in the BPE output. Mirrors the exact
// reference ranges (33-126, 161-172, 174-255) then spills the remaining 35
// bytes (0-32, 127, 160, 173) into 256+. Values are unicode code points, not
// raw chars, so they must be UTF-8 encoded at use sites.
std::map<unsigned char, unsigned short> build_bytes_to_unicode() {
  std::map<unsigned char, unsigned short> m;
  std::vector<unsigned short> bs;
  std::vector<unsigned short> cs;
  for (unsigned short b = 33; b <= 126; ++b) { bs.push_back(b); cs.push_back(b); }
  for (unsigned short b = 161; b <= 172; ++b) { bs.push_back(b); cs.push_back(b); }
  for (unsigned short b = 174; b <= 255; ++b) { bs.push_back(b); cs.push_back(b); }
  unsigned short n = 0;
  for (unsigned short b = 0; b < 256; ++b) {
    bool present = false;
    for (auto x : bs) if (x == b) { present = true; break; }
    if (!present) {
      bs.push_back(b);
      cs.push_back(256 + n);
      n++;
    }
  }
  for (size_t i = 0; i < bs.size(); ++i)
    m[static_cast<unsigned char>(bs[i])] = cs[i];
  return m;
}

}  // namespace

bool ClipTokenizer::load(const std::string& json_path) {
  std::string src = load_file(json_path);
  if (src.empty()) return false;
  try {
    JsonParser p(src);
    auto root = p.parse();
    auto* model = root->find("model");
    if (!model || (*model)->t != Json::T::Obj) return false;
    auto* vocab = (*model)->find("vocab");
    auto* merges = (*model)->find("merges");
    if (!vocab || (*vocab)->t != Json::T::Obj) return false;
    for (const auto& kv : (*vocab)->obj) {
      if (kv.second->t != Json::T::Num) continue;
      vocab_[kv.first] = static_cast<int64_t>(kv.second->n);
    }
    if (merges && (*merges)->t == Json::T::Arr) {
      int64_t rank = 0;
      for (const auto& m : (*merges)->arr) {
        std::string key;
        if (m->t == Json::T::Str) {
          // HF stores merges as whitespace-joined strings ("i n").
          size_t sp = m->s.find(' ');
          if (sp == std::string::npos) continue;
          key = m->s;
          merges_.emplace_back(m->s.substr(0, sp), m->s.substr(sp + 1));
        } else if (m->t == Json::T::Arr && m->arr.size() >= 2 &&
                   m->arr[0]->t == Json::T::Str && m->arr[1]->t == Json::T::Str) {
          key = m->arr[0]->s + " " + m->arr[1]->s;
          merges_.emplace_back(m->arr[0]->s, m->arr[1]->s);
        } else {
          continue;
        }
        merge_rank_[key] = rank++;
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fdv: tokenizer parse error: %s\n", e.what());
    return false;
  }
  vocab_size_ = vocab_.size();
  auto find_id = [&](const std::string& tok, int64_t fallback) {
    auto it = vocab_.find(tok);
    return it != vocab_.end() ? it->second : fallback;
  };
  bos_id_ = find_id("<|startoftext|>", 49406);
  eos_id_ = find_id("<|endoftext|>", 49407);
  pad_id_ = find_id("!", 0);

  auto m = build_bytes_to_unicode();
  for (int i = 0; i < 256; ++i) {
    unsigned code = m[static_cast<unsigned char>(i)];
    std::string& u = bytes_to_unicode_[i];
    if (code < 0x80) u.push_back(static_cast<char>(code));
    else if (code < 0x800) {
      u.push_back(static_cast<char>(0xC0 | (code >> 6)));
      u.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      u.push_back(static_cast<char>(0xE0 | (code >> 12)));
      u.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      u.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }
  loaded_ = true;
  return true;
}

static uint32_t utf8_decode(const char* s, size_t n, size_t* width);

// Greedy BPE merge on a byte-encoded word. The end-of-word suffix is attached
// to the final byte token BEFORE merging (HF merges like "snow y</w>" operate
// on the suffixed stream). Produces the merged token strings for vocab lookup.
std::vector<std::string> bpe_word(const std::string& word, const std::string& suffix,
                                  const std::unordered_map<std::string, int64_t>& merge_rank) {
  std::vector<std::string> toks;
  if (word.empty()) return toks;
  // Start with each codepoint as a token (the stream is UTF-8; a codepoint
  // may span multiple bytes after the unicode mapping, e.g. "Ã" for 0xC3).
  size_t pos = 0;
  while (pos < word.size()) {
    size_t w = 0;
    utf8_decode(word.data() + pos, word.size() - pos, &w);
    toks.emplace_back(word, pos, w);
    pos += w;
  }
  toks.back() += suffix;
  // Precompute adjacent pair ranks.
  auto pair_rank = [&](const std::string& a, const std::string& b) {
    auto it = merge_rank.find(a + " " + b);
    return it == merge_rank.end() ? INT64_MAX : it->second;
  };
  for (;;) {
    int64_t best = INT64_MAX;
    int best_i = -1;
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
      int64_t r = pair_rank(toks[i], toks[i + 1]);
      if (r < best) { best = r; best_i = static_cast<int>(i); }
    }
    if (best == INT64_MAX) break;
    std::string merged = toks[static_cast<size_t>(best_i)] + toks[static_cast<size_t>(best_i + 1)];
    toks[static_cast<size_t>(best_i)] = merged;
    toks.erase(toks.begin() + best_i + 1);
  }
  return toks;
}

// Locale-independent Unicode letter check (mirrors \p{L} for common ranges;
// exotic scripts degrade to "other" tokens via byte-level fallback).
static bool is_unicode_letter(uint32_t cp) {
  if (cp < 128) return std::isalpha(static_cast<unsigned char>(cp)) != 0;
  if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xF6) ||
      (cp >= 0xF8 && cp <= 0x2FF) || (cp >= 0x370 && cp <= 0x4FF) ||
      (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
      (cp >= 0xAC00 && cp <= 0xD7AF))
    return true;
  return false;
}

// Decode a UTF-8 lead byte sequence length; returns codepoint and byte width.
static uint32_t utf8_decode(const char* s, size_t n, size_t* width) {
  unsigned char c = static_cast<unsigned char>(s[0]);
  if (c < 0x80) { *width = 1; return c; }
  uint32_t cp = c;
  size_t w = 0;
  if ((c >> 5) == 0x6) { cp = c & 0x1F; w = 2; }
  else if ((c >> 4) == 0xE) { cp = c & 0x0F; w = 3; }
  else if ((c >> 3) == 0x1E) { cp = c & 0x07; w = 4; }
  else { *width = 1; return 0xFFFD; }
  if (w > n) { *width = 1; return 0xFFFD; }
  for (size_t k = 1; k < w; ++k) {
    if ((static_cast<unsigned char>(s[k]) & 0xC0) != 0x80) { *width = 1; return 0xFFFD; }
    cp = (cp << 6) | (static_cast<unsigned char>(s[k]) & 0x3F);
  }
  *width = w;
  return cp;
}

// Hand-rolled version of the CLIP pre-tokenizer regex
// (contractions | [\p{L}]+ | [\p{N}] | [^\s\p{L}\p{N}]+) since std::regex
// (ECMAScript) does not support Unicode property escapes like \p{L}.
static void clip_split(const std::string& s, std::vector<std::string>& out) {
  static const char* cont[7] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    // Contraction alternatives are matched first at each position.
    bool matched = false;
    for (const char* c : cont) {
      size_t len = strlen(c);
      if (i + len <= n && s.compare(i, len, c) == 0) {
        out.emplace_back(s, i, len);
        i += len;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    size_t w = 0;
    uint32_t cp = utf8_decode(s.data() + i, n - i, &w);
    if (cp < 256 && std::isspace(cp)) { i += w; continue; }
    if (is_unicode_letter(cp)) {
      size_t j = i;
      while (j < n) {
        size_t w2 = 0;
        uint32_t cp2 = utf8_decode(s.data() + j, n - j, &w2);
        if (!is_unicode_letter(cp2)) break;
        j += w2;
      }
      out.emplace_back(s, i, j - i);
      i = j;
      continue;
    }
    if (cp < 128 && std::isdigit(static_cast<unsigned char>(cp))) {
      out.emplace_back(s, i, w);
      i += w;
      continue;
    }
    // Other run: consecutive non-letter, non-digit, non-space chars.
    size_t j = i;
    while (j < n) {
      size_t w2 = 0;
      uint32_t cp2 = utf8_decode(s.data() + j, n - j, &w2);
      if (cp2 < 256 && (is_unicode_letter(cp2) || std::isspace(cp2) ||
                        (cp2 < 128 && std::isdigit(static_cast<unsigned char>(cp2)))))
        break;
      j += w2;
    }
    if (j == i) { out.emplace_back(s, i, w); i += w; }
    else { out.emplace_back(s, i, j - i); i = j; }
  }
}

bool ClipTokenizer::encode(const std::string& text, int64_t* ids, size_t ctx_len) const {
  if (!loaded_) return false;
  if (ctx_len < 2) return false;

  std::vector<int64_t> out;
  out.push_back(bos_id_);

  // Normalizer: lowercase, collapse whitespace (NFC skipped; ASCII paths).
  std::string norm;
  norm.reserve(text.size());
  bool prev_space = false;
  for (unsigned char c : text) {
    if (std::isspace(c)) {
      if (!prev_space && !norm.empty()) norm.push_back(' ');
      prev_space = true;
      continue;
    }
    prev_space = false;
    norm.push_back(static_cast<char>(std::tolower(c)));
  }

  // Pre-tokenizer: split into words (see clip_split above).
  std::vector<std::string> words;
  clip_split(norm, words);
  for (const auto& word : words) {
    // Byte-encode the word, append the end-of-word suffix to the final byte
    // token, THEN BPE-merge (HF merges like "snow y</w>" operate on the
    // suffixed stream), and finally resolve ids against the vocab.
    std::string encoded;
    for (unsigned char c : word) encoded += bytes_to_unicode_[c];
    auto toks = bpe_word(encoded, "</w>", merge_rank_);
    for (const auto& t : toks) {
      auto vit = vocab_.find(t);
      if (vit != vocab_.end()) out.push_back(vit->second);
    }
  }
  out.push_back(eos_id_);

  if (out.size() > ctx_len) {
    // Truncate: keep bos, drop middle, keep eos.
    size_t drop = out.size() - ctx_len;
    out.erase(out.begin() + 1, out.begin() + 1 + drop);
  }
  for (size_t i = 0; i < ctx_len; ++i) ids[i] = i < out.size() ? out[i] : pad_id_;
  return true;
}

}  // namespace fdv