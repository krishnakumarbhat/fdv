// inference/tokenizer.hpp — CLIP BPE tokenizer (OpenAI CLIP vocabulary, 49k
// tokens, context length 77) loaded from a HF tokenizer.json.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fdv {

class ClipTokenizer {
 public:
  // Loads vocab + merges from a HuggingFace tokenizer.json file.
  bool load(const std::string& json_path);

  // Encodes a text prompt into model input ids (already prefixed with
  // <|startoftext|> and suffixed with <|endoftext|>), padded to ctx_len.
  // Returns false on error. ids must have size >= ctx_len.
  bool encode(const std::string& text, int64_t* ids, size_t ctx_len) const;

  size_t vocab_size() const { return vocab_size_; }
  bool loaded() const { return loaded_; }

 private:
  bool loaded_ = false;
  size_t vocab_size_ = 0;
  int64_t bos_id_ = 0;
  int64_t eos_id_ = 0;
  int64_t pad_id_ = 0;
  // byte->unicode char mapping (CLIP's bytes_to_unicode) stored as UTF-8.
  std::string bytes_to_unicode_[256];
  std::unordered_map<std::string, int64_t> vocab_;         // token -> id
  std::vector<std::pair<std::string, std::string>> merges_; // rank = index
  std::unordered_map<std::string, int64_t> merge_rank_;
};

}  // namespace fdv