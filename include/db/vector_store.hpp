// db/vector_store.hpp — SQLite-backed vector cache: stores file path, POSIX
// mtime, size and the 512-dim embedding BLOB. Provides Tier-2 cache hits and
// parallel cosine-similarity scoring against a query embedding.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "walk.hpp"

namespace fdv {

struct StoredVector {
  std::string path;
  std::int64_t mtime = 0;
  uint64_t size = 0;
  std::vector<float> emb;
};

class VectorStore {
 public:
  // Opens (or creates) the database at `db_path`.
  explicit VectorStore(const std::string& db_path);
  // Closes the SQLite handle (RAII); non-copyable since it owns db_.
  ~VectorStore();
  VectorStore(const VectorStore&) = delete;
  VectorStore& operator=(const VectorStore&) = delete;

  // Returns true if the file is cached and unchanged (Tier-2 cache hit);
  // fills the cached embedding on success.
  bool lookup(const std::string& path, std::int64_t mtime, uint64_t size,
              std::vector<float>& out);

  // Upserts a file embedding.
  void put(const std::string& path, std::int64_t mtime, uint64_t size,
           const float* emb, size_t dim);

  // Removes an entry (used when files disappear).
  void remove(const std::string& path);

  // Loads all cached embeddings for a batch of paths.
  std::vector<StoredVector> load_batch(const std::vector<std::string>& paths);

  // Cosine similarity between normalized vectors (SIMD).
  static float cosine(const float* a, const float* b, size_t dim);

  size_t cached_entries() const;
  size_t stale_entries() const;

 private:
  void* db_ = nullptr;  // sqlite3*
  size_t cached_ = 0;
  size_t stale_ = 0;
};

}  // namespace fdv