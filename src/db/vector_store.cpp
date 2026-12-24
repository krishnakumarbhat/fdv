// vector_store.cpp — SQLite-backed embedding cache with parallel cosine
// scoring. Tier-2 cache hits avoid re-running neural inference entirely.
#include "db/vector_store.hpp"

#include <sqlite3.h>

#include <cstring>
#include <stdexcept>

#include <immintrin.h>

#include "hardware.hpp"

namespace fdv {

namespace {

float cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0;
  // AVX2-accelerated dot product when available.
  CpuFeatures f = detect_cpu_features();
  if (f.avx2 && f.fma) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      __m256 va = _mm256_loadu_ps(a + i);
      __m256 vb = _mm256_loadu_ps(b + i);
      acc = _mm256_fmadd_ps(va, vb, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    dot = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) dot += static_cast<double>(a[i]) * b[i];
  } else {
    for (size_t i = 0; i < n; ++i) dot += static_cast<double>(a[i]) * b[i];
  }
  return static_cast<float>(dot);  // vectors are pre-normalized -> cosine
}

}  // namespace

VectorStore::~VectorStore() {
  // close_v2: never fails with SQLITE_BUSY; any unfinalized statement
  // defers the close instead of leaking the connection.
  if (db_) sqlite3_close_v2(static_cast<sqlite3*>(db_));
}

VectorStore::VectorStore(const std::string& db_path) {
  if (sqlite3_open(db_path.c_str(), reinterpret_cast<sqlite3**>(&db_)) != SQLITE_OK) {
    // sqlite3_open allocates a handle even on failure; release it.
    sqlite3_close_v2(static_cast<sqlite3*>(db_));
    db_ = nullptr;
    throw std::runtime_error("cannot open vector store: " + db_path);
  }
  sqlite3_exec(static_cast<sqlite3*>(db_),
               "PRAGMA journal_mode=WAL;"
               "PRAGMA synchronous=NORMAL;"
               "CREATE TABLE IF NOT EXISTS files("
               " path TEXT PRIMARY KEY,"
               " mtime INTEGER, size INTEGER,"
               " dim INTEGER, emb BLOB, updated INTEGER);",
               nullptr, nullptr, nullptr);
  sqlite3_exec(static_cast<sqlite3*>(db_), "CREATE INDEX IF NOT EXISTS idx_mtime ON files(mtime);",
               nullptr, nullptr, nullptr);
}

bool VectorStore::lookup(const std::string& path, std::int64_t mtime,
                         uint64_t size, std::vector<float>& out) {
  sqlite3_stmt* stmt = nullptr;
  const char* sql = "SELECT mtime, size, dim, emb FROM files WHERE path=?1;";
  if (sqlite3_prepare_v2(static_cast<sqlite3*>(db_), sql, -1, &stmt, nullptr) != SQLITE_OK)
    return false;
  sqlite3_bind_text(stmt, 1, path.c_str(), -1, SQLITE_TRANSIENT);
  bool hit = false;
  if (sqlite3_step(stmt) == SQLITE_ROW) {
    std::int64_t db_mtime = sqlite3_column_int64(stmt, 0);
    std::int64_t db_size = sqlite3_column_int64(stmt, 1);
    if (db_mtime == mtime && static_cast<uint64_t>(db_size) == size) {
      const void* blob = sqlite3_column_blob(stmt, 3);
      int blob_len = sqlite3_column_bytes(stmt, 3);
      int dim = sqlite3_column_int(stmt, 2);
      if (blob && dim > 0 && blob_len == dim * static_cast<int>(sizeof(float))) {
        out.assign(static_cast<const float*>(blob),
                   static_cast<const float*>(blob) + dim);
        hit = true;
      }
    } else {
      stale_++;
    }
  }
  sqlite3_finalize(stmt);
  if (hit) cached_++;
  return hit;
}

void VectorStore::put(const std::string& path, std::int64_t mtime, uint64_t size,
                      const float* emb, size_t dim) {
  sqlite3_stmt* stmt = nullptr;
  const char* sql =
      "INSERT INTO files(path, mtime, size, dim, emb, updated) "
      "VALUES(?1,?2,?3,?4,?5,strftime('%s','now')) "
      "ON CONFLICT(path) DO UPDATE SET mtime=?2, size=?3, dim=?4, emb=?5, updated=strftime('%s','now');";
  if (sqlite3_prepare_v2(static_cast<sqlite3*>(db_), sql, -1, &stmt, nullptr) != SQLITE_OK)
    return;
  sqlite3_bind_text(stmt, 1, path.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(stmt, 2, mtime);
  sqlite3_bind_int64(stmt, 3, static_cast<sqlite3_int64>(size));
  sqlite3_bind_int(stmt, 4, static_cast<int>(dim));
  sqlite3_bind_blob(stmt, 5, emb, static_cast<int>(dim * sizeof(float)), SQLITE_TRANSIENT);
  sqlite3_step(stmt);
  sqlite3_finalize(stmt);
}

void VectorStore::remove(const std::string& path) {
  sqlite3_stmt* stmt = nullptr;
  sqlite3_prepare_v2(static_cast<sqlite3*>(db_), "DELETE FROM files WHERE path=?1;", -1,
                     &stmt, nullptr);
  sqlite3_bind_text(stmt, 1, path.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(stmt);
  sqlite3_finalize(stmt);
}

std::vector<StoredVector> VectorStore::load_batch(const std::vector<std::string>& paths) {
  std::vector<StoredVector> out;
  if (paths.empty()) return out;
  sqlite3_stmt* stmt = nullptr;
  std::string sql = "SELECT path, mtime, size, dim, emb FROM files WHERE path IN (";
  for (size_t i = 0; i < paths.size(); ++i)
    sql += (i ? ",?" : "?");
  sql += ");";
  if (sqlite3_prepare_v2(static_cast<sqlite3*>(db_), sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
    return out;
  for (size_t i = 0; i < paths.size(); ++i)
    sqlite3_bind_text(stmt, static_cast<int>(i + 1), paths[i].c_str(), -1, SQLITE_TRANSIENT);
  while (sqlite3_step(stmt) == SQLITE_ROW) {
    StoredVector v;
    v.path = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
    v.mtime = sqlite3_column_int64(stmt, 1);
    v.size = static_cast<uint64_t>(sqlite3_column_int64(stmt, 2));
    int dim = sqlite3_column_int(stmt, 3);
    const void* blob = sqlite3_column_blob(stmt, 4);
    v.emb.assign(static_cast<const float*>(blob), static_cast<const float*>(blob) + dim);
    out.push_back(std::move(v));
  }
  sqlite3_finalize(stmt);
  return out;
}

float VectorStore::cosine(const float* a, const float* b, size_t dim) {
  return cosine_sim(a, b, dim);
}

size_t VectorStore::cached_entries() const {
  sqlite3_stmt* stmt = nullptr;
  size_t n = 0;
  if (sqlite3_prepare_v2(static_cast<sqlite3*>(db_), "SELECT count(*) FROM files;", -1,
                         &stmt, nullptr) == SQLITE_OK) {
    if (sqlite3_step(stmt) == SQLITE_ROW) n = static_cast<size_t>(sqlite3_column_int64(stmt, 0));
    sqlite3_finalize(stmt);
  }
  return n;
}

size_t VectorStore::stale_entries() const { return stale_; }

}  // namespace fdv