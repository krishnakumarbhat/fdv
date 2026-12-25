// image_pipeline.cpp — Parallel decode + batched inference scheduling.
#include "inference/image_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <thread>

namespace fdv {

size_t run_image_pipeline(const ImagePipelineOptions& opts,
                          const ImagePipelineCallbacks& cb) {
  // Parallel decode + preprocess.
  std::vector<std::vector<float>> pixels(opts.count);
  // One byte per image: std::vector<bool> packs neighbours into one word, so
  // threads that finish neighbouring images would overwrite each other's mark.
  std::vector<unsigned char> ok(opts.count, 0);
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (size_t w = 0; w < std::max<size_t>(1, opts.workers); ++w) {
    pool.emplace_back([&] {
      for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= opts.count) break;
        ok[i] = cb.decode(i, pixels[i]);
      }
    });
  }
  for (auto& th : pool) th.join();

  // Batched inference. `items` records which image each slot holds so results
  // are mapped back to candidates exactly.
  const size_t batch = std::max<size_t>(1, opts.batch);
  std::vector<float> batch_pixels(batch * opts.floats_per_image);
  std::vector<size_t> items;
  items.reserve(batch);
  size_t inferred = 0;
  auto flush = [&] {
    cb.infer(batch_pixels.data(), items);
    inferred += items.size();
    items.clear();
  };
  for (size_t i = 0; i < opts.count; ++i) {
    if (!ok[i]) continue;
    std::copy(pixels[i].begin(), pixels[i].end(),
              batch_pixels.begin() +
                  static_cast<std::ptrdiff_t>(items.size() * opts.floats_per_image));
    items.push_back(i);
    if (items.size() == batch) flush();
    if (cb.stop()) break;
  }
  if (!items.empty()) flush();
  return inferred;
}

}  // namespace fdv
