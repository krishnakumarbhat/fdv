// image_pipeline.cpp — Parallel decode + batched inference scheduling.
#include "inference/image_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <thread>

namespace fdv {

namespace {

// Decoded images kept in memory at once: four per decoder thread at the usual
// maximum of 16 threads, about 50 MB for 256x256 images.
constexpr size_t kDecodeWindow = 64;

}  // namespace

size_t run_image_pipeline(const ImagePipelineOptions& opts,
                          const ImagePipelineCallbacks& cb) {
  if (opts.count == 0) return 0;
  const size_t batch = std::clamp<size_t>(opts.batch, 1, opts.count);
  const size_t window = (kDecodeWindow + batch - 1) / batch * batch;

  // Buffers for one window; every following window uses them again.
  std::vector<std::vector<float>> pixels(std::min(window, opts.count));
  // One byte per image: std::vector<bool> packs neighbours into one word, so
  // threads that finish neighbouring images would overwrite each other's mark.
  std::vector<unsigned char> ok(pixels.size());

  // `items` records which image each batch slot holds so results are mapped
  // back to candidates exactly.
  std::vector<float> batch_pixels(batch * opts.floats_per_image);
  std::vector<size_t> items;
  items.reserve(batch);
  size_t inferred = 0;
  auto flush = [&] {
    cb.infer(batch_pixels.data(), items);
    inferred += items.size();
    items.clear();
  };

  for (size_t first = 0; first < opts.count && !cb.stop(); first += window) {
    const size_t n = std::min(window, opts.count - first);

    // Parallel decode + preprocess of this window.
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (size_t w = 0; w < std::clamp<size_t>(opts.workers, 1, n); ++w) {
      pool.emplace_back([&] {
        for (size_t i; (i = next.fetch_add(1)) < n;)
          ok[i] = cb.decode(first + i, pixels[i]);
      });
    }
    for (auto& th : pool) th.join();

    // Batched inference. A batch that is not full yet waits for the next window.
    for (size_t i = 0; i < n && !cb.stop(); ++i) {
      if (!ok[i]) continue;
      std::copy(pixels[i].begin(), pixels[i].end(),
                batch_pixels.begin() +
                    static_cast<std::ptrdiff_t>(items.size() * opts.floats_per_image));
      items.push_back(first + i);
      if (items.size() == batch) flush();
    }
  }
  if (!items.empty()) flush();
  return inferred;
}

}  // namespace fdv
