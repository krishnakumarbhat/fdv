// image_pipeline_test.cpp — Scheduling tests for run_image_pipeline(). The
// callbacks are stand-ins, so no model and no image files are needed.
#include <atomic>
#include <cstdio>
#include <vector>

#include "inference/image_pipeline.hpp"

using namespace fdv;

static int failures = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      failures++;                                                          \
    }                                                                      \
  } while (0)

// Many threads finish neighbouring images at the same moment. No "decoded"
// mark may get lost, or the image is silently missing from the results. Every
// seventh image cannot be decoded and must stay out.
static void test_every_decoded_image_is_inferred() {
  ImagePipelineOptions opts;
  opts.count = 200000;
  opts.batch = 1000;
  opts.floats_per_image = 1;
  opts.workers = 8;
  std::vector<size_t> seen;
  bool tensors_match = true;
  ImagePipelineCallbacks cb;
  cb.decode = [](size_t i, std::vector<float>& out) {
    if (i % 7 == 0) return false;
    out.assign(1, static_cast<float>(i));
    return true;
  };
  cb.infer = [&](const float* pixels, const std::vector<size_t>& items) {
    for (size_t k = 0; k < items.size(); ++k) {
      tensors_match = tensors_match && pixels[k] == static_cast<float>(items[k]);
      seen.push_back(items[k]);
    }
  };
  cb.stop = [] { return false; };
  const size_t inferred = run_image_pipeline(opts, cb);

  std::vector<size_t> expected;
  for (size_t i = 0; i < opts.count; ++i)
    if (i % 7 != 0) expected.push_back(i);
  std::printf("decoded %zu images, %zu reached inference\n", expected.size(), seen.size());
  CHECK(inferred == expected.size());
  CHECK(seen == expected);
  CHECK(tensors_match);
}

// Decoded images are large (786 KB each for MobileCLIP). Only a fixed number
// may wait for inference, however many images there are.
static void test_decoded_images_in_memory_are_bounded() {
  ImagePipelineOptions opts;
  opts.count = 10000;
  opts.batch = 8;
  opts.floats_per_image = 4;
  opts.workers = 8;
  std::atomic<size_t> alive{0};
  std::atomic<size_t> peak{0};
  ImagePipelineCallbacks cb;
  cb.decode = [&](size_t i, std::vector<float>& out) {
    if (i % 5 == 0) return false;
    out.assign(4, 1.0f);
    const size_t now = ++alive;
    size_t old = peak.load();
    while (now > old && !peak.compare_exchange_weak(old, now)) {
    }
    return true;
  };
  bool full_batches = true;
  size_t inferred = 0;
  cb.infer = [&](const float*, const std::vector<size_t>& items) {
    inferred += items.size();
    full_batches = full_batches && (items.size() == 8 || inferred == 8000);
    alive -= items.size();
  };
  cb.stop = [] { return false; };
  run_image_pipeline(opts, cb);
  std::printf("most decoded images waiting at the same time: %zu\n", peak.load());
  CHECK(inferred == 8000);
  CHECK(full_batches);  // failed decodes must not lead to small batches
  CHECK(alive == 0);
  CHECK(peak <= 64 + 8);
}

// After a stop request the decoder must not work through the whole collection.
static void test_stop_ends_decoding_early() {
  ImagePipelineOptions opts;
  opts.count = 10000;
  opts.batch = 8;
  opts.floats_per_image = 1;
  opts.workers = 4;
  std::atomic<size_t> decoded{0};
  bool stop = false;
  ImagePipelineCallbacks cb;
  cb.decode = [&](size_t, std::vector<float>& out) {
    decoded++;
    out.assign(1, 1.0f);
    return true;
  };
  cb.infer = [&](const float*, const std::vector<size_t>&) { stop = true; };
  cb.stop = [&] { return stop; };
  const size_t inferred = run_image_pipeline(opts, cb);
  std::printf("decoded after an early stop: %zu\n", decoded.load());
  CHECK(inferred == 8);
  CHECK(decoded <= 64);
}

int main() {
  test_every_decoded_image_is_inferred();
  test_decoded_images_in_memory_are_bounded();
  test_stop_ends_decoding_early();
  std::printf("image_pipeline_test: %d failure(s)\n", failures);
  return failures ? 1 : 0;
}
