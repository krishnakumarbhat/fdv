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
  opts.batch = 64;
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

int main() {
  test_every_decoded_image_is_inferred();
  std::printf("image_pipeline_test: %d failure(s)\n", failures);
  return failures ? 1 : 0;
}
