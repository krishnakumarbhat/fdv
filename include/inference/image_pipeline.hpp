// inference/image_pipeline.hpp — Decode-then-infer loop for images that are
// not in the vector cache. Decoding and inference are passed in as callbacks,
// so the scheduling can be tested without a model or image files.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace fdv {

struct ImagePipelineOptions {
  size_t count = 0;             // number of images to process
  size_t batch = 8;             // images per inference call
  size_t floats_per_image = 0;  // size of one decoded tensor
  size_t workers = 1;           // decoder threads
};

struct ImagePipelineCallbacks {
  // Decodes image `i` into `out`; returns false when it cannot be decoded.
  // Called from several threads at the same time.
  std::function<bool(size_t i, std::vector<float>& out)> decode;
  // Consumes one batch: `pixels` holds the tensors of `items`, back to back.
  // Called from the calling thread only.
  std::function<void(const float* pixels, const std::vector<size_t>& items)> infer;
  // Returns true when the user asked to stop. All three must be set.
  std::function<bool()> stop;
};

// Purpose: decode `count` images in parallel and pass them to `infer` in
//          batches, in index order. Images that fail to decode are left out.
// Inputs:  sizes and thread count in `opts`, the work itself in `cb`.
// Outputs: number of images handed to `infer`.
size_t run_image_pipeline(const ImagePipelineOptions& opts,
                          const ImagePipelineCallbacks& cb);

}  // namespace fdv
