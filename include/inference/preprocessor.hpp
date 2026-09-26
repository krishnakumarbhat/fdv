// inference/preprocessor.hpp — Fast image decoding + bilinear resize +
// center-crop + normalization producing the [C,H,W] float tensor the vision
// encoder expects. SIMD (AVX2/FMA) accelerated when the CPU supports it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"

namespace fdv {

struct PreprocessParams {
  int size = 256;         // shortest-edge target (resize), then center crop
  bool normalize = false;
  float mean[3] = {0.0f, 0.0f, 0.0f};
  float std[3] = {1.0f, 1.0f, 1.0f};
};

// Decodes the image file and produces a normalized CHW float tensor of
// size size x size. Returns false on decode failure.
// `out` must have capacity >= 3 * size * size.
bool preprocess_image(const std::string& path, const PreprocessParams& p,
                      std::vector<float>& out, bool avx2);

// Resizes an RGB buffer (bilinear) from src_w x src_h to dst_w x dst_h.
// Uses AVX2/FMA vectorization for the horizontal pass.
void bilinear_resize_rgb(const uint8_t* src, int src_w, int src_h,
                         uint8_t* dst, int dst_w, int dst_h, bool avx2);

}  // namespace fdv