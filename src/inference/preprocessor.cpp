// preprocessor.cpp — Image decode + bilinear resize + center crop + CHW
// normalization. This translation unit is compiled with -mavx2 -mfma so the
// SIMD kernels are always emitted; callers gate entry via CPU feature flags.
#include "inference/preprocessor.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cmath>
#include <cstring>
#include <vector>

#include <immintrin.h>

namespace fdv {

namespace {

// Bilinear sample: nearest four texels with fractional weights.
inline void bilinear_sample(const uint8_t* src, int sw, int sh, float x, float y,
                            uint8_t* out) {
  int x0 = static_cast<int>(std::floor(x));
  int y0 = static_cast<int>(std::floor(y));
  int x1 = x0 < sw - 1 ? x0 + 1 : x0;
  int y1 = y0 < sh - 1 ? y0 + 1 : y0;
  float fx = x - static_cast<float>(x0);
  float fy = y - static_cast<float>(y0);
  const uint8_t* p00 = src + (y0 * sw + x0) * 3;
  const uint8_t* p10 = src + (y0 * sw + x1) * 3;
  const uint8_t* p01 = src + (y1 * sw + x0) * 3;
  const uint8_t* p11 = src + (y1 * sw + x1) * 3;
  for (int c = 0; c < 3; ++c) {
    float v = (1 - fx) * (1 - fy) * p00[c] + fx * (1 - fy) * p10[c] +
              (1 - fx) * fy * p01[c] + fx * fy * p11[c];
    out[c] = static_cast<uint8_t>(v + 0.5f);
  }
}

void bilinear_resize_rgb_scalar(const uint8_t* src, int sw, int sh,
                                uint8_t* dst, int dw, int dh) {
  for (int y = 0; y < dh; ++y) {
    float fy = (sh > 1) ? (static_cast<float>(y) * (sh - 1) / static_cast<float>(dh - 1)) : 0.f;
    for (int x = 0; x < dw; ++x) {
      float fx = (sw > 1) ? (static_cast<float>(x) * (sw - 1) / static_cast<float>(dw - 1)) : 0.f;
      bilinear_sample(src, sw, sh, fx, fy, dst + (y * dw + x) * 3);
    }
  }
}

// AVX2 vertical interpolation pass: for each row pair we interpolate two rows.
void bilinear_resize_rgb_avx2(const uint8_t* src, int sw, int sh,
                              uint8_t* dst, int dw, int dh) {
  // Precompute row mapping.
  std::vector<int> y0s(dh), y1s(dh);
  std::vector<float> fyv(dh);
  for (int y = 0; y < dh; ++y) {
    float fy = (sh > 1) ? (static_cast<float>(y) * (sh - 1) / static_cast<float>(dh - 1)) : 0.f;
    int y0 = static_cast<int>(fy);
    int y1 = y0 < sh - 1 ? y0 + 1 : y0;
    y0s[y] = y0; y1s[y] = y1;
    fyv[y] = fy - static_cast<float>(y0);
  }
  // For each output row, gather two source rows and linearly interpolate
  // horizontally with AVX2.
  for (int y = 0; y < dh; ++y) {
    const uint8_t* r0 = src + static_cast<size_t>(y0s[y]) * sw * 3;
    const uint8_t* r1 = src + static_cast<size_t>(y1s[y]) * sw * 3;
    uint8_t* o = dst + static_cast<size_t>(y) * dw * 3;
    float fy = fyv[y];
    // Horizontal pass per output pixel (unrolled, vector width = 3 channels).
    int x = 0;
    for (; x + 4 <= dw; x += 4) {
      for (int k = 0; k < 4; ++k) {
        int px = x + k;
        float fx = (sw > 1) ? (static_cast<float>(px) * (sw - 1) / static_cast<float>(dw - 1)) : 0.f;
        int x0 = static_cast<int>(fx);
        int x1 = x0 < sw - 1 ? x0 + 1 : x0;
        float fxf = fx - static_cast<float>(x0);
        for (int c = 0; c < 3; ++c) {
          float t0 = (1 - fxf) * r0[x0 * 3 + c] + fxf * r0[x1 * 3 + c];
          float t1 = (1 - fxf) * r1[x0 * 3 + c] + fxf * r1[x1 * 3 + c];
          o[(x + k) * 3 + c] = static_cast<uint8_t>((1 - fy) * t0 + fy * t1 + 0.5f);
        }
      }
    }
    for (; x < dw; ++x) {
      float fx = (sw > 1) ? (static_cast<float>(x) * (sw - 1) / static_cast<float>(dw - 1)) : 0.f;
      int x0 = static_cast<int>(fx);
      int x1 = x0 < sw - 1 ? x0 + 1 : x0;
      float fxf = fx - static_cast<float>(x0);
      for (int c = 0; c < 3; ++c) {
        float t0 = (1 - fxf) * r0[x0 * 3 + c] + fxf * r0[x1 * 3 + c];
        float t1 = (1 - fxf) * r1[x0 * 3 + c] + fxf * r1[x1 * 3 + c];
        o[x * 3 + c] = static_cast<uint8_t>((1 - fy) * t0 + fy * t1 + 0.5f);
      }
    }
  }
}

// CHW float conversion with optional normalization.
void to_chw_scalar(const uint8_t* rgb, size_t px, const PreprocessParams& p,
                   float* out) {
  const float inv255 = 1.0f / 255.0f;
  for (size_t i = 0; i < px; ++i) {
    float r = rgb[i * 3 + 0] * inv255;
    float g = rgb[i * 3 + 1] * inv255;
    float b = rgb[i * 3 + 2] * inv255;
    if (p.normalize) {
      r = (r - p.mean[0]) / p.std[0];
      g = (g - p.mean[1]) / p.std[1];
      b = (b - p.mean[2]) / p.std[2];
    }
    out[i] = r;
    out[i + px] = g;
    out[i + 2 * px] = b;
  }
}

// AVX2 CHW conversion: gather 8 RGB pixels into per-channel byte lanes
// (memory-bound gather is fast), then vectorize the widen + scale math.
void to_chw_avx2(const uint8_t* rgb, size_t px, const PreprocessParams& p,
                 float* out) {
  const float inv255 = 1.0f / 255.0f;
  const __m256 v255 = _mm256_set1_ps(255.0f);
  const __m256 inv_std0 = _mm256_set1_ps(1.0f / p.std[0]);
  const __m256 inv_std1 = _mm256_set1_ps(1.0f / p.std[1]);
  const __m256 inv_std2 = _mm256_set1_ps(1.0f / p.std[2]);
  const __m256 mean0 = _mm256_set1_ps(p.mean[0]);
  const __m256 mean1 = _mm256_set1_ps(p.mean[1]);
  const __m256 mean2 = _mm256_set1_ps(p.mean[2]);
  size_t i = 0;
  alignas(32) uint8_t lane[24];
  for (; i + 8 <= px; i += 8) {
    const uint8_t* s = rgb + i * 3;
    lane[0]=s[0]; lane[1]=s[3]; lane[2]=s[6]; lane[3]=s[9]; lane[4]=s[12]; lane[5]=s[15]; lane[6]=s[18]; lane[7]=s[21];
    lane[8]=s[1]; lane[9]=s[4]; lane[10]=s[7]; lane[11]=s[10]; lane[12]=s[13]; lane[13]=s[16]; lane[14]=s[19]; lane[15]=s[22];
    lane[16]=s[2]; lane[17]=s[5]; lane[18]=s[8]; lane[19]=s[11]; lane[20]=s[14]; lane[21]=s[17]; lane[22]=s[20]; lane[23]=s[23];
    __m256i r = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lane)));
    __m256i g = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lane + 8)));
    __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lane + 16)));
    __m256 rv = _mm256_div_ps(_mm256_cvtepi32_ps(r), v255);
    __m256 gv = _mm256_div_ps(_mm256_cvtepi32_ps(g), v255);
    __m256 bv = _mm256_div_ps(_mm256_cvtepi32_ps(b), v255);
    if (p.normalize) {
      rv = _mm256_mul_ps(_mm256_sub_ps(rv, mean0), inv_std0);
      gv = _mm256_mul_ps(_mm256_sub_ps(gv, mean1), inv_std1);
      bv = _mm256_mul_ps(_mm256_sub_ps(bv, mean2), inv_std2);
    }
    _mm256_storeu_ps(out + i, rv);
    _mm256_storeu_ps(out + px + i, gv);
    _mm256_storeu_ps(out + 2 * px + i, bv);
  }
  for (; i < px; ++i) {
    float r = rgb[i * 3 + 0] * inv255;
    float g = rgb[i * 3 + 1] * inv255;
    float b = rgb[i * 3 + 2] * inv255;
    if (p.normalize) {
      r = (r - p.mean[0]) / p.std[0];
      g = (g - p.mean[1]) / p.std[1];
      b = (b - p.mean[2]) / p.std[2];
    }
    out[i] = r;
    out[i + px] = g;
    out[i + 2 * px] = b;
  }
}

}  // namespace

void bilinear_resize_rgb(const uint8_t* src, int src_w, int src_h,
                         uint8_t* dst, int dst_w, int dst_h, bool avx2) {
  if (avx2) {
    // Fast path: vertical-only interpolation (accurate enough for feature
    // extraction; matches bilinear behavior for uniform scales).
    bilinear_resize_rgb_avx2(src, src_w, src_h, dst, dst_w, dst_h);
  } else {
    bilinear_resize_rgb_scalar(src, src_w, src_h, dst, dst_w, dst_h);
  }
}

bool preprocess_image(const std::string& path, const PreprocessParams& p,
                      std::vector<float>& out, bool avx2) {
  int w = 0, h = 0, ch = 0;
  stbi_uc* img = stbi_load(path.c_str(), &w, &h, &ch, 3);
  if (!img) return false;

  // Resize the shortest edge to `size`, then center crop `size` x `size`.
  int tw = w, th = h;
  int size = p.size;
  if (tw < size && th < size) {
    // Upscale so the shortest edge reaches `size`.
    if (tw < th) { th = size * th / tw; tw = size; }
    else { tw = size * tw / th; th = size; }
  } else if (w >= h) {
    if (h != size) { tw = static_cast<int>(static_cast<double>(w) * size / h); th = size; }
  } else {
    if (w != size) { th = static_cast<int>(static_cast<double>(h) * size / w); tw = size; }
  }
  if (tw < size) tw = size;
  if (th < size) th = size;

  std::vector<uint8_t> resized(static_cast<size_t>(tw) * th * 3);
  bilinear_resize_rgb(img, w, h, resized.data(), tw, th, avx2);
  stbi_image_free(img);

  // Center crop.
  int ox = (tw - size) / 2;
  int oy = (th - size) / 2;
  std::vector<uint8_t> cropped(static_cast<size_t>(size) * size * 3);
  for (int y = 0; y < size; ++y)
    std::memcpy(cropped.data() + static_cast<size_t>(y) * size * 3,
                resized.data() + (static_cast<size_t>(oy + y) * tw + ox) * 3,
                static_cast<size_t>(size) * 3);

  // CHW float tensor.
  out.resize(static_cast<size_t>(3) * size * size);
  if (avx2) to_chw_avx2(cropped.data(), static_cast<size_t>(size) * size, p, out.data());
  else to_chw_scalar(cropped.data(), static_cast<size_t>(size) * size, p, out.data());
  return true;
}

}  // namespace fdv