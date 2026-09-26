// inference/engine.hpp — ONNX Runtime session wrapper with automatic
// hardware dispatch: CUDA/TensorRT execution providers when available,
// CPU (AVX2 + tuned intra-op threads) otherwise.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "inference/tokenizer.hpp"

namespace fdv {

struct ModelSpec {
  std::string vision_path;  // vision encoder onnx path
  std::string text_path;    // text encoder onnx path
  std::string tokenizer_path;
  int image_size = 256;              // input resolution
  bool normalize = false;            // apply mean/std normalization
  float mean[3] = {0.0f, 0.0f, 0.0f};
  float std[3] = {1.0f, 1.0f, 1.0f};
  size_t embed_dim = 512;
  size_t ctx_len = 77;
};

struct EngineStats {
  size_t text_calls = 0;
  size_t image_calls = 0;
  size_t images_processed = 0;
};

class InferenceEngine {
 public:
  // Creates the runtime environment and loads vision + text sessions.
  // `device` selects the desired backend; actual provider is auto-resolved
  // with graceful CPU fallback. Throws std::runtime_error on failure.
  InferenceEngine(const ModelSpec& spec, Device device, size_t threads,
                  const std::string& ort_lib_dir);

  // Encodes a text prompt -> normalized embedding (embed_dim floats).
  std::vector<float> encode_text(const std::string& text,
                                 const ClipTokenizer& tokenizer);

  // Encodes a batch of preprocessed image tensors [B,C,H,W] ->
  // normalized embeddings [B, embed_dim].
  void encode_images(const float* pixel_values, size_t batch, float* out);

  Device active_device() const { return active_device_; }
  const EngineStats& stats() const { return stats_; }
  size_t embed_dim() const { return spec_.embed_dim; }

 private:
  void register_providers(Ort::SessionOptions& so, Device requested);
  void run_text(int64_t* ids, size_t n, float* out);
  void run_image(const float* pixels, size_t batch, float* out);

  ModelSpec spec_;
  Device active_device_ = Device::Cpu;
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> vision_;
  std::unique_ptr<Ort::Session> text_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::vector<std::string> vision_in_names_;
  std::vector<std::string> vision_out_names_;
  std::vector<std::string> text_in_names_;
  std::vector<std::string> text_out_names_;
  mutable EngineStats stats_;
};

// Resolves the effective device given the CLI string and hardware report.
Device resolve_device(const std::string& str, const struct HardwareInfo& hw);

}  // namespace fdv