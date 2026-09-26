// engine.cpp — ONNX Runtime session wrapper with hardware auto-dispatch.
#include "inference/engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "hardware.hpp"
#include "inference/tokenizer.hpp"

namespace fdv {

namespace {

// Generic helper to fetch a session input/output name by index.
std::string input_name(Ort::Session& s, size_t i) {
  auto n = s.GetInputNameAllocated(i, Ort::AllocatorWithDefaultOptions());
  return n.get();
}
std::string output_name(Ort::Session& s, size_t i) {
  auto n = s.GetOutputNameAllocated(i, Ort::AllocatorWithDefaultOptions());
  return n.get();
}

void l2_normalize(float* v, size_t n) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += static_cast<double>(v[i]) * v[i];
  float inv = 1.0f / static_cast<float>(std::sqrt(sum));
  for (size_t i = 0; i < n; ++i) v[i] *= inv;
}

}  // namespace

Device resolve_device(const std::string& str, const HardwareInfo& hw) {
  std::string s;
  for (char c : str) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (s == "cpu") return Device::Cpu;
  if (s == "cuda" || s == "gpu") {
    if (hw.nvidia_gpu && hw.ort_cuda_provider) return Device::Cuda;
    std::fprintf(stderr,
                 "fdv: warning: CUDA requested but CUDA Execution Provider is "
                 "not available (GPU=%d provider=%d); falling back to CPU AVX2.\n",
                 hw.nvidia_gpu ? 1 : 0, hw.ort_cuda_provider ? 1 : 0);
    return Device::Cpu;
  }
  if (s == "trt" || s == "tensorrt") {
    if (hw.nvidia_gpu && hw.ort_cuda_provider) return Device::TensorRt;
    std::fprintf(stderr,
                 "fdv: warning: TensorRT requested but unavailable; falling "
                 "back to CPU AVX2.\n");  
    return Device::Cpu;
  }
  // auto
  if (hw.nvidia_gpu && hw.ort_cuda_provider) return Device::Cuda;
  return Device::Cpu;
}

InferenceEngine::InferenceEngine(const ModelSpec& spec, Device device,
                                 size_t threads, const std::string& ort_lib_dir)
    : spec_(spec), allocator_() {
  // Query hardware for authoritative provider availability.
  HardwareInfo hw = query_hardware(ort_lib_dir);
  if (device == Device::Auto) device = resolve_device("auto", hw);
  if (device == Device::Cuda && !(hw.nvidia_gpu && hw.ort_cuda_provider))
    device = Device::Cpu;
  if (device == Device::TensorRt && !(hw.nvidia_gpu && hw.ort_cuda_provider))
    device = Device::Cpu;

  env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "fdv");
  size_t nt = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());

  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(static_cast<int>(nt));
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  register_providers(so, device);

  if (device == Device::Cuda || device == Device::TensorRt) {
    active_device_ = device;
  } else {
    active_device_ = Device::Cpu;
  }

  vision_ = std::make_unique<Ort::Session>(*env_, spec_.vision_path.c_str(), so);
  text_ = std::make_unique<Ort::Session>(*env_, spec_.text_path.c_str(), so);

  vision_in_names_ = {input_name(*vision_, 0)};
  vision_out_names_ = {output_name(*vision_, 0)};
  text_in_names_ = {input_name(*text_, 0)};
  text_out_names_ = {output_name(*text_, 0)};

  if (active_device_ == Device::Cuda || active_device_ == Device::TensorRt) {
    std::fprintf(stderr, "fdv: inference backend: %s (%s GPU)\n",
                 active_device_ == Device::Cuda ? "CUDA" : "TensorRT",
                 hw.gpu_name.c_str());
  } else {
    std::fprintf(stderr, "fdv: inference backend: CPU (AVX2=%s, threads=%zu)\n",
                 hw.cpu.avx2 ? "on" : "off", nt);
  }
}

void InferenceEngine::register_providers([[maybe_unused]] Ort::SessionOptions& so,
                                         [[maybe_unused]] Device requested) {
  // The CPU EP is implicit (final fallback) in ORT; CUDA/TensorRT EPs are
  // appended only when the build was provisioned with the full toolkit.
#if FDV_HAS_ONNXRUNTIME
#if FDV_CUDA_EP_AVAILABLE
  if (requested == Device::Cuda) {
    try {
      OrtCUDAProviderOptions opts{};
      opts.device_id = 0;
      so.AppendExecutionProvider_CUDA(opts);
    } catch (const Ort::Exception& e) {
      std::fprintf(stderr, "fdv: CUDA EP init failed (%s); using CPU.\n",
                   e.what());
      active_device_ = Device::Cpu;
    }
  } else if (requested == Device::TensorRt) {
    try {
      OrtTensorRTProviderOptions opt{};
      opt.device_id = 0;
      so.AppendExecutionProvider_TensorRT(opt);
    } catch (const Ort::Exception& e) {
      std::fprintf(stderr, "fdv: TensorRT EP init failed (%s); using CPU.\n",
                   e.what());
      active_device_ = Device::Cpu;
    }
  }
#endif
#endif
}

std::vector<float> InferenceEngine::encode_text(const std::string& text,
                                                const ClipTokenizer& tokenizer) {
  std::vector<int64_t> ids(spec_.ctx_len, 0);
  if (!tokenizer.encode(text, ids.data(), spec_.ctx_len))
    throw std::runtime_error("tokenizer failed to encode prompt");

  std::vector<float> out(spec_.embed_dim);
  run_text(ids.data(), spec_.ctx_len, out.data());
  l2_normalize(out.data(), out.size());
  stats_.text_calls++;
  return out;
}

void InferenceEngine::run_text(int64_t* ids, size_t n, float* out) {
  std::array<int64_t, 2> shape{1, static_cast<int64_t>(n)};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<int64_t>(mem, ids, n * sizeof(int64_t), shape.data(), 2);
  const char* in_names[] = {text_in_names_[0].c_str()};
  const char* out_names[] = {text_out_names_[0].c_str()};
  auto results = text_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  auto& tensor = results[0];
  auto data = tensor.GetTensorData<float>();
  std::memcpy(out, data, spec_.embed_dim * sizeof(float));
}

void InferenceEngine::encode_images(const float* pixel_values, size_t batch,
                                    float* out) {
  run_image(pixel_values, batch, out);
  for (size_t b = 0; b < batch; ++b)
    l2_normalize(out + b * spec_.embed_dim, spec_.embed_dim);
  stats_.image_calls++;
  stats_.images_processed += batch;
}

void InferenceEngine::run_image(const float* pixels, size_t batch, float* out) {
  std::array<int64_t, 4> shape{static_cast<int64_t>(batch), 3,
                               spec_.image_size, spec_.image_size};
  size_t pixels_count = batch * 3 * static_cast<size_t>(spec_.image_size) *
                        static_cast<size_t>(spec_.image_size);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(pixels),
                                                     pixels_count, shape.data(), 4);
  const char* in_names[] = {vision_in_names_[0].c_str()};
  const char* out_names[] = {vision_out_names_[0].c_str()};
  auto results = vision_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  auto& tensor = results[0];
  auto data = tensor.GetTensorData<float>();
  std::memcpy(out, data, batch * spec_.embed_dim * sizeof(float));
}

}  // namespace fdv