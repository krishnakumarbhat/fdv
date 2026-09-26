// hardware.hpp — Runtime CPU/GPU feature detection driving the inference
// backend selection policy: NVIDIA CUDA/TensorRT when provisioned, CPU AVX2
// otherwise.
#pragma once

#include <string>

namespace fdv {

struct CpuFeatures {
  bool avx = false;
  bool avx2 = false;
  bool fma = false;
  bool avx512f = false;
  bool avx512vnni = false;
};

struct HardwareInfo {
  CpuFeatures cpu;
  bool nvidia_gpu = false;      // NVIDIA GPU + driver reachable
  int gpu_count = 0;
  std::string gpu_name;
  size_t gpu_memory_mb = 0;
  bool cuda_toolkit = false;    // build-time CUDA toolkit available
  bool cudnn = false;           // build-time cuDNN available
  bool ort_cuda_provider = false; // runtime ONNX Runtime CUDA provider probe
  unsigned hw_concurrency = 1;
};

// Detects CPU SIMD features via cpuid (GCC/clang intrinsics).
CpuFeatures detect_cpu_features();

// Detects NVIDIA GPU presence through the driver device nodes.
bool detect_nvidia_gpu(int* count, std::string* name, size_t* mem_mb);

// Probes whether ONNX Runtime can register the CUDA execution provider
// (dynamic-library availability probe; non-fatal if unavailable).
bool probe_ort_cuda_provider(const std::string& ort_lib_dir);

// Aggregate hardware report for logging / --stats.
HardwareInfo query_hardware(const std::string& ort_lib_dir = "");

}  // namespace fdv