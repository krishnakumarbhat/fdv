// hardware.cpp — CPU SIMD + NVIDIA GPU detection and ONNX Runtime provider
// probing. All checks are best-effort and never fatal.
#include "hardware.hpp"

#include <cpuid.h>
#include <dirent.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

namespace fdv {

CpuFeatures detect_cpu_features() {
  CpuFeatures f;
  unsigned eax, ebx, ecx, edx;
  // Note: __get_cpuid misbehaves under some hypervisors (cpuid_fault); the
  // raw __cpuid_count path is used to guarantee correct leaf 7 reads.
  __cpuid_count(1, 0, eax, ebx, ecx, edx);
  f.avx = (ecx & bit_AVX) != 0;
  f.fma = (ecx & bit_FMA) != 0;
  __cpuid_count(7, 0, eax, ebx, ecx, edx);
  f.avx2 = (ebx & bit_AVX2) != 0;
  f.avx512f = (ebx & bit_AVX512F) != 0;
  f.avx512vnni = (ecx & bit_AVX512VNNI) != 0;
  return f;
}

bool detect_nvidia_gpu(int* count, std::string* name, size_t* mem_mb) {
  *count = 0;
  name->clear();
  *mem_mb = 0;
  // /proc/driver/nvidia/gpus/<bus>/information exposes device name; count dirs.
  const char* gpus_dir = "/proc/driver/nvidia/gpus";
  if (auto* d = opendir(gpus_dir); d) {
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
      if (e->d_name[0] == '.') continue;
      (*count)++;
      if (name->empty()) {
        std::ifstream info(std::string(gpus_dir) + "/" + e->d_name + "/information");
        std::string line;
        while (std::getline(info, line)) {
          if (line.rfind("Name", 0) == 0) {
            auto p = line.find(':');
            if (p != std::string::npos) *name = line.substr(p + 2);
          } else if (line.rfind("FB Memory Usage", 0) == 0) {
            auto p = line.find(':');
            if (p != std::string::npos) *mem_mb = std::stoull(line.substr(p + 2));
          }
        }
      }
    }
    closedir(d);
  }
  // Fallback probe: nvidia-smi may not be on PATH in containers.
  if (*count == 0) {
    FILE* p = popen("nvidia-smi --query-gpu=count --format=csv,noheader 2>/dev/null",
                    "r");
    if (p) {
      char buf[64];
      if (fgets(buf, sizeof buf, p) != nullptr) *count = std::atoi(buf);
      pclose(p);
    }
  }
  return *count > 0;
}

bool probe_ort_cuda_provider(const std::string& ort_lib_dir) {
  // The CUDA execution provider ships as a separate shared library
  // (onnxruntime_providers_cuda.so) in ORT GPU bundles. A cheap, reliable
  // probe: the GPU-enabled libonnxruntime.so exports the CUDA session-option
  // append symbol; the CPU-only build does not. Standalone dlopen of the
  // provider library is NOT safe (it must be hosted by the ORT runtime).
  const char* libname = "libonnxruntime.so";
  std::string explicit_path;
  if (!ort_lib_dir.empty()) {
    explicit_path = ort_lib_dir + "/" + libname;
    libname = explicit_path.c_str();
  }
  void* h = dlopen(libname, RTLD_NOW);
  if (!h) return false;
  bool has_cuda = dlsym(h, "OrtSessionOptionsAppendExecutionProvider_CUDA") != nullptr;
  dlclose(h);
  return has_cuda;
}

HardwareInfo query_hardware(const std::string& ort_lib_dir) {
  HardwareInfo hw;
  hw.cpu = detect_cpu_features();
  hw.nvidia_gpu = detect_nvidia_gpu(&hw.gpu_count, &hw.gpu_name, &hw.gpu_memory_mb);
  hw.hw_concurrency = std::thread::hardware_concurrency();
#ifdef FDV_CUDA_EP_AVAILABLE
  hw.cuda_toolkit = true;
#endif
#ifdef FDV_CUDNN_LIBRARY
  hw.cudnn = true;
#endif
  hw.ort_cuda_provider = probe_ort_cuda_provider(ort_lib_dir);
  return hw;
}

}  // namespace fdv