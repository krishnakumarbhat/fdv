cmake_minimum_required(VERSION 3.22)
project(fdv VERSION 0.1.1 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# fdv  -  fd + vision: blazing-fast local-first multimodal CLI search.
# Modern C++20, Ninja generator, ONNX Runtime inference with automatic
# hardware acceleration (CUDA/TensorRT when provisioned, CPU AVX2 fallback).
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -D_GLIBCXX_ASSERTIONS")

option(FDV_BUILD_TESTS "Build unit/integration tests" ON)
option(FDV_ENABLE_SANITIZERS "Enable ASan/UBSan" OFF)
option(FDV_ENABLE_TSAN "Enable ThreadSanitizer (not together with ASan)" OFF)
option(FDV_SYSTEM_ONNXRUNTIME "Use system onnxruntime instead of vendored" OFF)

if(FDV_ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(FDV_ENABLE_TSAN)
  if(FDV_ENABLE_SANITIZERS)
    message(FATAL_ERROR "fdv: ThreadSanitizer and AddressSanitizer cannot be combined.")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

set(ONNXRT_VERSION "1.20.1" CACHE STRING "ONNX Runtime release version")

# ---------------------------------------------------------------------------
# Single-header dependencies (CLI11: MIT, stb_image: public domain).
# Downloaded into <build>/vendor at configure time so the repo stays clean.
# ---------------------------------------------------------------------------
set(FDV_VENDOR_DIR "${CMAKE_BINARY_DIR}/vendor")
set(FDV_CLI11_URL "https://github.com/CLIUtils/CLI11/releases/download/v2.4.2/CLI11.hpp")
set(FDV_STB_URL "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h")

if(NOT EXISTS "${FDV_VENDOR_DIR}/CLI/CLI.hpp")
  message(STATUS "fdv: downloading CLI11 single header...")
  file(DOWNLOAD "${FDV_CLI11_URL}" "${FDV_VENDOR_DIR}/CLI/CLI.hpp" SHOW_PROGRESS
       STATUS _cli11_status)
  list(GET _cli11_status 0 _cli11_code)
  if(NOT _cli11_code EQUAL 0)
    message(FATAL_ERROR "fdv: failed to download CLI11 (${FDV_CLI11_URL}). "
            "Place CLI11.hpp at ${FDV_VENDOR_DIR}/CLI/CLI.hpp manually.")
  endif()
endif()

if(NOT EXISTS "${FDV_VENDOR_DIR}/stb_image.h")
  message(STATUS "fdv: downloading stb_image.h...")
  file(DOWNLOAD "${FDV_STB_URL}" "${FDV_VENDOR_DIR}/stb_image.h" SHOW_PROGRESS
       STATUS _stb_status)
  list(GET _stb_status 0 _stb_code)
  if(NOT _stb_code EQUAL 0)
    message(FATAL_ERROR "fdv: failed to download stb_image (${FDV_STB_URL}). "
            "Place stb_image.h at ${FDV_VENDOR_DIR}/stb_image.h manually.")
  endif()
endif()

find_package(Threads REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(CURL)

# ---------------------------------------------------------------------------
# ONNX Runtime discovery.
# Preference order: FDV_ONNXRUNTIME_DIR > vendored third_party bundle > system.
# ---------------------------------------------------------------------------
if(NOT FDV_ONNXRUNTIME_DIR)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-${ONNXRT_VERSION}")
    set(FDV_ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-${ONNXRT_VERSION}")
  else()
    file(GLOB _ort_dirs "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-*")
    if(_ort_dirs)
      list(GET _ort_dirs 0 FDV_ONNXRUNTIME_DIR)
    endif()
  endif()
endif()

if(FDV_ONNXRUNTIME_DIR)
  message(STATUS "fdv: using vendored ONNX Runtime at ${FDV_ONNXRUNTIME_DIR}")
  set(ONNXRUNTIME_INCLUDE_DIR "${FDV_ONNXRUNTIME_DIR}/include")
  set(ONNXRUNTIME_LIBRARY "${FDV_ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
else()
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime)
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "onnxruntime not found. Set FDV_ONNXRUNTIME_DIR to the unpacked release bundle.")
  endif()
endif()

# ---------------------------------------------------------------------------
# Hardware acceleration feature detection (build-time probes only).
# The runtime does the authoritative check in hardware.cpp; these flags
# merely advertise what this build is compiled against.
# ---------------------------------------------------------------------------
include(CheckCXXSourceRuns)
set(CMAKE_REQUIRED_INCLUDES "${ONNXRUNTIME_INCLUDE_DIR}")
set(CMAKE_REQUIRED_LIBRARIES "${ONNXRUNTIME_LIBRARY}")
check_cxx_source_runs("
  #include <onnxruntime_cxx_api.h>
  int main(){ Ort::GetApi(); return 0; }
" FDV_HAS_ONNXRUNTIME)

check_cxx_source_runs("
  #include <cuda_runtime.h>
  int main(){ int d=0; cudaGetDeviceCount(&d); return d; }
" FDV_HAS_CUDA_TOOLKIT)

find_library(FDV_CUDNN_LIBRARY NAMES cudnn)
find_library(FDV_CUBLAS_LIBRARY NAMES cublas)

if(FDV_HAS_CUDA_TOOLKIT AND FDV_CUDNN_LIBRARY AND FDV_CUBLAS_LIBRARY)
  set(FDV_CUDA_EP_AVAILABLE TRUE)
  message(STATUS "fdv: CUDA + cuDNN + cuBLAS detected -> CUDA EP build available")
else()
  set(FDV_CUDA_EP_AVAILABLE FALSE)
  message(STATUS "fdv: CUDA EP not fully provisioned (toolkit=${FDV_HAS_CUDA_TOOLKIT} "
                 "cudnn=${FDV_CUDNN_LIBRARY} cublas=${FDV_CUBLAS_LIBRARY}) -> CPU AVX2 fallback")
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(fdv_core STATIC
  src/config.cpp
  src/cli.cpp
  src/hardware.cpp
  src/walk.cpp
  src/ignore.cpp
  src/sanitize.cpp
  src/output.cpp
  src/filter/size.cpp
  src/filter/time.cpp
  src/filter/exif.cpp
  src/filter/heuristics.cpp
  src/inference/engine.cpp
  src/inference/image_pipeline.cpp
  src/inference/tokenizer.cpp
  src/inference/preprocessor.cpp
  src/inference/model_manager.cpp
  src/db/vector_store.cpp
  src/exec/command.cpp
  src/exec/runner.cpp
)
target_include_directories(fdv_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${FDV_VENDOR_DIR}
  ${ONNXRUNTIME_INCLUDE_DIR}
)
target_compile_definitions(fdv_core PUBLIC
  FDV_VERSION="${PROJECT_VERSION}"
  FDV_HAS_ONNXRUNTIME=$<BOOL:${FDV_HAS_ONNXRUNTIME}>
  FDV_CUDA_EP_AVAILABLE=$<BOOL:${FDV_CUDA_EP_AVAILABLE}>
)
target_compile_options(fdv_core PRIVATE -Wall -Wextra -Wpedantic)
# The AVX2 SIMD preprocessor lives in its own TU compiled with AVX2 enabled.
# Runtime cpuid gates entry into those code paths, so the rest of the binary
# stays portable.
set_source_files_properties(src/inference/preprocessor.cpp src/db/vector_store.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma")
target_link_libraries(fdv_core PUBLIC
  ${ONNXRUNTIME_LIBRARY}
  SQLite::SQLite3
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
if(CURL_FOUND)
  target_link_libraries(fdv_core PUBLIC CURL::libcurl)
  target_compile_definitions(fdv_core PUBLIC FDV_HAVE_LIBCURL=1)
endif()

# ---------------------------------------------------------------------------
# CLI executable
# ---------------------------------------------------------------------------
add_executable(fdv src/main.cpp)
target_link_libraries(fdv PRIVATE fdv_core)
# Embed the vendored library path as the default rpath so the binary runs
# out-of-the-box without LD_LIBRARY_PATH.
if(ONNXRUNTIME_LIBRARY MATCHES ".*third_party.*")
  get_filename_component(_ort_lib_dir "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
  set_target_properties(fdv PROPERTIES BUILD_RPATH "${_ort_lib_dir}")
  set_target_properties(fdv PROPERTIES INSTALL_RPATH "${_ort_lib_dir}")
endif()

if(FDV_BUILD_TESTS)
  enable_testing()
  add_executable(fdv_tests tests/test_main.cpp)
  target_link_libraries(fdv_tests PRIVATE fdv_core)
  add_test(NAME unit COMMAND fdv_tests)
  add_test(NAME smoke COMMAND fdv --version)
  add_test(NAME traversal COMMAND fdv -H --no-ignore . --max-results 5)
  add_executable(fdv_image_pipeline_test tests/image_pipeline_test.cpp)
  target_link_libraries(fdv_image_pipeline_test PRIVATE fdv_core)
  add_test(NAME image_pipeline COMMAND fdv_image_pipeline_test)
  add_executable(fdv_cli_search_test tests/cli_search_test.cpp)
  add_test(NAME cli_search COMMAND fdv_cli_search_test $<TARGET_FILE:fdv>)
  if(FDV_ENABLE_TSAN)
    set_tests_properties(cli_search PROPERTIES ENVIRONMENT
      "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/tsan.supp")
  elseif(FDV_ENABLE_SANITIZERS)
    set_tests_properties(cli_search PROPERTIES ENVIRONMENT
      "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp")
  endif()
endif()

install(TARGETS fdv RUNTIME DESTINATION bin)

message(STATUS "fdv: ${PROJECT_VERSION} configured for build type ${CMAKE_BUILD_TYPE}")