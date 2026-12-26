cmake_minimum_required(VERSION 3.24)
project(aerial_tracking_runtime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ATR_BUILD_TESTS "Build the Catch2 tests" ON)
option(ATR_WITH_TENSORRT "TensorRT backend and atr_build_engine" OFF)
option(ATR_WITH_ONNXRUNTIME "ONNX Runtime backend with the CUDA provider" OFF)

include(FetchContent)
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d video)
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

set(ATR_WARNINGS $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>)

# Tracking, budget and replay logic. No inference and no CUDA.
add_library(atr_core STATIC
  src/types.cpp src/yolo.cpp src/kalman.cpp src/hungarian.cpp src/appearance.cpp
  src/tracker.cpp src/scheduler.cpp src/replay.cpp src/io.cpp src/pipeline.cpp
  src/detector_worker.cpp src/camera_motion.cpp src/stereo.cpp)
target_include_directories(atr_core PUBLIC include)
target_link_libraries(atr_core PUBLIC opencv_core opencv_imgproc opencv_calib3d opencv_video nlohmann_json::nlohmann_json Threads::Threads)
target_compile_options(atr_core PRIVATE ${ATR_WARNINGS})

add_executable(atr_replay apps/atr_replay.cpp)
target_link_libraries(atr_replay PRIVATE atr_core opencv_imgcodecs)
target_compile_options(atr_replay PRIVATE ${ATR_WARNINGS})

add_executable(atr_stereo apps/atr_stereo.cpp)
target_link_libraries(atr_stereo PRIVATE atr_core opencv_imgcodecs)
target_compile_options(atr_stereo PRIVATE ${ATR_WARNINGS})

# GPU inference: atr_track plus whichever backends are enabled.
if(ATR_WITH_TENSORRT OR ATR_WITH_ONNXRUNTIME)
  add_library(atr_backends STATIC src/backend.cpp)
  target_link_libraries(atr_backends PUBLIC atr_core)
  target_compile_options(atr_backends PRIVATE ${ATR_WARNINGS})

  if(ATR_WITH_TENSORRT)
    find_package(CUDAToolkit 12 REQUIRED)
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT install prefix, if not a system path")
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT} PATH_SUFFIXES include REQUIRED)
    find_library(TENSORRT_LIBRARY nvinfer HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib REQUIRED)
    find_library(TENSORRT_ONNX_LIBRARY nvonnxparser HINTS ${TENSORRT_ROOT} PATH_SUFFIXES lib REQUIRED)
    add_library(tensorrt INTERFACE)
    target_include_directories(tensorrt SYSTEM INTERFACE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(tensorrt INTERFACE ${TENSORRT_LIBRARY} CUDA::cudart)
    target_sources(atr_backends PRIVATE src/tensorrt_backend.cpp)
    target_link_libraries(atr_backends PRIVATE tensorrt)
    target_compile_definitions(atr_backends PRIVATE ATR_WITH_TENSORRT)

    add_executable(atr_build_engine apps/atr_build_engine.cpp)
    target_link_libraries(atr_build_engine PRIVATE tensorrt ${TENSORRT_ONNX_LIBRARY})
    target_compile_options(atr_build_engine PRIVATE ${ATR_WARNINGS})
  endif()

  if(ATR_WITH_ONNXRUNTIME)
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "Unpacked onnxruntime-linux-x64-gpu release")
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT} PATH_SUFFIXES include REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_ROOT} PATH_SUFFIXES lib REQUIRED)
    target_sources(atr_backends PRIVATE src/onnx_cuda_backend.cpp)
    target_include_directories(atr_backends SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(atr_backends PRIVATE ${ONNXRUNTIME_LIBRARY})
    target_compile_definitions(atr_backends PRIVATE ATR_WITH_ONNXRUNTIME)
  endif()

  add_executable(atr_track apps/atr_track.cpp)
  target_link_libraries(atr_track PRIVATE atr_backends opencv_imgcodecs)
  target_compile_options(atr_track PRIVATE ${ATR_WARNINGS})
endif()

if(ATR_BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 QUIET)
  if(NOT Catch2_FOUND)
    FetchContent_Declare(Catch2
      URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.8.1.tar.gz)
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  endif()
  include(Catch)
  add_executable(atr_tests
    tests/test_geometry.cpp tests/test_kalman.cpp tests/test_hungarian.cpp tests/test_tracker.cpp
    tests/test_scheduler.cpp tests/test_replay.cpp tests/test_io.cpp tests/test_pipeline.cpp
    tests/test_recording.cpp tests/test_detector_worker.cpp
    tests/test_camera_motion.cpp tests/test_stereo.cpp)
  target_link_libraries(atr_tests PRIVATE atr_core Catch2::Catch2WithMain)
  target_compile_definitions(atr_tests PRIVATE ATR_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
  catch_discover_tests(atr_tests DISCOVERY_MODE PRE_TEST)
endif()

if(ATR_BUILD_TESTS AND TARGET atr_backends)
  add_executable(atr_gpu_tests tests/test_gpu.cpp)
  target_link_libraries(atr_gpu_tests PRIVATE atr_backends opencv_imgcodecs Catch2::Catch2WithMain)
  target_compile_definitions(atr_gpu_tests PRIVATE ATR_TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data"
    $<$<BOOL:${ATR_WITH_TENSORRT}>:ATR_WITH_TENSORRT> $<$<BOOL:${ATR_WITH_ONNXRUNTIME}>:ATR_WITH_ONNXRUNTIME>)
  catch_discover_tests(atr_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu SKIP_RETURN_CODE 4)
endif()
