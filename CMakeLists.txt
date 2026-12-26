cmake_minimum_required(VERSION 3.24)
project(aerial_tracking_runtime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ATR_BUILD_TESTS "Build the Catch2 tests" ON)

include(FetchContent)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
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
  src/tracker.cpp src/scheduler.cpp src/replay.cpp src/io.cpp src/pipeline.cpp)
target_include_directories(atr_core PUBLIC include)
target_link_libraries(atr_core PUBLIC opencv_core opencv_imgproc nlohmann_json::nlohmann_json)
target_compile_options(atr_core PRIVATE ${ATR_WARNINGS})

add_executable(atr_replay apps/atr_replay.cpp)
target_link_libraries(atr_replay PRIVATE atr_core opencv_imgcodecs)
target_compile_options(atr_replay PRIVATE ${ATR_WARNINGS})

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
    tests/test_scheduler.cpp tests/test_replay.cpp tests/test_io.cpp tests/test_pipeline.cpp)
  target_link_libraries(atr_tests PRIVATE atr_core Catch2::Catch2WithMain)
  catch_discover_tests(atr_tests DISCOVERY_MODE PRE_TEST)
endif()
