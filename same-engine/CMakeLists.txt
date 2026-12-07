cmake_minimum_required(VERSION 3.20)
project(snaill_engine LANGUAGES C CXX VERSION 0.0.1)

# The SAME autoencoder part of stable-audio-inference (commit f005b9f): GGUF loading, the
# transformer blocks, and the SAME encoder and decoder. No DiT, conditioners or sampler.

set(CMAKE_CXX_STANDARD 20)

include(cmake/CPM.cmake)

if(APPLE)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum OS X deployment target")
  option(SA3_ENABLE_METAL "Enable GGML Metal backend" ON)
elseif(WIN32)
  option(SA3_ENABLE_CUDA "Enable GGML CUDA backend" OFF)
  option(SA3_ENABLE_VULKAN "Enable GGML Vulkan backend" OFF)
endif()

CPMAddPackage(
  NAME ggml
  GITHUB_REPOSITORY ggml-org/ggml
  GIT_TAG v0.9.9
  OPTIONS
    "BUILD_SHARED_LIBS OFF"
    "GGML_BUILD_TESTS OFF"
    "GGML_BUILD_EXAMPLES OFF"
    "GGML_OPENMP OFF"
    "GGML_NATIVE OFF"
    "GGML_METAL ${SA3_ENABLE_METAL}"
    "GGML_CUDA ${SA3_ENABLE_CUDA}"
    "GGML_VULKAN ${SA3_ENABLE_VULKAN}"
)

add_library(same_engine STATIC)
target_sources(same_engine
  PRIVATE
    src/lib/sa3_model.cpp
    src/lib/sa3_same.cpp
    src/lib/sa3_transformer.cpp
)
target_link_libraries(same_engine PUBLIC ggml)
target_include_directories(same_engine PUBLIC src/lib)

add_executable(same_bench src/exe/same_bench.cpp)
target_link_libraries(same_bench PRIVATE same_engine)
