cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum OS X deployment target")
project(same-plugin VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # (ggml and the engine are static libraries inside the plugin)

include(cmake/CPM.cmake)
CPMAddPackage("gh:juce-framework/JUCE#8.0.12")
CPMAddPackage("gh:Chowdhury-DSP/chowdsp_utils#e497568bd14bd8c0b570d7771b5cc175899117bd")
CPMAddPackage("gh:free-audio/clap-juce-extensions#e44a9e53ea8d22e2fbe2f366921d494534bb2b52")

# The SAME inference engine (and ggml, with Metal on macOS)
add_subdirectory(../same-engine ${CMAKE_BINARY_DIR}/same-engine EXCLUDE_FROM_ALL)

# The plugin loads its models (src/models.h) from disk. The streaming setup comes from each model itself.
set(SAME_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../runs/export"
    CACHE PATH "The directory that the plugin loads its GGUF models from")
set(SAME_S_MODEL_PATH "$ENV{HOME}/ChowDSP/Research/stable-audio-inference/models/same-s.gguf"
    CACHE FILEPATH "The released SAME-S model, for comparison")

juce_add_plugin(same_plugin
    COMPANY_NAME chowdsp
    PLUGIN_MANUFACTURER_CODE Chow
    PLUGIN_CODE Same
    FORMATS VST3 AU Standalone
    PRODUCT_NAME "SAME"
    BUNDLE_ID com.chowdsp.same-plugin
    MICROPHONE_PERMISSION_ENABLED TRUE
)

clap_juce_extensions_plugin(
    TARGET same_plugin
    CLAP_ID com.chowdsp.same-plugin
    CLAP_FEATURES audio-effect
    CLAP_PROCESS_EVENTS_RESOLUTION_SAMPLES 64
    CLAP_USE_JUCE_PARAMETER_RANGES DISCRETE
)

target_compile_definitions(same_plugin
    PUBLIC
        JUCE_REPORT_APP_USAGE=0
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        SAME_MODELS_DIR="${SAME_MODELS_DIR}"
        SAME_S_MODEL_PATH="${SAME_S_MODEL_PATH}"
)

target_link_libraries(same_plugin
    PRIVATE
        same_engine
        juce::juce_audio_utils
        chowdsp::chowdsp_plugin_base
        chowdsp::chowdsp_plugin_state
        chowdsp::chowdsp_gui
        chowdsp::chowdsp_logging
        chowdsp::chowdsp_buffers
        chowdsp::chowdsp_math
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

target_sources(same_plugin
    PRIVATE
        src/plugin.cpp
        src/same_stream.cpp
)

# Streams a clip through the worker like a host would, and checks it against a whole-clip render
juce_add_console_app(same_worker_test PRODUCT_NAME "same_worker_test")
target_sources(same_worker_test PRIVATE test/worker_test.cpp src/same_stream.cpp)
target_include_directories(same_worker_test PRIVATE src)
target_compile_definitions(same_worker_test PRIVATE JUCE_USE_CURL=0 JUCE_WEB_BROWSER=0)
target_link_libraries(same_worker_test
    PRIVATE
        same_engine
        juce::juce_audio_formats
        chowdsp::chowdsp_buffers
        chowdsp::chowdsp_math
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)
