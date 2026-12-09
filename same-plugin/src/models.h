#pragma once

#include <array>

// A model that the plugin can switch to (with the "Model" parameter)
struct Model_Info
{
    const char* name;
    const char* file; // relative to SAME_MODELS_DIR (runs/export by default), or absolute
    bool use_gpu;
    double headroom_ms; // the worker's compute headroom (see Same_Worker::prepare())
};

// Headroom: the slowest blocks with test/worker_test.cpp (256-sample callbacks, M1 Pro, a busy
// machine), plus some margin. 98.7 ms: up to 29 ms (20 ms underruns). 52.2 ms: up to 27 ms (20 ms
// underruns). 29.0 ms: up to 19 ms. SAME-S: up to 31 ms (25 ms underran once). The CPU backend
// was no faster in real time, and underran more.

// The models are all loaded the first time the plugin is prepared, and stay loaded, so switching is quick.
inline constexpr std::array model_infos {
    Model_Info { "98.7 ms", "snaill_same_98ms/model_f16.gguf", true, 35.0 },
    Model_Info { "52.2 ms", "snaill_same_52ms/model_f16.gguf", true, 30.0 },
    Model_Info { "29.0 ms", "snaill_same_29ms/model_f16.gguf", true, 25.0 },
    Model_Info { "SAME-S (470 ms)", SAME_S_MODEL_PATH, true, 35.0 },
};
