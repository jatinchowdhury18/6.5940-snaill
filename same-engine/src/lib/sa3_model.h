#pragma once

#include <cstdint>
#include <span>

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <gguf.h>

#include "sa3_arena.h"

namespace sa3
{
struct Model_Load_Options
{
    bool use_gpu { false }; // CPU by default (for now)
    int32_t n_threads { 0 }; // 0 = use ggml's default (only matters for CPU backend)
    ggml_type matmul_weight_type { GGML_TYPE_F32 }; // for 2D ".weight" tensors (any type without an importance matrix)
};

/**
 * Weights + hyperparameters loaded from a GGUF exported by tools/export_gguf.py,
 * along with the backend that the weights live on.
 *
 * Tensor names are the original PyTorch state-dict names, and hyperparameters are
 * the model config flattened into KV pairs (e.g. "sa3.model.decoder.config.strides").
 *
 * On the CPU, matmuls go to the BLAS backend if there is one.
 */
struct Model
{
    gguf_context* gguf {};
    ggml_context* weights {}; // tensor metadata only, the data lives in weights_buffer
    ggml_backend_t backend {}; // the primary backend, which the weights live on
    ggml_backend_t blas_backend {}; // for matmuls on CPU, if there's a BLAS backend
    ggml_backend_t cpu_backend {}; // fallback for ops the primary backend doesn't support
    ggml_threadpool_t threadpool {}; // the CPU backend's threads (whichever backend that is)
    ggml_backend_buffer_t weights_buffer {};
    ggml_backend_sched_t sched {}; // assigns graph nodes to backends and allocates compute buffers

    // For tensors that have to outlive one compute (see allocate_state_tensors())
    ggml_backend_buffer_t state_buffer {};

    // While this is set, compute_graph() doesn't compute anything, so running a pipeline only
    // allocates the memory that it needs (see reserve_pipeline()).
    bool skip_compute {};

    // Constant tensors that graphs can take views of, so they don't need to be set as inputs.
    ggml_context* constants {};
    ggml_backend_buffer_t constants_buffer {};
    ggml_tensor* positions {}; // int32 [0, 1, ..., max_positions - 1], for RoPE
};

// Enough for SAME-L, which applies RoPE over the whole (unchunked) sequence: 17 tokens per
// latent, and up to 4096 latents (the medium model's sample_size).
static constexpr int32_t max_positions = 1 << 17;

// Returns a view of model.positions containing [0, n).
ggml_tensor* get_positions (ggml_context* ctx, const Model& model, int64_t n);

// `arena` is for scratch memory while loading (the weight upload buffers, at least 64 KB
// in one allocation), which is freed again before returning.
bool load_model (Model& model, Arena& arena, const char* gguf_path, const Model_Load_Options& options = {});
void free_model (Model& model);

// Returns nullptr (and prints an error) if the tensor doesn't exist.
ggml_tensor* get_weight (const Model& model, const char* name);

// The same with a formatted name, e.g. get_weight (model, arena, "{}.layers.{}.weight", prefix, 3).
// See arena_format() for the format. The name is formatted in scratch memory of `arena`,
// which is freed again.
template <typename... Args>
ggml_tensor* get_weight (const Model& model, Arena& arena, std::string_view format, Args&&... args)
{
    Arena_Scope scope { arena };
    return get_weight (model, arena_format (arena, format, std::forward<Args> (args)...).data());
}

// Hyperparameter lookups. These return the fallback if the key is missing, so callers
// should pass the default from the corresponding Python constructor. A key with the
// wrong type prints an error and also returns the fallback.
int32_t get_hparam_i32 (const Model& model, const char* key, int32_t fallback = 0);
float get_hparam_f32 (const Model& model, const char* key, float fallback = 0.0f);
bool get_hparam_bool (const Model& model, const char* key, bool fallback = false);
const char* get_hparam_str (const Model& model, const char* key, const char* fallback = "");

/**
 * Loads the weights under a prefix, e.g. Weight_Loader { model, arena, "decoder.layers.3" }.get ("transformers.{}.norm", 2)
 * gets "decoder.layers.3.transformers.2.norm". A tensor that get() can't find prints an error
 * and makes `success` false, so a loader can get() everything, and check `success` once.
 * The names are formatted in scratch memory of the arena, which is freed again.
 */
struct Weight_Loader
{
    const Model& model;
    Arena& arena;
    std::string_view prefix; // has to outlive the loader (a literal, or arena memory)
    bool success { true };

    template <typename... Args>
    ggml_tensor* get (std::string_view format, Args&&... args)
    {
        Arena_Scope scope { arena };
        auto* tensor = get_weight (model, arena_format (arena, "{}.{}", prefix, arena_format (arena, format, std::forward<Args> (args)...)).data());
        success &= tensor != nullptr;
        return tensor;
    }

    // A missing tensor is fine: nullptr, without an error
    template <typename... Args>
    ggml_tensor* find (std::string_view format, Args&&... args) const
    {
        Arena_Scope scope { arena };
        return ggml_get_tensor (model.weights, arena_format (arena, "{}.{}", prefix, arena_format (arena, format, std::forward<Args> (args)...)).data());
    }
};

/**
 * Reads hparams whose keys share a prefix: Hparam_Reader { model, arena, "sa3.model.diffusion.config" }.i32 ("depth", 12)
 * reads "sa3.model.diffusion.config.depth". The keys are formatted in scratch memory of the
 * arena, which is freed again after each read. The fallbacks are for missing keys, like the
 * getters above.
 */
struct Hparam_Reader
{
    const Model& model;
    Arena& arena;
    std::string_view prefix; // has to outlive the reader (a literal, or arena memory)

    // A reader for the keys under "<prefix>.<child>", e.g. reader.sub ("configs.{}", 2).
    // The new prefix stays in the arena.
    template <typename... Args>
    Hparam_Reader sub (std::string_view child_format, Args&&... args) const
    {
        return { model, arena, arena_format (arena, "{}.{}", prefix, arena_format (arena, child_format, std::forward<Args> (args)...)) };
    }

    bool has (std::string_view name) const;
    int32_t i32 (std::string_view name, int32_t fallback = 0) const;
    float f32 (std::string_view name, float fallback = 0.0f) const;
    bool boolean (std::string_view name, bool fallback = false) const;
    const char* str (std::string_view name, const char* fallback = "") const; // valid as long as the model

    // An int32 array, copied into (permanent) memory of the arena. Empty if missing.
    std::span<const int32_t> i32_array (std::string_view name) const;
};

/**
 * A compute graph under construction. The graph metadata (tensor structs, node lists)
 * lives in arena memory; tensor data is allocated on the backend by allocate_graph().
 *
 * Typical usage:
 *     auto graph = begin_graph (arena);
 *     auto* x = ggml_new_tensor_2d (graph.ctx, GGML_TYPE_F32, ...);
 *     ggml_set_input (x);
 *     auto* y = build_something (graph.ctx, ..., x);
 *     ggml_set_output (y);
 *     ggml_build_forward_expand (graph.cgraph, y);
 *     allocate_graph (model, graph);
 *     ggml_backend_tensor_set (x, ...);
 *     compute_graph (model, graph);
 *     ggml_backend_tensor_get (y, ...);
 *     end_graph (graph);
 */
struct Graph
{
    ggml_context* ctx {};
    ggml_cgraph* cgraph {};
};

static constexpr size_t default_graph_size = 8192;

// The arena's chunk size must be at least graph_metadata_bytes (max_nodes).
size_t graph_metadata_bytes (size_t max_nodes = default_graph_size);
Graph begin_graph (Arena& arena, size_t max_nodes = default_graph_size);
// The compute buffers only grow (when a graph needs more memory than any graph before it),
// so a graph that fits in what earlier graphs needed doesn't allocate any backend memory.
bool allocate_graph (Model& model, Graph& graph);
bool compute_graph (Model& model, Graph& graph);
void end_graph (Graph& graph);

// Runs a tiny graph on the GPU. After ~100 ms of idle, macOS powers the GPU down, and the next
// compute takes up to ~100 ms longer, so interactive apps can call this every ~250 ms while idle.
// Does nothing on the CPU. `arena` is for scratch memory.
bool keep_backend_awake (Model& model, Arena& arena);

// The graph's inputs are only valid for the compute right after they're set: the allocator
// reuses an input's memory for intermediate results once it's been read. Data that the graphs
// of several computes read (e.g. the DiT conditioning at every sampling step) goes in the state
// buffer instead.
//
// This puts the tensors of `ctx` (a no_alloc context) at the start of model.state_buffer,
// overwriting whatever was there, and grows the buffer first if they don't fit. Like the
// compute buffers, it only grows. There can be one set of state tensors at a time.
bool allocate_state_tensors (Model& model, ggml_context* ctx);

// The backend memory that's been allocated for computing so far (the compute buffers and the
// state buffer), in bytes. The weights aren't included.
size_t get_compute_memory (const Model& model);
} // namespace sa3
