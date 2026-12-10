#include "sa3_model.h"

#include <algorithm>
#include <cstdio>
#include <string_view>

#include <ggml-cpu.h>

namespace sa3
{
namespace
{
bool seek_file (FILE* file, size_t offset)
{
#if SA3_WINDOWS
    return _fseeki64 (file, (__int64) offset, SEEK_SET) == 0;
#else
    return fseeko (file, (off_t) offset, SEEK_SET) == 0;
#endif
}

bool load_weights_data (Model& model, Arena& arena, const char* gguf_path)
{
    FILE* file = std::fopen (gguf_path, "rb");
    if (file == nullptr)
    {
        std::fprintf (stderr, "Failed to open %s\n", gguf_path);
        return false;
    }

    // Tensors stored in the file's type are read straight into the weights buffer on the CPU
    // backend. Otherwise (other backends, or converting to the matmul weight type) they go through
    // a staging buffer, one chunk at a time. Conversions work on whole rows, so it fits at least one.
    const bool is_host = ggml_backend_buffer_is_host (model.weights_buffer);
    size_t staging_size = 1 << 16;
    for (auto* t = ggml_get_first_tensor (model.weights); t != nullptr; t = ggml_get_next_tensor (model.weights, t))
        staging_size = std::max (staging_size, (size_t) t->ne[0] * sizeof (float));
    auto staging = arena.make_span<uint8_t> (staging_size, alignof (float));
    auto converted = arena.make_span<uint8_t> (staging_size, alignof (float));

    const auto data_offset = gguf_get_data_offset (model.gguf);
    const auto n_tensors = gguf_get_n_tensors (model.gguf);
    bool success = true;
    for (int64_t i = 0; i < n_tensors && success; ++i)
    {
        const char* name = gguf_get_tensor_name (model.gguf, i);
        auto* tensor = ggml_get_tensor (model.weights, name);
        const auto file_type = gguf_get_tensor_type (model.gguf, i);
        const bool convert = file_type == GGML_TYPE_F32 && tensor->type != GGML_TYPE_F32;
        const auto n_bytes = convert ? (size_t) ggml_nelements (tensor) * sizeof (float) : ggml_nbytes (tensor);
        const auto row_bytes = (size_t) tensor->ne[0] * sizeof (float);
        const auto chunk_size = convert ? staging_size / row_bytes * row_bytes : staging_size;

        success = seek_file (file, data_offset + gguf_get_tensor_offset (model.gguf, i));
        if (is_host && ! convert)
        {
            success = success && std::fread (tensor->data, 1, n_bytes, file) == n_bytes;
        }
        else
        {
            for (size_t offset = 0; offset < n_bytes && success; offset += chunk_size)
            {
                const auto chunk_bytes = std::min (chunk_size, n_bytes - offset);
                success = std::fread (staging.data(), 1, chunk_bytes, file) == chunk_bytes;
                if (! success)
                    break;
                if (convert)
                {
                    const auto first_row = (int64_t) (offset / row_bytes);
                    const auto n_rows = (int64_t) (chunk_bytes / row_bytes);
                    const auto converted_bytes = ggml_quantize_chunk (tensor->type, (const float*) staging.data(), converted.data(), 0, n_rows, tensor->ne[0], nullptr);
                    ggml_backend_tensor_set (tensor, converted.data(), (size_t) first_row * ggml_row_size (tensor->type, tensor->ne[0]), converted_bytes);
                }
                else
                {
                    ggml_backend_tensor_set (tensor, staging.data(), offset, chunk_bytes);
                }
            }
        }

        if (! success)
            std::fprintf (stderr, "Failed to read tensor data for %s\n", name);
    }

    std::fclose (file);
    return success;
}

bool create_constants (Model& model, Arena& arena)
{
    ggml_init_params params {};
    params.mem_size = ggml_tensor_overhead() * 4;
    params.no_alloc = true;
    model.constants = ggml_init (params);

    model.positions = ggml_new_tensor_1d (model.constants, GGML_TYPE_I32, max_positions);
    ggml_set_name (model.positions, "positions");

    model.constants_buffer = ggml_backend_alloc_ctx_tensors (model.constants, model.backend);
    if (model.constants_buffer == nullptr)
    {
        std::fprintf (stderr, "Failed to allocate constants buffer\n");
        return false;
    }

    // Upload in chunks through a small buffer.
    static constexpr int32_t chunk_size = 1024;
    static_assert (max_positions % chunk_size == 0);
    auto chunk = arena.make_span<int32_t> (chunk_size);
    for (int32_t start = 0; start < max_positions; start += chunk_size)
    {
        for (int32_t i = 0; i < chunk_size; ++i)
            chunk[(size_t) i] = start + i;
        ggml_backend_tensor_set (model.positions, chunk.data(), (size_t) start * sizeof (int32_t), chunk.size_bytes());
    }

    return true;
}

// Changes the type of matmul weights (2D tensors named "*.weight") before the weights buffer
// is allocated. load_weights_data() converts the data as it's uploaded.
bool set_matmul_weight_type (Model& model, ggml_type type)
{
    if (type == GGML_TYPE_F32)
        return true;
    if (ggml_quantize_requires_imatrix (type) || ggml_get_type_traits (type)->from_float_ref == nullptr)
    {
        std::fprintf (stderr, "Unsupported matmul weight type: %s\n", ggml_type_name (type));
        return false;
    }

    for (auto* tensor = ggml_get_first_tensor (model.weights); tensor != nullptr; tensor = ggml_get_next_tensor (model.weights, tensor))
    {
        const std::string_view name { ggml_get_name (tensor) };
        if (tensor->type != GGML_TYPE_F32 || ggml_n_dims (tensor) != 2 || ! name.ends_with (".weight") || tensor->ne[0] % ggml_blck_size (type) != 0)
            continue; // (rows that aren't whole blocks stay f32)

        tensor->type = type;
        tensor->nb[0] = ggml_type_size (type);
        for (int d = 1; d < GGML_MAX_DIMS; ++d)
            tensor->nb[d] = tensor->nb[d - 1] * (size_t) tensor->ne[d - 1];
    }
    return true;
}

bool create_sched (Model& model, Arena& arena, const Model_Load_Options& options)
{
    auto backends = arena.make_initialized_span<ggml_backend_t> (3);
    int n_backends = 0;

    if (ggml_backend_is_cpu (model.backend))
    {
        model.blas_backend = ggml_backend_init_by_name ("BLAS", nullptr); // (nullptr if ggml was built without one)
        if (model.blas_backend != nullptr)
            backends[n_backends++] = model.blas_backend;
    }

    if (! ggml_backend_is_cpu (model.backend))
    {
        backends[n_backends++] = model.backend;
        model.cpu_backend = ggml_backend_init_by_type (GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (model.cpu_backend == nullptr)
        {
            std::fprintf (stderr, "Failed to initialize the CPU backend\n");
            return false;
        }
        backends[n_backends++] = model.cpu_backend;
    }
    else
    {
        backends[n_backends++] = model.backend; // the CPU backend must come last
    }

    // The CPU backend's threads are started once, here. (Without a threadpool, ggml-cpu starts
    // and stops its threads for every compute.)
    auto* cpu_backend = model.cpu_backend != nullptr ? model.cpu_backend : model.backend;
    const auto n_threads = options.n_threads > 0 ? options.n_threads : GGML_DEFAULT_N_THREADS;
    auto* threadpool_params = arena.allocate_object<ggml_threadpool_params>();
    ggml_threadpool_params_init (threadpool_params, n_threads);
    threadpool_params->poll = 0;
    model.threadpool = ggml_threadpool_new (threadpool_params);
    if (model.threadpool == nullptr)
    {
        std::fprintf (stderr, "Failed to start the CPU threads\n");
        return false;
    }
    ggml_backend_cpu_set_n_threads (cpu_backend, n_threads);
    ggml_backend_cpu_set_threadpool (cpu_backend, model.threadpool);

    model.sched = ggml_backend_sched_new (backends.data(), nullptr, n_backends, default_graph_size, false, false);
    return model.sched != nullptr;
}

int64_t find_hparam (const Model& model, const char* key, gguf_type expected_type)
{
    // Missing keys are expected, since model_config.json leaves out anything that
    // uses the default value from the Python constructor.
    const auto key_id = gguf_find_key (model.gguf, key);
    if (key_id < 0)
        return -1;
    if (gguf_get_kv_type (model.gguf, key_id) != expected_type)
    {
        std::fprintf (stderr, "Hparam %s has type %s, expected %s\n",
                      key,
                      gguf_type_name (gguf_get_kv_type (model.gguf, key_id)),
                      gguf_type_name (expected_type));
        return -1;
    }
    return key_id;
}

// Copies an int32 array hparam into `out`. Returns the number of elements in the
// array (which may be larger than out.size()), or -1 if missing or the wrong type.
int32_t get_hparam_i32_array (const Model& model, const char* key, std::span<int32_t> out)
{
    const auto key_id = find_hparam (model, key, GGUF_TYPE_ARRAY);
    if (key_id < 0)
        return -1;
    if (gguf_get_arr_type (model.gguf, key_id) != GGUF_TYPE_INT32)
    {
        std::fprintf (stderr, "Hparam %s is not an int32 array\n", key);
        return -1;
    }

    const auto n = (int32_t) gguf_get_arr_n (model.gguf, key_id);
    const auto* data = (const int32_t*) gguf_get_arr_data (model.gguf, key_id);
    for (size_t i = 0; i < out.size() && i < (size_t) n; ++i)
        out[i] = data[i];
    return n;
}
} // namespace

bool load_model (Model& model, Arena& arena, const char* gguf_path, const Model_Load_Options& options)
{
    Arena_Scope scope { arena };
    gguf_init_params gguf_params {};
    gguf_params.no_alloc = true;
    gguf_params.ctx = &model.weights;
    model.gguf = gguf_init_from_file (gguf_path, gguf_params);
    if (model.gguf == nullptr)
    {
        std::fprintf (stderr, "Failed to load GGUF: %s\n", gguf_path);
        return false;
    }

    if (options.use_gpu)
    {
        model.backend = ggml_backend_init_by_type (GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (model.backend == nullptr) // (e.g. Vulkan reports an APU's GPU as an integrated GPU)
            model.backend = ggml_backend_init_by_type (GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        if (model.backend == nullptr)
            std::fprintf (stderr, "No GPU backend available, falling back to CPU\n");
    }
    if (model.backend == nullptr)
        model.backend = ggml_backend_init_by_type (GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (model.backend == nullptr)
    {
        std::fprintf (stderr, "Failed to initialize a ggml backend\n");
        free_model (model);
        return false;
    }

    if (! set_matmul_weight_type (model, options.matmul_weight_type))
    {
        free_model (model);
        return false;
    }

    model.weights_buffer = ggml_backend_alloc_ctx_tensors (model.weights, model.backend);
    if (model.weights_buffer == nullptr)
    {
        std::fprintf (stderr, "Failed to allocate weights buffer\n");
        free_model (model);
        return false;
    }
    ggml_backend_buffer_set_usage (model.weights_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (! load_weights_data (model, arena, gguf_path) || ! create_constants (model, arena))
    {
        free_model (model);
        return false;
    }

    if (! create_sched (model, arena, options))
    {
        std::fprintf (stderr, "Failed to create the backend scheduler\n");
        free_model (model);
        return false;
    }
    return true;
}

void free_model (Model& model)
{
    if (model.sched != nullptr)
        ggml_backend_sched_free (model.sched);
    ggml_backend_buffer_free (model.state_buffer);
    ggml_backend_buffer_free (model.constants_buffer);
    ggml_free (model.constants);
    ggml_backend_buffer_free (model.weights_buffer);
    ggml_backend_free (model.blas_backend);
    ggml_backend_free (model.cpu_backend);
    ggml_backend_free (model.backend);
    if (model.threadpool != nullptr)
        ggml_threadpool_free (model.threadpool); // (after the backend that uses it)
    ggml_free (model.weights);
    gguf_free (model.gguf);
    model = {};
}

ggml_tensor* get_weight (const Model& model, const char* name)
{
    auto* tensor = ggml_get_tensor (model.weights, name);
    if (tensor == nullptr)
        std::fprintf (stderr, "Missing weight: %s\n", name);
    return tensor;
}

ggml_tensor* get_positions (ggml_context* ctx, const Model& model, int64_t n)
{
    GGML_ASSERT (n <= max_positions);
    return ggml_view_1d (ctx, model.positions, n, 0);
}

int32_t get_hparam_i32 (const Model& model, const char* key, int32_t fallback)
{
    const auto key_id = find_hparam (model, key, GGUF_TYPE_INT32);
    return key_id < 0 ? fallback : gguf_get_val_i32 (model.gguf, key_id);
}

float get_hparam_f32 (const Model& model, const char* key, float fallback)
{
    // JSON doesn't distinguish 0 from 0.0, so float hparams may have been exported as ints
    const auto key_id = gguf_find_key (model.gguf, key);
    if (key_id >= 0 && gguf_get_kv_type (model.gguf, key_id) == GGUF_TYPE_INT32)
        return (float) gguf_get_val_i32 (model.gguf, key_id);

    const auto float_key_id = find_hparam (model, key, GGUF_TYPE_FLOAT32);
    return float_key_id < 0 ? fallback : gguf_get_val_f32 (model.gguf, float_key_id);
}

bool get_hparam_bool (const Model& model, const char* key, bool fallback)
{
    const auto key_id = find_hparam (model, key, GGUF_TYPE_BOOL);
    return key_id < 0 ? fallback : gguf_get_val_bool (model.gguf, key_id);
}

const char* get_hparam_str (const Model& model, const char* key, const char* fallback)
{
    const auto key_id = find_hparam (model, key, GGUF_TYPE_STRING);
    return key_id < 0 ? fallback : gguf_get_val_str (model.gguf, key_id);
}

bool Hparam_Reader::has (std::string_view name) const
{
    Arena_Scope scope { arena };
    return gguf_find_key (model.gguf, arena_format (arena, "{}.{}", prefix, name).data()) >= 0;
}

int32_t Hparam_Reader::i32 (std::string_view name, int32_t fallback) const
{
    Arena_Scope scope { arena };
    return get_hparam_i32 (model, arena_format (arena, "{}.{}", prefix, name).data(), fallback);
}

float Hparam_Reader::f32 (std::string_view name, float fallback) const
{
    Arena_Scope scope { arena };
    return get_hparam_f32 (model, arena_format (arena, "{}.{}", prefix, name).data(), fallback);
}

bool Hparam_Reader::boolean (std::string_view name, bool fallback) const
{
    Arena_Scope scope { arena };
    return get_hparam_bool (model, arena_format (arena, "{}.{}", prefix, name).data(), fallback);
}

const char* Hparam_Reader::str (std::string_view name, const char* fallback) const
{
    Arena_Scope scope { arena };
    return get_hparam_str (model, arena_format (arena, "{}.{}", prefix, name).data(), fallback);
}

std::span<const int32_t> Hparam_Reader::i32_array (std::string_view name) const
{
    int32_t n {};
    {
        Arena_Scope scope { arena };
        n = get_hparam_i32_array (model, arena_format (arena, "{}.{}", prefix, name).data(), {});
    }
    if (n < 0)
        return {};

    auto values = arena.make_span<int32_t> (n);
    Arena_Scope scope { arena };
    get_hparam_i32_array (model, arena_format (arena, "{}.{}", prefix, name).data(), values);
    return values;
}

size_t graph_metadata_bytes (size_t max_nodes)
{
    return ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom (max_nodes, false);
}

Graph begin_graph (Arena& arena, size_t max_nodes)
{
    ggml_init_params params {};
    params.mem_size = graph_metadata_bytes (max_nodes);
    params.mem_buffer = arena.allocate_bytes (params.mem_size, 64);
    params.no_alloc = true;

    Graph graph {};
    graph.ctx = ggml_init (params);
    graph.cgraph = ggml_new_graph_custom (graph.ctx, max_nodes, false);
    return graph;
}

bool allocate_graph (Model& model, Graph& graph)
{
    ggml_backend_sched_reset (model.sched);
    if (! ggml_backend_sched_alloc_graph (model.sched, graph.cgraph))
    {
        std::fprintf (stderr, "Failed to allocate compute graph\n");
        return false;
    }
    return true;
}

bool compute_graph (Model& model, Graph& graph)
{
    if (model.skip_compute)
        return true;

    const auto status = ggml_backend_sched_graph_compute (model.sched, graph.cgraph);
    if (status != GGML_STATUS_SUCCESS)
    {
        std::fprintf (stderr, "Graph compute failed: %s\n", ggml_status_to_string (status));
        return false;
    }
    return true;
}

void end_graph (Graph& graph)
{
    // The metadata memory belongs to the arena, so this only frees the context struct.
    ggml_free (graph.ctx);
    graph = {};
}

bool keep_backend_awake (Model& model, Arena& arena)
{
    if (ggml_backend_is_cpu (model.backend) || model.skip_compute)
        return true;

    ggml_tensor* weight {}; // any f32 tensor that's on the backend already
    for (auto* t = ggml_get_first_tensor (model.weights); t != nullptr && weight == nullptr; t = ggml_get_next_tensor (model.weights, t))
        if (t->type == GGML_TYPE_F32)
            weight = t;
    if (weight == nullptr)
        return true;

    Arena_Scope scope { arena };
    auto graph = begin_graph (arena, 8);
    auto* output = ggml_scale (graph.ctx, ggml_view_1d (graph.ctx, weight, std::min<int64_t> (ggml_nelements (weight), 64), 0), 1.0f);
    ggml_set_output (output);
    ggml_build_forward_expand (graph.cgraph, output);
    const bool success = allocate_graph (model, graph) && compute_graph (model, graph);
    end_graph (graph);
    return success;
}

bool allocate_state_tensors (Model& model, ggml_context* ctx)
{
    auto* buffer_type = ggml_backend_get_default_buffer_type (model.backend);
    const auto size = ggml_backend_alloc_ctx_tensors_from_buft_size (ctx, buffer_type);
    if (size == 0)
        return true;

    if (model.state_buffer == nullptr || ggml_backend_buffer_get_size (model.state_buffer) < size)
    {
        ggml_backend_buffer_free (model.state_buffer);
        model.state_buffer = ggml_backend_buft_alloc_buffer (buffer_type, size);
        if (model.state_buffer == nullptr)
        {
            std::fprintf (stderr, "Failed to allocate the state buffer (%zu bytes)\n", size);
            return false;
        }
    }

    // (the same padding as ggml_backend_alloc_ctx_tensors_from_buft_size(), so they fit)
    auto allocator = ggml_tallocr_new (model.state_buffer);
    for (auto* tensor = ggml_get_first_tensor (ctx); tensor != nullptr; tensor = ggml_get_next_tensor (ctx, tensor))
    {
        if (tensor->data == nullptr && tensor->view_src == nullptr && ggml_tallocr_alloc (&allocator, tensor) != GGML_STATUS_SUCCESS)
            return false;
    }
    return true;
}

size_t get_compute_memory (const Model& model)
{
    size_t bytes = model.state_buffer != nullptr ? ggml_backend_buffer_get_size (model.state_buffer) : 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends (model.sched); ++i)
        bytes += ggml_backend_sched_get_buffer_size (model.sched, ggml_backend_sched_get_backend (model.sched, i));
    return bytes;
}
} // namespace sa3
