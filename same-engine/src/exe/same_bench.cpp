// Benchmarks one module of a SAME autoencoder: the decoder (latents -> audio, the default) or the
// encoder (audio -> latents).
//
// Usage: same_bench <model.gguf> [--module decoder|encoder] [--latents N] [--runs N] [--threads N]
//                   [--gpu] [--f16] [--weight-type TYPE] [--profile] [--input PATH] [--output PATH]
// --weight-type converts the matmul weights to any ggml type (e.g. q8_0, q4_0), like --f16.
// --input reads the input (audio [channels, samples] or latents [latent_dim, latents]) from a raw
// f32 file instead of using random values, and --output writes the output the same way, for checks
// against the reference.
//
// --profile syncs after every node (except the ones that don't compute anything, like views)
// and prints the time per op type. On GPU, every sync costs ~0.25 ms and the GPU never gets
// to overlap work, so the breakdown there is far off the real timings.
//
// Adapted from stable-audio-inference's sa3_bench (commit f005b9f), without the DiT and generate modules.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <string_view>

#include "sa3_random.h"
#include "sa3_same.h"

using namespace sa3;

namespace
{
using Clock = std::chrono::high_resolution_clock;

struct Op_Profile
{
    static constexpr int max_ops = GGML_OP_COUNT + GGML_UNARY_OP_COUNT + GGML_GLU_OP_COUNT;
    std::span<double> seconds {}; // max_ops of each, in the arena
    std::span<int32_t> counts {};
    Clock::time_point last {};

    static int op_index (const ggml_tensor* t)
    {
        if (t->op == GGML_OP_UNARY)
            return GGML_OP_COUNT + (int) ggml_get_unary_op (t);
        if (t->op == GGML_OP_GLU)
            return GGML_OP_COUNT + GGML_UNARY_OP_COUNT + (int) ggml_get_glu_op (t);
        return (int) t->op;
    }

    static const char* op_name (int index)
    {
        if (index >= GGML_OP_COUNT + GGML_UNARY_OP_COUNT)
            return ggml_glu_op_name ((ggml_glu_op) (index - GGML_OP_COUNT - GGML_UNARY_OP_COUNT));
        if (index >= GGML_OP_COUNT)
            return ggml_unary_op_name ((ggml_unary_op) (index - GGML_OP_COUNT));
        return ggml_op_name ((ggml_op) index);
    }

    // Nodes that don't compute anything (the same list as ggml's ggml_op_is_empty())
    static bool is_empty_op (ggml_op op)
    {
        return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_TRANSPOSE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE;
    }

    // Every other node is observed, so the time between callbacks is the time for that node
    static bool callback (ggml_tensor* t, bool ask, void* user_data)
    {
        auto& self = *(Op_Profile*) user_data;
        if (ask)
        {
            self.last = Clock::now();
            return ! is_empty_op (t->op);
        }
        const auto index = op_index (t);
        self.seconds[index] += std::chrono::duration<double> (Clock::now() - self.last).count();
        self.counts[index]++;
        return true;
    }

    void print (int32_t n_runs) const
    {
        double total = 0.0;
        for (auto s : seconds)
            total += s;
        std::printf ("\n%-16s %6s %10s %6s\n", "op", "count", "ms/run", "%");
        for (int i = 0; i < max_ops; ++i)
        {
            if (counts[i] == 0)
                continue;
            std::printf ("%-16s %6d %10.2f %5.1f%%\n", op_name (i), counts[i] / n_runs, seconds[i] * 1e3 / n_runs, 100.0 * seconds[i] / total);
        }
        std::printf ("%-16s %6s %10.2f\n", "total", "", total * 1e3 / n_runs);
    }
};

} // namespace

int main (int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf (stderr, "Usage: %s <model.gguf> [--module decoder|encoder] [--latents N] [--runs N] [--threads N] [--gpu] [--f16] [--weight-type TYPE] [--profile] [--input PATH] [--output PATH]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    int32_t n_latents = 32;
    int32_t n_runs = 10;
    Model_Load_Options options {};
    options.n_threads = (int32_t) std::min (std::thread::hardware_concurrency(), 8u);
    bool profile = false;
    const char* input_path = nullptr;
    const char* output_path = nullptr;
    std::string_view module = "decoder";
    for (int i = 2; i < argc; ++i)
    {
        if (std::strcmp (argv[i], "--latents") == 0 && i + 1 < argc)
            n_latents = std::atoi (argv[++i]);
        else if (std::strcmp (argv[i], "--runs") == 0 && i + 1 < argc)
            n_runs = std::atoi (argv[++i]);
        else if (std::strcmp (argv[i], "--threads") == 0 && i + 1 < argc)
            options.n_threads = std::atoi (argv[++i]);
        else if (std::strcmp (argv[i], "--gpu") == 0)
            options.use_gpu = true;
        else if (std::strcmp (argv[i], "--f16") == 0)
            options.matmul_weight_type = GGML_TYPE_F16;
        else if (std::strcmp (argv[i], "--weight-type") == 0 && i + 1 < argc)
        {
            const std::string_view name = argv[++i];
            for (int t = 0; t < GGML_TYPE_COUNT; ++t)
                if (ggml_get_type_traits ((ggml_type) t)->type_name != nullptr && name == ggml_type_name ((ggml_type) t))
                    options.matmul_weight_type = (ggml_type) t;
        }
        else if (std::strcmp (argv[i], "--module") == 0 && i + 1 < argc)
            module = argv[++i];
        else if (std::strcmp (argv[i], "--profile") == 0)
            profile = true;
        else if (std::strcmp (argv[i], "--input") == 0 && i + 1 < argc)
            input_path = argv[++i];
        else if (std::strcmp (argv[i], "--output") == 0 && i + 1 < argc)
            output_path = argv[++i];
    }
    Arena arena { 1 << 26 };
    Model model {};
    if (! load_model (model, arena, model_path, options))
        return 1;
    auto graph = begin_graph (arena);
    auto inputs = arena.make_initialized_span<ggml_tensor*> (8);
    int n_inputs = 0;
    auto add_input = [&] (ggml_tensor* t)
    {
        ggml_set_input (t);
        inputs[(size_t) n_inputs++] = t;
        return t;
    };

    // The values don't affect timing (t is in [0, 1] anyway)
    Random rng { 0 };
    auto random_data = [&] (int64_t size)
    {
        auto data = arena.make_span<float> (size);
        for (auto& x : data)
            x = (float) rng.uniform();
        return data;
    };

    const auto sample_rate = get_hparam_i32 (model, "sa3.sample_rate");
    int32_t downsampling_ratio {};
    ggml_tensor* output {};
    {
        const bool encode = module == "encoder";
        Same_Hparams hparams {};
        Same_Encoder encoder {};
        Same_Decoder decoder {};
        if (! load_same_hparams (hparams, arena, model)
            || (encode && ! load_same_encoder (encoder, arena, hparams, model))
            || (! encode && ! load_same_decoder (decoder, arena, hparams, model)))
            return 1;
        downsampling_ratio = hparams.downsampling_ratio;
        auto* input = add_input (encode
                                     ? ggml_new_tensor_2d (graph.ctx, GGML_TYPE_F32, (int64_t) n_latents * hparams.downsampling_ratio, hparams.audio_channels)
                                     : ggml_new_tensor_2d (graph.ctx, GGML_TYPE_F32, n_latents, hparams.latent_dim));
        output = encode ? build_same_encoder (graph.ctx, model, encoder, input)
                        : build_same_decoder (graph.ctx, model, decoder, input);
    }
    ggml_set_output (output);
    ggml_build_forward_expand (graph.cgraph, output);
    if (! allocate_graph (model, graph))
        return 1;

    // The inputs get set before every run, since the allocator reuses input memory for
    // intermediate results once they've been read.
    auto input_data = arena.make_initialized_span<std::span<float>> (8);
    for (int i = 0; i < n_inputs; ++i)
        input_data[(size_t) i] = random_data (ggml_nelements (inputs[(size_t) i]));
    if (input_path != nullptr)
    {
        auto* file = std::fopen (input_path, "rb");
        const auto n = input_data[0].size();
        const bool ok = file != nullptr && std::fread (input_data[0].data(), sizeof (float), n, file) == n;
        if (file != nullptr)
            std::fclose (file);
        if (! ok)
        {
            std::fprintf (stderr, "Couldn't read %zu floats from %s\n", n, input_path);
            return 1;
        }
    }
    auto set_inputs = [&]
    {
        for (int i = 0; i < n_inputs; ++i)
            ggml_backend_tensor_set (inputs[(size_t) i], input_data[(size_t) i].data(), 0, ggml_nbytes (inputs[(size_t) i]));
    };

    const auto audio_seconds = (double) n_latents * downsampling_ratio / sample_rate;
    std::printf ("%.*s, backend: %s, latents: %d (%.2f s of audio), graph nodes: %d\n",
                 (int) module.size(), module.data(), ggml_backend_name (model.backend), n_latents, audio_seconds,
                 ggml_graph_n_nodes (graph.cgraph));

    set_inputs();
    compute_graph (model, graph); // warm-up
    double total_s = 0.0, min_s = 1.0e9;
    for (int32_t run = 0; run < n_runs; ++run)
    {
        set_inputs();
        const auto t0 = Clock::now();
        if (! compute_graph (model, graph))
            return 1;
        const auto t = std::chrono::duration<double> (Clock::now() - t0).count();
        total_s += t;
        min_s = std::min (min_s, t);
    }

    const auto mean_s = total_s / n_runs;
    std::printf ("%.*s: mean %.1f ms, min %.1f ms, %.1fx real-time\n", (int) module.size(), module.data(), mean_s * 1e3, min_s * 1e3, audio_seconds / mean_s);

    if (output_path != nullptr)
    {
        auto data = arena.make_span<float> (ggml_nelements (output));
        ggml_backend_tensor_get (output, data.data(), 0, ggml_nbytes (output));
        auto* file = std::fopen (output_path, "wb");
        if (file == nullptr || std::fwrite (data.data(), sizeof (float), data.size(), file) != data.size())
        {
            std::fprintf (stderr, "Couldn't write %s\n", output_path);
            return 1;
        }
        std::fclose (file);
    }

    if (profile)
    {
        Op_Profile op_profile {
            .seconds = arena.make_initialized_span<double> (Op_Profile::max_ops),
            .counts = arena.make_initialized_span<int32_t> (Op_Profile::max_ops),
        };
        ggml_backend_sched_set_eval_callback (model.sched, Op_Profile::callback, &op_profile);
        for (int32_t run = 0; run < n_runs; ++run)
        {
            set_inputs();
            compute_graph (model, graph);
        }
        ggml_backend_sched_set_eval_callback (model.sched, nullptr, nullptr);
        op_profile.print (n_runs);
    }

    end_graph (graph);
    free_model (model);
    return 0;
}
