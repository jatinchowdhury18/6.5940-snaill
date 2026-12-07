#pragma once

#include <sa3_same.h>

#include "latent_edit.h"

/**
 * Block-by-block streaming through a SAME autoencoder, with the GGML engine.
 *
 * The block size, lookahead, latent dim, etc all come from the model hyper-parameters.
 */
struct Same_Stream_Config
{
    int32_t sample_rate {};
    int32_t n_channels {};
    int32_t latent_dim {};
    int32_t block_samples {}; // the audio for one encoder chunk
    int32_t latents_per_block {};
    int32_t lookahead_samples {}; // how far the decoder's output conv reaches past a block

    int32_t latency_samples() const { return block_samples + lookahead_samples; }
};

struct Same_Stream
{
    // 64 MB chunks: enough for the graph metadata, and for the weight upload buffers while loading
    sa3::Arena arena { 1 << 26 };
    sa3::Model model {};
    Same_Stream_Config config {};
    const char* error {}; // why same_stream_load() failed (the engine prints more details to stderr)

    sa3::Graph graph {};
    ggml_tensor* audio_in {}; // ne = [block_samples, n_channels]
    ggml_tensor* prev_latents_in {}; // ne = [latents_per_block, latent_dim]
    ggml_tensor* latents_out {}; // ne = [latents_per_block, latent_dim]
    ggml_tensor* audio_out {}; // ne = [2 * block_samples, n_channels]

    std::span<float> prev_latents {}; // latents_per_block * latent_dim, in the arena

    // For edit_latents(): set before same_stream_process()
    Latent_Edit_Params edit_params {};
};

// Loads the model, builds the streaming graph, and calls same_stream_reset().
// On failure, sets stream.error and leaves nothing loaded.
bool same_stream_load (Same_Stream& stream, const char* gguf_path, bool use_gpu);
void same_stream_free (Same_Stream& stream);

// Back to the start of a stream of silence. Runs the graph once, which also warms up the backend
// (the first compute on the GPU compiles its pipelines).
bool same_stream_reset (Same_Stream& stream);

// in: n_channels pointers to block_samples samples, out: the same for the decoded audio
// (block_samples - lookahead_samples behind the input, see above).
bool same_stream_process (Same_Stream& stream, const float* const* in, float* const* out);
