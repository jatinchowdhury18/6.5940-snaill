#pragma once

#include <sa3_same.h>

#include "latent_edit.h"

/**
 * Block-by-block streaming through a SAME autoencoder, with the GGML engine.
 *
 * The block size, lookahead, latent dim, etc all come from the model hyper-parameters.
 *
 * Models whose chunks are self-contained (ours) stream one encoder chunk at a time: encode the
 * block, then decode the previous block's latents followed by these.
 *
 * Models with chunk midpoint shift (SAME-S) are "windowed": the second half of the layers runs on
 * chunks shifted by half a chunk, so every latent depends on the chunks next to it. Those stream
 * one latent at a time, encoding and decoding a window of whole chunks around it (see
 * same_stream.cpp). That only supports chunks of 2 latents, like SAME-S.
 */
struct Same_Stream_Config
{
    int32_t sample_rate {};
    int32_t n_channels {};
    int32_t latent_dim {};
    int32_t block_samples {}; // the audio for one encoder chunk
    int32_t latents_per_block {};
    int32_t lookahead_samples {}; // how far the output is behind the start of the block (past the block itself)
    bool windowed {}; // chunk midpoint shift (see above)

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
    ggml_tensor* audio_in {}; // ne = [block_samples, n_channels] (windowed: [encoder window, n_channels])
    ggml_tensor* prev_latents_in {}; // ne = [latents_per_block, latent_dim] (windowed: [decoder window, latent_dim])
    ggml_tensor* latents_out {}; // ne = [latents_per_block, latent_dim]
    ggml_tensor* audio_out {}; // ne = [2 * block_samples, n_channels] (windowed: [decoder window, n_channels])

    std::span<float> prev_latents {}; // latents_per_block * latent_dim, in the arena

    // Windowed only (see same_stream.cpp)
    ggml_tensor* encoder_pick_in {}; // ne = [encoder window latents, 1], one-hot: which latent of the encoder's window is the new one
    ggml_tensor* decoder_place_in {}; // ne = [decoder window latents, 1], one-hot: where the new latent goes in the decoder's window
    std::span<float> audio_history {}; // the last few blocks of input, [channel][sample]
    std::span<float> latent_history {}; // the last few latents, [latent][d]
    int64_t n_blocks {}; // since the start of the stream, for the chunk grid

    // For edit_latents(): set the params before same_stream_process()
    Latent_Edit_Params edit_params {};
    Latent_Edit_State edit_state {};
};

// Loads the model, builds the streaming graph, and calls same_stream_reset().
// On failure, sets stream.error and leaves nothing loaded.
bool same_stream_load (Same_Stream& stream, const char* gguf_path, bool use_gpu);
void same_stream_free (Same_Stream& stream);

// Back to the start of a stream of silence (and clears the latent edit's state). Runs the graph
// once, which also warms up the backend (the first compute on the GPU compiles its pipelines).
bool same_stream_reset (Same_Stream& stream);

// in: n_channels pointers to block_samples samples, out: the same for the decoded audio
// (block_samples - lookahead_samples behind the input, see above).
bool same_stream_process (Same_Stream& stream, const float* const* in, float* const* out);
