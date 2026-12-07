#include "same_stream.h"

#include <algorithm>
#include <thread>

using namespace sa3;

namespace
{
bool fail (Same_Stream& stream, const char* error)
{
    same_stream_free (stream);
    stream.error = error;
    return false;
}

// Fills in the streaming config from the model, or returns why the model can't be streamed this way.
const char* get_stream_config (Same_Stream_Config& config, const Same_Hparams& hparams, const Same_Encoder& encoder, const Same_Decoder& decoder)
{
    if (hparams.encoder.n_blocks != 1 || hparams.decoder.n_blocks != 1)
        return "Only models with one encoder block and one decoder block are supported";

    const auto& enc = encoder.blocks[0];
    const auto& dec = decoder.blocks[0];
    if (enc.sliding_window || dec.sliding_window)
        return "Sliding window attention isn't supported";
    if (enc.chunk_midpoint_shift || dec.chunk_midpoint_shift)
        return "Chunk midpoint shift isn't supported yet (the shifted chunks straddle the blocks)";
    if (enc.mapping_w != nullptr && enc.mapping_w->ne[0] != 1)
        return "The encoder's mapping conv has to be pointwise";

    config.sample_rate = hparams.sample_rate;
    config.n_channels = hparams.audio_channels;
    config.latent_dim = hparams.latent_dim;

    // The encoder's chunks are in patches (its input tokens)
    config.block_samples = enc.chunk_size * hparams.patch_size;
    if (config.block_samples % hparams.downsampling_ratio != 0)
        return "The encoder's chunks have to be a whole number of latents";
    config.latents_per_block = config.block_samples / hparams.downsampling_ratio;

    // The decoder's chunks are in patches too (its output tokens), with one latent per stride patches
    const auto decoder_chunk_latents = dec.chunk_size / dec.stride;
    if (config.latents_per_block % decoder_chunk_latents != 0)
        return "The decoder's chunks have to line up with the encoder's";

    // The mapping conv after the decoder's transformers runs over patches, and is the only part
    // of the model that reaches across a chunk edge
    const auto kernel = dec.mapping_w != nullptr ? (int32_t) dec.mapping_w->ne[0] : 1;
    config.lookahead_samples = (kernel / 2) * hparams.patch_size;
    if (config.lookahead_samples > config.block_samples)
        return "The decoder's output conv reaches more than a block ahead";

    return nullptr;
}

// edit_latents() as a ggml custom op. The Metal backend doesn't have custom ops, so the scheduler
// runs this one on the CPU backend, and copies the latents over and back.
void edit_latents_op (ggml_tensor* dst, const ggml_tensor* latents, int ith, int nth, void* user_data)
{
    (void) ith;
    (void) nth; // (one task)
    const auto& stream = *(const Same_Stream*) user_data;
    const auto n = (size_t) ggml_nelements (dst);
    std::copy_n ((const float*) latents->data, n, (float*) dst->data);
    edit_latents ({ (float*) dst->data, n }, (int32_t) dst->ne[0], (int32_t) dst->ne[1], stream.edit_params);
}

// Builds and allocates the graph. Returns why it failed, or nullptr.
const char* build_graph (Same_Stream& stream, const Same_Encoder& encoder, const Same_Decoder& decoder)
{
    const auto& config = stream.config;
    stream.graph = begin_graph (stream.arena);
    auto* ctx = stream.graph.ctx;

    stream.audio_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, config.block_samples, config.n_channels);
    stream.prev_latents_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, config.latents_per_block, config.latent_dim);
    ggml_set_input (stream.audio_in);
    ggml_set_input (stream.prev_latents_in);

    auto* latents = build_same_encoder (ctx, stream.model, encoder, stream.audio_in);
    if (! ggml_is_contiguous (latents))
        latents = ggml_cont (ctx, latents);
    latents = ggml_map_custom1 (ctx, latents, edit_latents_op, 1, &stream);
    auto* audio = build_same_decoder (ctx, stream.model, decoder, ggml_concat (ctx, stream.prev_latents_in, latents, 0));
    if (! ggml_is_contiguous (audio))
        audio = ggml_cont (ctx, audio);

    if (latents->ne[0] != config.latents_per_block || latents->ne[1] != config.latent_dim
        || audio->ne[0] < 2 * (int64_t) config.block_samples || audio->ne[1] != config.n_channels)
        return "The streaming graph has unexpected shapes";

    stream.latents_out = latents;
    stream.audio_out = audio;
    ggml_set_output (stream.latents_out);
    ggml_set_output (stream.audio_out);
    ggml_build_forward_expand (stream.graph.cgraph, stream.latents_out);
    ggml_build_forward_expand (stream.graph.cgraph, stream.audio_out);

    if (! allocate_graph (stream.model, stream.graph))
        return "Couldn't allocate the streaming graph";

    return nullptr;
}
} // namespace

bool same_stream_load (Same_Stream& stream, const char* gguf_path, bool use_gpu)
{
    same_stream_free (stream);

    Model_Load_Options options {};
    options.use_gpu = use_gpu;
    options.n_threads = (int32_t) std::min (std::thread::hardware_concurrency(), 8u); // (CPU backend only)
    if (! load_model (stream.model, stream.arena, gguf_path, options))
        return fail (stream, "Couldn't load the model");

    Same_Hparams hparams {};
    Same_Encoder encoder {};
    Same_Decoder decoder {};
    if (! load_same_hparams (hparams, stream.arena, stream.model)
        || ! load_same_encoder (encoder, stream.arena, hparams, stream.model)
        || ! load_same_decoder (decoder, stream.arena, hparams, stream.model))
        return fail (stream, "Couldn't load the SAME autoencoder from the model");

    if (const auto* error = get_stream_config (stream.config, hparams, encoder, decoder))
        return fail (stream, error);

    if (const auto* error = build_graph (stream, encoder, decoder))
        return fail (stream, error);

    stream.prev_latents = stream.arena.make_span<float> ((size_t) stream.config.latents_per_block * stream.config.latent_dim);

    if (! same_stream_reset (stream))
        return fail (stream, "Couldn't run the model");

    return true;
}

void same_stream_free (Same_Stream& stream)
{
    if (stream.graph.ctx != nullptr)
        end_graph (stream.graph);
    if (stream.model.gguf != nullptr)
        free_model (stream.model);

    stream.config = {};
    stream.error = nullptr;
    stream.audio_in = stream.prev_latents_in = stream.latents_out = stream.audio_out = nullptr;
    stream.prev_latents = {};
    stream.arena.restore_checkpoint ({ .chunk = stream.arena.head, .bytes_used = 0 });
}

bool same_stream_reset (Same_Stream& stream)
{
    const auto& config = stream.config;

    // A run on silence, with zeros for the previous latents, leaves the latents of silence as the
    // previous latents for the first real block (as if the stream started after some silence)
    std::fill (stream.prev_latents.begin(), stream.prev_latents.end(), 0.0f);

    Arena_Scope scope { stream.arena };
    auto silence = stream.arena.make_span<float> ((size_t) config.block_samples * config.n_channels);
    auto output = stream.arena.make_span<float> (silence.size());
    std::fill (silence.begin(), silence.end(), 0.0f);

    auto in = stream.arena.make_span<const float*> (config.n_channels);
    auto out = stream.arena.make_span<float*> (config.n_channels);
    for (int32_t c = 0; c < config.n_channels; ++c)
    {
        in[(size_t) c] = silence.data() + (size_t) c * config.block_samples;
        out[(size_t) c] = output.data() + (size_t) c * config.block_samples;
    }
    return same_stream_process (stream, in.data(), out.data());
}

bool same_stream_process (Same_Stream& stream, const float* const* in, float* const* out)
{
    const auto& config = stream.config;

    // The inputs have to be set before every compute, since the allocator reuses their memory
    const auto block_bytes = (size_t) config.block_samples * sizeof (float);
    for (int32_t c = 0; c < config.n_channels; ++c)
        ggml_backend_tensor_set (stream.audio_in, in[c], (size_t) c * stream.audio_in->nb[1], block_bytes);
    ggml_backend_tensor_set (stream.prev_latents_in, stream.prev_latents.data(), 0, ggml_nbytes (stream.prev_latents_in));

    if (! compute_graph (stream.model, stream.graph))
        return false;

    ggml_backend_tensor_get (stream.latents_out, stream.prev_latents.data(), 0, ggml_nbytes (stream.latents_out));
    const auto start_bytes = (size_t) (config.block_samples - config.lookahead_samples) * sizeof (float);
    for (int32_t c = 0; c < config.n_channels; ++c)
        ggml_backend_tensor_get (stream.audio_out, out[c], (size_t) c * stream.audio_out->nb[1] + start_bytes, block_bytes);

    return true;
}
