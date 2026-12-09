#include "same_stream.h"

#include <algorithm>
#include <thread>

using namespace sa3;

namespace
{
/*
 * Windowed streaming (chunk midpoint shift, SAME-S). With chunks of 2 latents, the first half of
 * the layers runs on chunks [2m, 2m + 1] and the second half on shifted chunks [2m + 1, 2m + 2]
 * (counting in latents, from the start of the stream). So in the encoder, latent j depends on the
 * audio of latents j - 2 to j + 1 if j is even, and j - 1 to j + 2 if it's odd. The decoder's
 * audio for latent j depends on the same range of latents (plus the output conv's patch).
 *
 * The engine runs a window of whole chunks, with the shifted chunks at its two ends padded by
 * repeating the window's first and last half-chunks. That only changes the second-half layers'
 * outputs for the window's first and last latents, so everything else in the window is exact, as
 * long as the window starts on the chunk grid.
 *
 * Each block is one latent of audio. When block k has arrived:
 *   - encode a window of 4 latents of audio: [k - 3, k] if k is odd, [k - 4, k - 1] if it's even.
 *     Latent e = k - 2 is exact in it (at index 1 or 2), and it's the newest latent that can be
 *   - decode a window of 8 latents, from w0 = e - 5 (e odd) or e - 6 (e even): the history, then
 *     latent e (at index 5 or 6), then zeros. The audio for latents e - 3 and e - 2 is exact (it
 *     depends on latents up to e), so output [(e - 2) * L - la, (e - 1) * L - la), with
 *     L = samples per latent and la = the output conv's lookahead
 * which is 4 * L + la behind the start of block k, for 5 * L + la of latency (470.2 ms for SAME-S).
 */
constexpr int32_t windowed_encoder_latents = 4;
constexpr int32_t windowed_decoder_latents = 8;
constexpr int32_t windowed_audio_blocks = 5; // blocks k - 4 to k
constexpr int32_t windowed_latent_history = 7; // latents e - 7 to e - 1
constexpr int32_t windowed_delay_latents = 4;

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
    if (enc.chunk_midpoint_shift != dec.chunk_midpoint_shift)
        return "Chunk midpoint shift has to be in both the encoder and the decoder, or neither";
    if (enc.mapping_w != nullptr && enc.mapping_w->ne[0] != 1)
        return "The encoder's mapping conv has to be pointwise";

    config.sample_rate = hparams.sample_rate;
    config.n_channels = hparams.audio_channels;
    config.latent_dim = hparams.latent_dim;

    // The mapping conv after the decoder's transformers runs over patches, and is the only part
    // of the model that reaches across a chunk edge (without chunk midpoint shift)
    const auto kernel = dec.mapping_w != nullptr ? (int32_t) dec.mapping_w->ne[0] : 1;
    const auto conv_lookahead = (kernel / 2) * hparams.patch_size;

    if (enc.chunk_midpoint_shift)
    {
        if (enc.chunk_size * hparams.patch_size != 2 * hparams.downsampling_ratio || dec.chunk_size != 2 * dec.stride)
            return "Chunk midpoint shift is only supported with chunks of 2 latents";
        if (conv_lookahead > hparams.downsampling_ratio)
            return "The decoder's output conv reaches more than a latent ahead";
        config.windowed = true;
        config.block_samples = hparams.downsampling_ratio;
        config.latents_per_block = 1;
        config.lookahead_samples = windowed_delay_latents * hparams.downsampling_ratio + conv_lookahead;
        return nullptr;
    }

    // The encoder's chunks are in patches (its input tokens)
    config.block_samples = enc.chunk_size * hparams.patch_size;
    if (config.block_samples % hparams.downsampling_ratio != 0)
        return "The encoder's chunks have to be a whole number of latents";
    config.latents_per_block = config.block_samples / hparams.downsampling_ratio;

    // The decoder's chunks are in patches too (its output tokens), with one latent per stride patches
    const auto decoder_chunk_latents = dec.chunk_size / dec.stride;
    if (config.latents_per_block % decoder_chunk_latents != 0)
        return "The decoder's chunks have to line up with the encoder's";

    config.lookahead_samples = conv_lookahead;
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
    auto& stream = *(Same_Stream*) user_data;
    const auto n = (size_t) ggml_nelements (dst);
    std::copy_n ((const float*) latents->data, n, (float*) dst->data);
    edit_latents ({ (float*) dst->data, n }, (int32_t) dst->ne[0], (int32_t) dst->ne[1], stream.edit_params, stream.edit_state);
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

// The same for windowed streaming (see the top of the file). Which latent of the encoder's window
// is the new one, and where it goes in the decoder's, alternate from block to block, so they're
// one-hot inputs (rather than two graphs, see same_stream.h).
const char* build_windowed_graph (Same_Stream& stream, const Same_Encoder& encoder, const Same_Decoder& decoder)
{
    const auto& config = stream.config;
    stream.graph = begin_graph (stream.arena);
    auto* ctx = stream.graph.ctx;

    stream.audio_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, windowed_encoder_latents * config.block_samples, config.n_channels);
    stream.encoder_pick_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, windowed_encoder_latents, 1);
    stream.prev_latents_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, windowed_decoder_latents, config.latent_dim);
    stream.decoder_place_in = ggml_new_tensor_2d (ctx, GGML_TYPE_F32, windowed_decoder_latents, 1);
    for (auto* input : { stream.audio_in, stream.encoder_pick_in, stream.prev_latents_in, stream.decoder_place_in })
        ggml_set_input (input);

    auto* window_latents = build_same_encoder (ctx, stream.model, encoder, stream.audio_in);
    if (window_latents->ne[0] != windowed_encoder_latents || window_latents->ne[1] != config.latent_dim)
        return "The streaming graph has unexpected shapes";

    // [window, latent_dim] -> [1, latent_dim]
    auto* latent = ggml_sum_rows (ctx, ggml_mul (ctx, window_latents, stream.encoder_pick_in));
    latent = ggml_map_custom1 (ctx, ggml_cont (ctx, latent), edit_latents_op, 1, &stream);

    // The decoder's window, with the new latent in its place (zeros there in prev_latents_in)
    auto* placed = ggml_mul (ctx, ggml_repeat_4d (ctx, latent, windowed_decoder_latents, config.latent_dim, 1, 1), stream.decoder_place_in);
    auto* audio = build_same_decoder (ctx, stream.model, decoder, ggml_add (ctx, stream.prev_latents_in, placed));
    if (! ggml_is_contiguous (audio))
        audio = ggml_cont (ctx, audio);
    if (audio->ne[0] != windowed_decoder_latents * (int64_t) config.block_samples || audio->ne[1] != config.n_channels)
        return "The streaming graph has unexpected shapes";

    stream.latents_out = latent;
    stream.audio_out = audio;
    ggml_set_output (stream.latents_out);
    ggml_set_output (stream.audio_out);
    ggml_build_forward_expand (stream.graph.cgraph, stream.latents_out);
    ggml_build_forward_expand (stream.graph.cgraph, stream.audio_out);

    if (! allocate_graph (stream.model, stream.graph))
        return "Couldn't allocate the streaming graph";

    return nullptr;
}

bool windowed_process (Same_Stream& stream, const float* const* in, float* const* out)
{
    const auto& config = stream.config;
    const auto block = (size_t) config.block_samples;
    const auto dim = (size_t) config.latent_dim;
    Arena_Scope scope { stream.arena };

    // Blocks k - 4 to k
    for (int32_t c = 0; c < config.n_channels; ++c)
    {
        auto* history = stream.audio_history.data() + (size_t) c * windowed_audio_blocks * block;
        std::copy (history + block, history + windowed_audio_blocks * block, history);
        std::copy_n (in[c], block, history + (windowed_audio_blocks - 1) * block);
    }

    // The new latent is e = k - 2, which has the same parity as k
    const auto odd = (stream.n_blocks & 1) != 0;

    // The encoder's window starts at block k - 3 (odd) or k - 4 (even), and e is at 1 or 2 in it
    const auto encoder_start = (size_t) (odd ? 1 : 0) * block;
    for (int32_t c = 0; c < config.n_channels; ++c)
        ggml_backend_tensor_set (stream.audio_in,
                                 stream.audio_history.data() + (size_t) c * windowed_audio_blocks * block + encoder_start,
                                 (size_t) c * stream.audio_in->nb[1],
                                 windowed_encoder_latents * block * sizeof (float));
    float pick[windowed_encoder_latents] {};
    pick[odd ? 1 : 2] = 1.0f;
    ggml_backend_tensor_set (stream.encoder_pick_in, pick, 0, sizeof (pick));

    // The decoder's window starts at w0 = e - 5 (odd) or e - 6 (even), and the history is e - 7 to e - 1
    const auto place = odd ? 5 : 6;
    const auto history_offset = windowed_latent_history - place; // the history's index for the window's first latent
    auto window = stream.arena.make_span<float> ((size_t) windowed_decoder_latents * dim);
    std::fill (window.begin(), window.end(), 0.0f);
    for (int32_t t = 0; t < place; ++t)
        for (size_t d = 0; d < dim; ++d)
            window[d * windowed_decoder_latents + (size_t) t] = stream.latent_history[(size_t) (history_offset + t) * dim + d];
    ggml_backend_tensor_set (stream.prev_latents_in, window.data(), 0, window.size() * sizeof (float));
    float placement[windowed_decoder_latents] {};
    placement[place] = 1.0f;
    ggml_backend_tensor_set (stream.decoder_place_in, placement, 0, sizeof (placement));

    if (! compute_graph (stream.model, stream.graph))
        return false;

    // Latent e goes into the history
    std::copy (stream.latent_history.begin() + (ptrdiff_t) dim, stream.latent_history.end(), stream.latent_history.begin());
    ggml_backend_tensor_get (stream.latents_out, stream.latent_history.data() + (windowed_latent_history - 1) * dim, 0, dim * sizeof (float));

    // The audio from (e - 2) * L - la, which is at (e - 2 - w0) * L - la in the window
    const auto conv_lookahead = (size_t) config.lookahead_samples - windowed_delay_latents * block;
    const auto start_bytes = ((size_t) (place - 2) * block - conv_lookahead) * sizeof (float);
    for (int32_t c = 0; c < config.n_channels; ++c)
        ggml_backend_tensor_get (stream.audio_out, out[c], (size_t) c * stream.audio_out->nb[1] + start_bytes, block * sizeof (float));

    stream.n_blocks++;
    return true;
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

    if (const auto* error = stream.config.windowed ? build_windowed_graph (stream, encoder, decoder) : build_graph (stream, encoder, decoder))
        return fail (stream, error);

    stream.prev_latents = stream.arena.make_span<float> ((size_t) stream.config.latents_per_block * stream.config.latent_dim);
    if (stream.config.windowed)
    {
        stream.audio_history = stream.arena.make_span<float> ((size_t) windowed_audio_blocks * stream.config.block_samples * stream.config.n_channels);
        stream.latent_history = stream.arena.make_span<float> ((size_t) windowed_latent_history * stream.config.latent_dim);
    }
    latent_edit_prepare (stream.edit_state,
                         stream.config.latent_dim,
                         1000.0f * (float) stream.config.block_samples / (float) (stream.config.latents_per_block * stream.config.sample_rate));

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
    stream.encoder_pick_in = stream.decoder_place_in = nullptr;
    stream.prev_latents = stream.audio_history = stream.latent_history = {};
    stream.n_blocks = 0;
    stream.arena.restore_checkpoint ({ .chunk = stream.arena.head, .bytes_used = 0 });
}

bool same_stream_reset (Same_Stream& stream)
{
    const auto& config = stream.config;

    // A run on silence, with zeros for the previous latents, leaves the latents of silence as the
    // previous latents for the first real block (as if the stream started after some silence).
    // Windowed, it takes enough blocks to fill the latent history (an even number, so the first
    // real block starts a chunk).
    std::fill (stream.prev_latents.begin(), stream.prev_latents.end(), 0.0f);
    std::fill (stream.audio_history.begin(), stream.audio_history.end(), 0.0f);
    std::fill (stream.latent_history.begin(), stream.latent_history.end(), 0.0f);
    stream.n_blocks = 0;
    const auto n_runs = config.windowed ? windowed_latent_history + 1 : 1;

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

    // (with the effects off, so the previous latents are the silence's own)
    const auto params = stream.edit_params;
    stream.edit_params = {};
    auto ok = true;
    for (int32_t i = 0; i < n_runs && ok; ++i)
        ok = same_stream_process (stream, in.data(), out.data());
    stream.edit_params = params;
    latent_edit_reset (stream.edit_state);
    return ok;
}

bool same_stream_process (Same_Stream& stream, const float* const* in, float* const* out)
{
    const auto& config = stream.config;
    if (config.windowed)
        return windowed_process (stream, in, out);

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
