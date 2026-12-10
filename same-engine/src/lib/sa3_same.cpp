#include "sa3_same.h"

#include <cstdio>
#include <string_view>

namespace sa3
{
namespace
{
// Standalone autoencoder checkpoints (SAME-S) have the autoencoder config at "sa3.model",
// and full Stable Audio 3 checkpoints nest it under "sa3.model.pretransform.config"
// (the outer pretransform's type is "autoencoder", the inner one is "patched").
const char* autoencoder_prefix (const Model& model)
{
    return std::string_view { get_hparam_str (model, "sa3.model.pretransform.type") } == "autoencoder"
               ? "sa3.model.pretransform.config"
               : "sa3.model";
}

// `autoencoder` reads the autoencoder's hparams, and `side` is "encoder" or "decoder"
bool load_same_config (Same_Config& config, const Hparam_Reader& autoencoder, std::string_view side, std::string_view channels_key)
{
    const auto reader = autoencoder.sub ("{}.config", side);

    // Fallbacks are the defaults from SAMEEncoder/SAMEDecoder/TransformerResamplingBlock
    config.in_out_channels = reader.i32 (channels_key, 2);
    config.channels = reader.i32 ("channels", 128);
    config.latent_dim = reader.i32 ("latent_dim", 32);
    config.c_mults = reader.i32_array ("c_mults");
    config.strides = reader.i32_array ("strides");
    config.transformer_depths = reader.i32_array ("transformer_depths");
    config.n_blocks = (int32_t) config.c_mults.size();
    config.dim_heads = reader.i32 ("dim_heads", 128);
    config.chunk_size = reader.i32 ("chunk_size", 128);
    config.chunk_midpoint_shift = reader.boolean ("chunk_midpoint_shift", false);
    config.differential = reader.boolean ("differential", true);
    config.dyt = reader.boolean ("dyt", true);
    config.conv_mapping = reader.boolean ("conv_mapping", false);
    config.mask_noise = reader.f32 ("mask_noise", 0.0f);
    config.sliding_window = reader.i32_array ("sliding_window");
    config.sinusoidal_blocks = reader.i32_array ("sinusoidal_blocks");

    if (config.n_blocks < 1 || config.strides.size() != config.c_mults.size() || config.transformer_depths.size() != config.c_mults.size()
        || (! config.sinusoidal_blocks.empty() && config.sinusoidal_blocks.size() != config.c_mults.size()))
    {
        std::fprintf (stderr, "Invalid SAME %.*s config: %d blocks (%zu strides, %zu depths, %zu sinusoidal_blocks)\n",
                      (int) side.size(), side.data(), config.n_blocks, config.strides.size(), config.transformer_depths.size(), config.sinusoidal_blocks.size());
        return false;
    }
    if (! config.sliding_window.empty() && (config.sliding_window.size() != 2 || config.sliding_window[0] < 0 || config.sliding_window[1] < 0))
    {
        std::fprintf (stderr, "Invalid SAME %.*s config: sliding_window has to be [left, right]\n", (int) side.size(), side.data());
        return false;
    }

    return config.channels > 0 && config.latent_dim > 0 && config.dim_heads > 0;
}

// The block's layers stay in the arena, so don't call this in an Arena_Scope that's freed afterwards.
// `config_index` is the block's index in the config arrays
bool load_resampling_block (Same_Resampling_Block& block,
                            Arena& arena,
                            const Model& model,
                            std::string_view prefix,
                            const Same_Config& config,
                            bool encoder,
                            size_t config_index)
{
    const auto stride = config.strides[config_index];
    const auto n_layers = config.transformer_depths[config_index];
    const bool sliding_window = ! config.sliding_window.empty();
    if (n_layers < 1)
    {
        std::fprintf (stderr, "%.*s: unsupported transformer depth %d\n", (int) prefix.size(), prefix.data(), n_layers);
        return false;
    }
    if (! sliding_window && config.chunk_size % stride != 0)
    {
        std::fprintf (stderr, "%.*s: stride %d must divide chunk size %d\n", (int) prefix.size(), prefix.data(), stride, config.chunk_size);
        return false;
    }

    block.stride = stride;
    block.input_seg_size = encoder ? stride : 1;
    block.output_seg_size = encoder ? 1 : stride;
    block.chunk_size = config.chunk_size;
    block.chunk_midpoint_shift = config.chunk_midpoint_shift && ! sliding_window;
    block.sliding_window = sliding_window;
    if (sliding_window)
    {
        block.window_left = config.sliding_window[0] * (stride + 1);
        block.window_right = config.sliding_window[1] * (stride + 1);
    }
    block.n_layers = n_layers;
    block.layers = arena.make_initialized_span<Transformer_Block> (n_layers);

    // TransformerResamplingBlock: layer i is sinusoidal if (depth - i) < sinusoidal_blocks
    const auto sinusoidal_blocks = config.sinusoidal_blocks.empty() ? 0 : config.sinusoidal_blocks[config_index];
    for (int32_t i = 0; i < n_layers; ++i)
    {
        Arena_Scope scope { arena }; // load_transformer_block() doesn't keep anything in the arena
        const bool sinusoidal = n_layers - i < sinusoidal_blocks;
        if (! load_transformer_block (block.layers[(size_t) i], arena, model, arena_format (arena, "{}.transformers.{}", prefix, i), config.dim_heads, sinusoidal))
            return false;
    }

    Weight_Loader loader { model, arena, prefix };
    block.new_tokens = loader.get ("new_tokens");

    // The mapping is an Identity when the channel count doesn't change
    block.mapping_w = loader.find ("mapping.weight");
    block.mapping_b = loader.find ("mapping.bias");
    if (encoder)
    {
        block.shortcut_w = loader.find ("shortcut.weight");
        block.shortcut_b = loader.find ("shortcut.bias");
    }

    return loader.success;
}
} // namespace

bool load_same_hparams (Same_Hparams& hparams, Arena& arena, const Model& model)
{
    const Hparam_Reader autoencoder { model, arena, autoencoder_prefix (model) };
    const auto pretransform = autoencoder.sub ("pretransform");
    const auto bottleneck = autoencoder.sub ("bottleneck");

    hparams.sample_rate = get_hparam_i32 (model, "sa3.sample_rate");
    hparams.audio_channels = get_hparam_i32 (model, "sa3.audio_channels");
    hparams.patch_size = pretransform.i32 ("config.patch_size");
    hparams.latent_dim = autoencoder.i32 ("latent_dim");
    hparams.downsampling_ratio = autoencoder.i32 ("downsampling_ratio");
    hparams.soft_clip = autoencoder.boolean ("decoder.soft_clip", false);

    // Pretransform and bottleneck variants that we don't support yet
    if (std::string_view { pretransform.str ("type") } != "patched"
        || pretransform.i32 ("config.oversampling", 1) != 1
        || pretransform.i32 ("config.postfilter_channels", 0) != 0)
    {
        std::fprintf (stderr, "SAME: only the patched pretransform is supported (no oversampling or postfilter)\n");
        return false;
    }
    if (std::string_view { bottleneck.str ("type", "softnorm") } != "softnorm" || bottleneck.i32 ("config.noise_augment_dim", 0) != 0)
    {
        std::fprintf (stderr, "SAME: only the softnorm bottleneck is supported (with no noise augmentation)\n");
        return false;
    }

    return hparams.sample_rate > 0
           && hparams.audio_channels > 0
           && hparams.patch_size > 0
           && hparams.latent_dim > 0
           && hparams.downsampling_ratio > 0
           && load_same_config (hparams.encoder, autoencoder, "encoder", "in_channels")
           && load_same_config (hparams.decoder, autoencoder, "decoder", "out_channels");
}

bool load_same_decoder (Same_Decoder& decoder, Arena& arena, const Same_Hparams& hparams, const Model& model)
{
    decoder.config = hparams.decoder;
    decoder.audio_channels = hparams.audio_channels;
    decoder.patch_size = hparams.patch_size;
    decoder.soft_clip = hparams.soft_clip;
    decoder.running_std = ggml_get_tensor (model.weights, "bottleneck.running_std");

    decoder.latent_proj_w = get_weight (model, "decoder.layers.1.weight");
    decoder.latent_proj_b = get_weight (model, "decoder.layers.1.bias");
    if (decoder.latent_proj_w == nullptr || decoder.latent_proj_b == nullptr)
        return false;

    // SAMEDecoder builds its blocks from the last config entry to the first,
    // and they come after [Transpose, Linear, Transpose] in decoder.layers.
    decoder.blocks = arena.make_initialized_span<Same_Resampling_Block> (decoder.config.n_blocks);
    for (int32_t b = 0; b < decoder.config.n_blocks; ++b)
    {
        const auto config_index = (size_t) (decoder.config.n_blocks - 1 - b);
        if (! load_resampling_block (decoder.blocks[(size_t) b],
                                     arena,
                                     model,
                                     arena_format (arena, "decoder.layers.{}", 3 + b), // (stays in the arena, which is fine: it's small)
                                     decoder.config,
                                     false,
                                     config_index))
            return false;
    }

    return true;
}

bool load_same_encoder (Same_Encoder& encoder, Arena& arena, const Same_Hparams& hparams, const Model& model)
{
    encoder.config = hparams.encoder;
    encoder.audio_channels = hparams.audio_channels;
    encoder.patch_size = hparams.patch_size;

    encoder.blocks = arena.make_initialized_span<Same_Resampling_Block> (encoder.config.n_blocks);
    for (int32_t b = 0; b < encoder.config.n_blocks; ++b)
    {
        if (! load_resampling_block (encoder.blocks[(size_t) b],
                                     arena,
                                     model,
                                     arena_format (arena, "encoder.layers.{}", b),
                                     encoder.config,
                                     true,
                                     (size_t) b))
            return false;
    }

    // The blocks are followed by [Transpose, Linear, Transpose]
    encoder.latent_proj_w = get_weight (model, arena, "encoder.layers.{}.weight", encoder.config.n_blocks + 1);
    encoder.latent_proj_b = get_weight (model, arena, "encoder.layers.{}.bias", encoder.config.n_blocks + 1);
    if (encoder.latent_proj_w == nullptr || encoder.latent_proj_b == nullptr)
        return false;

    encoder.scaling_factor = ggml_get_tensor (model.weights, "bottleneck.scaling_factor");
    encoder.bias = ggml_get_tensor (model.weights, "bottleneck.bias");
    encoder.running_std = ggml_get_tensor (model.weights, "bottleneck.running_std");
    if ((encoder.scaling_factor == nullptr) != (encoder.bias == nullptr))
    {
        std::fprintf (stderr, "SAME encoder: incomplete bottleneck weights\n");
        return false;
    }

    return true;
}

ggml_tensor* build_decoder_latent_proj (ggml_context* ctx, const Same_Decoder& decoder, ggml_tensor* latents)
{
    auto* x = ggml_cont (ctx, ggml_transpose (ctx, latents)); // [T, latent_dim] -> [latent_dim, T]
    x = ggml_mul_mat (ctx, decoder.latent_proj_w, x);
    x = ggml_add (ctx, x, decoder.latent_proj_b);
    return x;
}
} // namespace sa3

namespace sa3
{
namespace
{
// tokens: ne = [dim, n] -> run layers [first, last) over chunks of `chunk` tokens -> ne = [dim, n]
ggml_tensor* run_chunked_layers (ggml_context* ctx,
                                 const Model& model,
                                 const Same_Resampling_Block& block,
                                 ggml_tensor* x,
                                 int64_t chunk,
                                 int32_t first,
                                 int32_t last)
{
    const auto dim = x->ne[0];
    const auto n = x->ne[1];
    GGML_ASSERT (n % chunk == 0);

    x = ggml_reshape_3d (ctx, x, dim, chunk, n / chunk);
    for (int32_t i = first; i < last; ++i)
        x = build_transformer_block (ctx, model, block.layers[i], x);
    return ggml_reshape_2d (ctx, x, dim, n);
}

// The window's queries are split into chunks of this many sub-chunks (see Sliding_Window).
// Bigger chunks waste more work outside the band, smaller ones copy more of the halo.
constexpr int64_t sliding_window_chunk_sub_chunks = 8;

// The number of tokens that the input of a block is padded to a multiple of
int64_t get_pad_modulo (const Same_Resampling_Block& block)
{
    return block.sliding_window ? block.input_seg_size : (int64_t) block.chunk_size * block.input_seg_size / block.stride;
}
} // namespace

ggml_tensor* build_resampling_tokens (ggml_context* ctx, const Same_Resampling_Block& block, ggml_tensor* x)
{
    const auto dim = x->ne[0];
    const auto pad_modulo = get_pad_modulo (block);
    const auto pad = (pad_modulo - x->ne[1] % pad_modulo) % pad_modulo;
    if (pad > 0)
        x = ggml_pad (ctx, x, 0, (int) pad, 0, 0);
    const auto n_sub_chunks = x->ne[1] / block.input_seg_size;

    // [dim, n] -> [dim, input_seg_size, n_sub_chunks], then append the new tokens to each segment
    // @TODO: the reference adds Gaussian noise (mask_noise) to the new tokens at inference time
    x = ggml_reshape_3d (ctx, x, dim, block.input_seg_size, n_sub_chunks);
    auto* new_tokens = ggml_repeat_4d (ctx, block.new_tokens, dim, block.output_seg_size, n_sub_chunks, 1);
    x = ggml_concat (ctx, x, new_tokens, 1);
    return ggml_reshape_2d (ctx, x, dim, (block.stride + 1) * n_sub_chunks);
}

ggml_tensor* build_resampling_transformers (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* tokens)
{
    const auto dim = tokens->ne[0];
    const auto n = tokens->ne[1];
    const auto sub_chunk = (int64_t) block.stride + 1; // input_seg_size + output_seg_size
    const auto n_sub_chunks = n / sub_chunk;
    const auto chunk = (int64_t) block.chunk_size + block.chunk_size / block.stride;

    auto* x = tokens;
    if (block.sliding_window)
    {
        const auto window = build_sliding_window (ctx, block.window_left, block.window_right, sliding_window_chunk_sub_chunks * sub_chunk, n);
        for (int32_t i = 0; i < block.n_layers; ++i)
            x = build_transformer_block (ctx, model, block.layers[i], x, &window);
    }
    else if (block.chunk_midpoint_shift)
    {
        const auto split = block.n_layers / 2;
        const auto shift = chunk / 2; // always a whole number of sub-chunks

        x = run_chunked_layers (ctx, model, block, x, chunk, 0, split);

        // Shift the chunk boundaries by half a chunk, padding each end by repeating
        // the first/last half-chunk, then cut the padding back off afterwards.
        auto* head = ggml_view_2d (ctx, x, dim, shift, x->nb[1], 0);
        auto* tail = ggml_view_2d (ctx, x, dim, shift, x->nb[1], (size_t) (n - shift) * x->nb[1]);
        x = ggml_concat (ctx, ggml_concat (ctx, head, x, 1), tail, 1);
        x = run_chunked_layers (ctx, model, block, x, chunk, split, block.n_layers);
        x = ggml_view_2d (ctx, x, dim, n, x->nb[1], (size_t) shift * x->nb[1]);
    }
    else
    {
        x = run_chunked_layers (ctx, model, block, x, chunk, 0, block.n_layers);
    }

    // Keep the last output_seg_size tokens of each sub-chunk
    const auto n_out = (int64_t) block.output_seg_size;
    x = ggml_reshape_3d (ctx, ggml_cont (ctx, x), dim, sub_chunk, n_sub_chunks);
    x = ggml_view_3d (ctx, x, dim, n_out, n_sub_chunks, x->nb[1], x->nb[2], (size_t) block.input_seg_size * x->nb[1]);
    x = ggml_reshape_2d (ctx, ggml_cont (ctx, x), dim, n_out * n_sub_chunks);

    return ggml_cont (ctx, ggml_transpose (ctx, x)); // [dim, L] -> [L, dim]
}

ggml_tensor* build_decoder_resampling_block (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* x)
{
    x = ggml_cont (ctx, ggml_transpose (ctx, x)); // [T, dim] -> [dim, T]
    x = build_resampling_tokens (ctx, block, x);
    x = build_resampling_transformers (ctx, model, block, x);
    if (block.mapping_w != nullptr)
        x = build_conv_1d (ctx, block.mapping_w, block.mapping_b, x);
    return x;
}

ggml_tensor* build_same_decoder (ggml_context* ctx, const Model& model, const Same_Decoder& decoder, ggml_tensor* latents)
{
    auto* x = latents;
    if (decoder.running_std != nullptr)
        x = ggml_mul (ctx, x, decoder.running_std);

    x = build_decoder_latent_proj (ctx, decoder, x); // [dim, T]
    x = ggml_cont (ctx, ggml_transpose (ctx, x)); // [T, dim]
    for (int32_t b = 0; b < decoder.config.n_blocks; ++b)
        x = build_decoder_resampling_block (ctx, model, decoder.blocks[b], x);

    x = build_unpatch (ctx, x, decoder.patch_size, decoder.audio_channels);
    if (decoder.soft_clip)
        x = ggml_tanh (ctx, x);
    return x;
}

namespace
{
// x: ne = [L, in_channels] -> ne = [n_out, out_channels]. Latent l is the shortcut conv over input
// patches [l * stride, (l + 1) * stride), the input zero-padded to whole strides. Latents past the
// input's end are zero (not the bias), like snaill's hook
ggml_tensor* build_encoder_shortcut (ggml_context* ctx, const Same_Resampling_Block& block, ggml_tensor* x, int64_t n_out)
{
    const auto stride = (int64_t) block.stride;
    const auto pad = (stride - x->ne[0] % stride) % stride;
    if (pad > 0)
        x = ggml_pad (ctx, x, (int) pad, 0, 0, 0);
    const auto in_channels = x->ne[1];
    const auto n = x->ne[0] / stride;
    GGML_ASSERT (n <= n_out);

    // [L, in] -> [stride, n, in] -> [stride, in, n] -> [stride * in, n], the conv weight's order
    auto* cols = ggml_reshape_3d (ctx, x, stride, n, in_channels);
    cols = ggml_reshape_2d (ctx, ggml_cont (ctx, ggml_permute (ctx, cols, 0, 2, 1, 3)), stride * in_channels, n);
    const auto* w = block.shortcut_w;
    auto* y = ggml_mul_mat (ctx, ggml_reshape_2d (ctx, block.shortcut_w, w->ne[0] * w->ne[1], w->ne[2]), cols); // [out, n]
    y = ggml_add (ctx, y, block.shortcut_b);
    y = ggml_cont (ctx, ggml_transpose (ctx, y)); // [n, out]
    if (n < n_out)
        y = ggml_pad (ctx, y, (int) (n_out - n), 0, 0, 0);
    return y;
}
} // namespace

ggml_tensor* build_encoder_resampling_block (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* x)
{
    auto* input = x;

    // Zero-pad to a whole number of chunks (or strides) before the mapping, like the
    // reference, so the padding goes through the mapping's bias.
    const auto pad_modulo = get_pad_modulo (block);
    const auto pad = (pad_modulo - x->ne[0] % pad_modulo) % pad_modulo;
    if (pad > 0)
        x = ggml_pad (ctx, x, (int) pad, 0, 0, 0);
    if (block.mapping_w != nullptr)
        x = build_conv_1d (ctx, block.mapping_w, block.mapping_b, x);

    x = ggml_cont (ctx, ggml_transpose (ctx, x)); // [L, dim] -> [dim, L]
    x = build_resampling_tokens (ctx, block, x);
    x = build_resampling_transformers (ctx, model, block, x);
    if (block.shortcut_w != nullptr)
        x = ggml_add (ctx, x, build_encoder_shortcut (ctx, block, input, x->ne[0]));
    return x;
}

ggml_tensor* build_encoder_latent_proj (ggml_context* ctx, const Same_Encoder& encoder, ggml_tensor* x)
{
    x = ggml_cont (ctx, ggml_transpose (ctx, x)); // [T, dim] -> [dim, T]
    x = ggml_add (ctx, ggml_mul_mat (ctx, encoder.latent_proj_w, x), encoder.latent_proj_b);
    x = ggml_cont (ctx, ggml_transpose (ctx, x)); // [latent_dim, T] -> [T, latent_dim]

    if (encoder.scaling_factor != nullptr)
        x = ggml_add (ctx, ggml_mul (ctx, x, encoder.scaling_factor), encoder.bias);
    if (encoder.running_std != nullptr)
        x = ggml_div (ctx, x, encoder.running_std);
    return x;
}

ggml_tensor* build_same_encoder (ggml_context* ctx, const Model& model, const Same_Encoder& encoder, ggml_tensor* audio)
{
    GGML_ASSERT (audio->ne[1] == encoder.audio_channels);
    auto* x = build_patch (ctx, audio, encoder.patch_size);
    for (int32_t b = 0; b < encoder.config.n_blocks; ++b)
        x = build_encoder_resampling_block (ctx, model, encoder.blocks[b], x);
    return build_encoder_latent_proj (ctx, encoder, x);
}

ggml_tensor* build_patch (ggml_context* ctx, ggml_tensor* audio, int32_t patch_size)
{
    const auto pad = (patch_size - audio->ne[0] % patch_size) % patch_size;
    if (pad > 0)
        audio = ggml_pad (ctx, audio, (int) pad, 0, 0, 0);

    // rearrange "b c (l h) -> b (c h) l", the inverse of build_unpatch():
    // [L * patch_size, channels] -> [patch_size, L, channels] -> [L, patch_size, channels]
    const auto length = audio->ne[0] / patch_size;
    const auto channels = audio->ne[1];
    auto* x = ggml_reshape_3d (ctx, audio, patch_size, length, channels);
    x = ggml_cont (ctx, ggml_permute (ctx, x, 1, 0, 2, 3));
    return ggml_reshape_2d (ctx, x, length, patch_size * channels);
}

int64_t get_decoder_output_length (const Same_Decoder& decoder, int64_t n_latents)
{
    auto length = n_latents;
    for (int32_t b = 0; b < decoder.config.n_blocks; ++b)
    {
        const auto& block = decoder.blocks[b];
        const auto pad_modulo = get_pad_modulo (block);
        length = (length + pad_modulo - 1) / pad_modulo * pad_modulo * block.stride;
    }
    return length * decoder.patch_size;
}

int32_t get_decoder_lookahead (const Same_Decoder& decoder)
{
    int64_t tokens_per_latent = 1; // at the input of each block
    int64_t lookahead = 0;
    for (int32_t b = 0; b < decoder.config.n_blocks; ++b)
    {
        const auto& block = decoder.blocks[b];
        // In the block's input tokens: each of them is one sub-chunk in the decoder
        const auto reach = block.sliding_window
                               ? (int64_t) block.n_layers * block.window_right / (block.stride + 1)
                               : 2 * (int64_t) block.chunk_size / block.stride;
        lookahead += (reach + tokens_per_latent - 1) / tokens_per_latent;
        tokens_per_latent *= block.stride;
    }
    return (int32_t) lookahead;
}

ggml_tensor* build_unpatch (ggml_context* ctx, ggml_tensor* x, int32_t patch_size, int32_t channels)
{
    // rearrange "b (c h) l -> b c (l h)": the channel index is c * patch_size + h,
    // so [L, patch_size * channels] -> [L, patch_size, channels] -> [patch_size, L, channels]
    const auto length = x->ne[0];
    GGML_ASSERT (x->ne[1] == (int64_t) patch_size * channels);
    x = ggml_reshape_3d (ctx, x, length, patch_size, channels);
    x = ggml_cont (ctx, ggml_permute (ctx, x, 1, 0, 2, 3));
    return ggml_reshape_2d (ctx, x, length * patch_size, channels);
}

ggml_tensor* build_conv_1d (ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x)
{
    const auto kernel = w->ne[0];
    const auto padding = (int) (kernel - 1) / 2;

    // Same as ggml_conv_1d, but with an f32 im2col buffer
    auto* cols = ggml_im2col (ctx, w, x, 1, 0, padding, 0, 1, 0, false, GGML_TYPE_F32); // [C_in * kernel, L, N]
    auto* y = ggml_mul_mat (ctx,
                            ggml_reshape_2d (ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2]),
                            ggml_reshape_2d (ctx, w, w->ne[0] * w->ne[1], w->ne[2])); // [L * N, C_out]
    y = ggml_reshape_3d (ctx, y, cols->ne[1], w->ne[2], cols->ne[2]);
    if (b != nullptr)
        y = ggml_add (ctx, y, ggml_reshape_2d (ctx, b, 1, b->ne[0]));
    return y;
}
} // namespace sa3
