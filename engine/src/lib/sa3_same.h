#pragma once

#include "sa3_model.h"
#include "sa3_transformer.h"

/**
 * SAME (Semantic-Acoustic Music Encoder) autoencoder.
 * Reference: deps/stable-audio-3/stable_audio_3/models/autoencoders.py
 *
 * Layout conventions: GGML dimensions are the reverse of PyTorch's, so a PyTorch
 * [B, C, T] tensor is ne = [T, C, B] here, and [B, T, D] is ne = [D, T, B].
 * Everything here assumes a batch size of 1.
 */
namespace sa3
{
// Config for one side (encoder or decoder) of the autoencoder.
// Mirrors the "encoder"/"decoder" sections of model_config.json.
struct Same_Config
{
    int32_t in_out_channels {}; // in_channels for the encoder, out_channels for the decoder
    int32_t channels {};
    int32_t latent_dim {};
    int32_t n_blocks {}; // == len(c_mults)
    std::span<const int32_t> c_mults {}; // these three have n_blocks values, in memory of the arena that loaded them
    std::span<const int32_t> strides {};
    std::span<const int32_t> transformer_depths {};
    int32_t dim_heads {};
    int32_t chunk_size {}; // (unused with a sliding window)
    bool chunk_midpoint_shift {};
    bool differential {};
    bool dyt {};
    bool conv_mapping {};
    // SAME-L: sliding window attention over the whole sequence instead of chunks. [left, right]
    // in latents, i.e. in sub-chunks of stride + 1 tokens. Empty for chunked attention.
    std::span<const int32_t> sliding_window {};
    // The decoder's last sinusoidal_blocks[i] - 1 layers of block i have a sine GLU (one value
    // per block, like the strides). Empty if there are none.
    std::span<const int32_t> sinusoidal_blocks {};
    float mask_noise {};
};

struct Same_Hparams
{
    int32_t sample_rate {};
    int32_t audio_channels {};
    int32_t patch_size {}; // PatchedPretransform: audio samples per frame (per channel)
    int32_t latent_dim {};
    int32_t downsampling_ratio {}; // audio samples per latent frame
    bool soft_clip {}; // tanh on the decoded audio
    Same_Config encoder {};
    Same_Config decoder {};
};

// The load functions take an arena for the memory that the loaded structs refer to (the arrays
// of blocks and layers), which has to outlive the structs, and for scratch memory (the names
// of tensors and hparams), which is freed again. Use the same arena for all of them.
bool load_same_hparams (Same_Hparams& hparams, Arena& arena, const Model& model);

/**
 * TransformerResamplingBlock: resamples a sequence by `stride`, in either direction.
 *
 * The input is split into segments of input_seg_size tokens, and each segment is followed
 * by output_seg_size learned "new tokens" (a "sub-chunk"). The transformer layers run over
 * fixed-size chunks of that sequence, and only the last output_seg_size tokens of each
 * sub-chunk are kept:
 *   - decoder (upsampling): 1 input token, then `stride` new tokens
 *   - encoder (downsampling): `stride` input tokens, then 1 new token
 * With chunk_midpoint_shift, the second half of the layers runs on chunks shifted by half a
 * chunk (a CPU-friendly stand-in for sliding window attention).
 *
 * With a sliding window (SAME-L), there are no chunks: the layers run over the whole
 * sequence, and each token attends to the tokens up to window_left/window_right away.
 *
 * A mapping conv changes the channel count: after the transformers in the decoder, and
 * before them in the encoder.
 */
struct Same_Resampling_Block
{
    int32_t stride {};
    int32_t input_seg_size {};
    int32_t output_seg_size {};
    int32_t chunk_size {}; // in high-rate tokens (decoder output, encoder input)
    bool chunk_midpoint_shift {};
    bool sliding_window {}; // instead of chunks
    int32_t window_left {}; // in tokens (sub-chunks of stride + 1), if sliding_window
    int32_t window_right {};
    int32_t n_layers {};
    std::span<Transformer_Block> layers {}; // n_layers of them, in memory of the arena that loaded them
    ggml_tensor* new_tokens {}; // [dim, 1] (variable_stride) or [dim, output_seg_size]
    ggml_tensor* mapping_w {}; // Conv1d [kernel, in_channels, out_channels], or nullptr if they're equal
    ggml_tensor* mapping_b {};
    // Encoder only, from snaill (SameSTask enc_shortcut): Conv1d [stride, in_channels, out_channels]
    // with kernel = stride, from the block input to its output. nullptr in the released models
    ggml_tensor* shortcut_w {};
    ggml_tensor* shortcut_b {};
};

struct Same_Encoder
{
    Same_Config config {};
    int32_t audio_channels {};
    int32_t patch_size {};

    // encoder.layers.0, 1, ...
    std::span<Same_Resampling_Block> blocks {}; // config.n_blocks of them, in memory of the arena that loaded them

    // The Linear after the blocks (channels * c_mults[-1] -> latent_dim)
    ggml_tensor* latent_proj_w {};
    ggml_tensor* latent_proj_b {};

    // SoftNormBottleneck.encode: (x * scaling_factor + bias) / running_std
    // (all nullptr if there's no bottleneck, running_std is nullptr without auto_scale)
    ggml_tensor* scaling_factor {};
    ggml_tensor* bias {};
    ggml_tensor* running_std {};
};

bool load_same_encoder (Same_Encoder& encoder, Arena& arena, const Same_Hparams& hparams, const Model& model);

// The full encode: audio: ne = [n_samples, audio_channels] -> latents: ne = [T, latent_dim]
// (AudioAutoencoder.encode, matches the "input_audio" -> "latents" reference).
//
// The audio is zero-padded to a whole number of patches, and then to a whole number of
// encoder chunks (or of strides, with a sliding window), so T = ceil (n_samples / downsampling_ratio)
// rounded up to a whole number of chunks. Like the reference, the padded latents are kept.
ggml_tensor* build_same_encoder (ggml_context* ctx, const Model& model, const Same_Encoder& encoder, ggml_tensor* audio);

// PatchedPretransform.encode: zero-pad to a whole number of patches, then
// ne = [n_samples, channels] -> ne = [L, channels * patch_size]
ggml_tensor* build_patch (ggml_context* ctx, ggml_tensor* audio, int32_t patch_size);

// x: ne = [L, in_channels] -> ne = [L_padded / stride, out_channels] (matches "encoder.layers.N:in/out")
ggml_tensor* build_encoder_resampling_block (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* x);

// x: ne = [T, dim] -> Linear + bottleneck -> ne = [T, latent_dim]
// (the encoder layers after the blocks, then SoftNormBottleneck.encode)
ggml_tensor* build_encoder_latent_proj (ggml_context* ctx, const Same_Encoder& encoder, ggml_tensor* x);

struct Same_Decoder
{
    Same_Config config {};
    int32_t audio_channels {};
    int32_t patch_size {};
    bool soft_clip {};

    // SoftNormBottleneck.decode: latents * running_std (nullptr if the bottleneck has no running_std)
    // @TODO: the reference also adds a little Gaussian noise here at inference time (noise_regularize),
    // and to the new tokens (mask_noise), but together they change the decoded audio by about -38 dB
    // with SAME-S and -49 dB with SAME-L (scratch/noise_effect_model.py).
    ggml_tensor* running_std {};

    // decoder.layers.1: Linear (latent_dim -> channels * c_mults[-1])
    ggml_tensor* latent_proj_w {};
    ggml_tensor* latent_proj_b {};

    // decoder.layers.3, 4, ...: in execution order (i.e. reverse order of the config arrays)
    std::span<Same_Resampling_Block> blocks {}; // config.n_blocks of them, in memory of the arena that loaded them
};

bool load_same_decoder (Same_Decoder& decoder, Arena& arena, const Same_Hparams& hparams, const Model& model);

// The full decode: latents: ne = [T, latent_dim] -> audio: ne = [n_samples, audio_channels]
// (AudioAutoencoder.decode, matches the "latents" -> "audio" reference).
//
// T is padded up to a whole number of decoder chunks (not with a sliding window), and like the
// reference the output keeps that padding, so n_samples = T_padded * downsampling_ratio. Trim to
// T * downsampling_ratio to get just the requested audio.
ggml_tensor* build_same_decoder (ggml_context* ctx, const Model& model, const Same_Decoder& decoder, ggml_tensor* latents);

// The n_samples of build_same_decoder()'s output for T latents (T is padded up to whole
// chunks in every block, see above)
int64_t get_decoder_output_length (const Same_Decoder& decoder, int64_t n_latents);

// The decoder only looks a few latents ahead: the audio for the first T latents doesn't depend on
// any latents past the first T + get_decoder_lookahead(). Decoding just those gets the first
// T * downsampling_ratio samples exactly. (In each block, an output token only sees its own chunk
// and the midpoint-shifted chunk, so this allows for two chunks per block, which is a little more
// than needed. With a sliding window, each layer sees window_right more sub-chunks.)
int32_t get_decoder_lookahead (const Same_Decoder& decoder);

// latents: ne = [T, latent_dim] -> ne = [dim, T]
// (decoder.layers.0-1: Transpose + Linear, matches the "decoder.layers.1:out" reference)
ggml_tensor* build_decoder_latent_proj (ggml_context* ctx, const Same_Decoder& decoder, ggml_tensor* latents);

// x: ne = [T, dim] -> ne = [T * stride, out_channels] (matches "decoder.layers.N:in/out")
ggml_tensor* build_decoder_resampling_block (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* x);

// The steps shared by both directions of the resampling block, exposed separately for testing:
//
// x: ne = [dim, n] -> zero-pad n to a whole number of chunks (or of input_seg_size, with a sliding
// window), then append output_seg_size new tokens after every input_seg_size tokens:
// ne = [dim, n_sub_chunks * (stride + 1)]
ggml_tensor* build_resampling_tokens (ggml_context* ctx, const Same_Resampling_Block& block, ggml_tensor* x);
// tokens: ne = [dim, n_sub_chunks * (stride + 1)] -> transformer layers, keep the last
// output_seg_size tokens of each sub-chunk -> ne = [n_sub_chunks * output_seg_size, dim]
ggml_tensor* build_resampling_transformers (ggml_context* ctx, const Model& model, const Same_Resampling_Block& block, ggml_tensor* tokens);

// PatchedPretransform.decode: ne = [L, channels * patch_size] -> ne = [L * patch_size, channels]
ggml_tensor* build_unpatch (ggml_context* ctx, ggml_tensor* x, int32_t patch_size, int32_t channels);

// Conv1d with stride 1 and "same" padding, computed in f32 (unlike ggml_conv_1d, which goes through f16).
// x: ne = [L, C_in], w: ne = [kernel, C_in, C_out], b: ne = [C_out] or nullptr -> ne = [L, C_out]
ggml_tensor* build_conv_1d (ggml_context* ctx, ggml_tensor* w, ggml_tensor* b, ggml_tensor* x);
} // namespace sa3
