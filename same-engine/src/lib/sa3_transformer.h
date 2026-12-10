#pragma once

#include "sa3_model.h"

/**
 * Transformer building blocks, shared between SAME and the DiT (and the attention
 * helpers with the T5Gemma text encoder).
 * Reference: deps/stable-audio-3/stable_audio_3/models/transformer.py
 *
 * Activations are ne = [dim, n_tokens, batch] (PyTorch [batch, n_tokens, dim]).
 *
 * For now this only covers the configuration that SAME uses: DyT norms, fused
 * (optionally differential) self-attention with DyT qk-norm and partial RoPE, optionally
 * over a sliding window, and a SiLU (or sine) GLU feed-forward. load_transformer_block()
 * fails for anything else.
 */
namespace sa3
{
// DynamicTanh: gamma * tanh(alpha * x) + beta
struct Dyt
{
    ggml_tensor* alpha {}; // [1]
    ggml_tensor* gamma {}; // [dim]
    ggml_tensor* beta {}; // [dim]
};

struct Transformer_Block
{
    int32_t dim {};
    int32_t dim_heads {};
    int32_t n_heads {};
    bool differential {}; // attention = softmax(q k) v - softmax(q' k') v
    int32_t n_rot {}; // number of head dims that RoPE is applied to, 0 = no RoPE
    float rope_base {};

    Dyt pre_norm {};
    Dyt ff_norm {};

    // self_attn
    ggml_tensor* to_qkv {}; // [dim, 3 * dim], or [dim, 5 * dim] if differential (q, k, v, q', k')
    ggml_tensor* to_out {};
    Dyt q_norm {};
    Dyt k_norm {};

    // ff: GLU (Linear -> x * silu (gate), or x * sin (pi * gate) if sinusoidal) -> Linear
    bool sinusoidal {};
    ggml_tensor* ff_in_w {};
    ggml_tensor* ff_in_b {};
    ggml_tensor* ff_out_w {};
    ggml_tensor* ff_out_b {};
};

// `prefix` is the module name, e.g. "decoder.layers.3.transformers.0". `arena` is for scratch
// memory (the tensor names), which is freed again. `sinusoidal` is the feed-forward's
// activation, which isn't in the weights.
bool load_transformer_block (Transformer_Block& block, Arena& arena, const Model& model, std::string_view prefix, int32_t dim_heads, bool sinusoidal = false);

/**
 * Sliding window self-attention (flash_attn's window_size): token i attends to the tokens
 * [i - left, i + right] of one sequence (batch 1), with RoPE positions over the whole sequence.
 *
 * Like the reference's _sliding_window_chunked_halo_sdpa(), the queries are split into
 * chunks, and each chunk attends to its own tokens plus a halo of `left` and `right` tokens,
 * with a band mask. That's (chunk + left + right) / (left + right + 1) times the work of
 * the band itself, but the mask (and the work) grows linearly with the sequence, not
 * quadratically. The halos can't be longer than a chunk.
 */
struct Sliding_Window
{
    int32_t left {};
    int32_t right {};
    int64_t chunk {}; // queries per chunk
    ggml_tensor* kq_mask {}; // f16: ne = [chunk + left + right, chunk, 1, n_chunks]
};

// The window for a sequence of n tokens, with its mask (which is shared by every layer).
// Keys past either end of the sequence are masked out, like the reference.
Sliding_Window build_sliding_window (ggml_context* ctx, int32_t left, int32_t right, int64_t chunk, int64_t n);

// RotaryEmbedding stores inv_freq[i] = base^(-2i / n_rot), so both n_rot and the base
// can be recovered from the buffer rather than assumed.
bool load_rope_params (ggml_tensor* inv_freq, int32_t& n_rot, float& base);

// Zero-pads x at the front of dimension `dim`. (Metal's ggml_pad_ext() only pads at the end, so
// front padding with it would run on the CPU.)
ggml_tensor* build_pad_front (ggml_context* ctx, ggml_tensor* x, int dim, int64_t amount);

// w x for every token: x: ne = [in, n, batch, ...] -> ne = [out, n, batch, ...], as one 2D matmul.
// (ggml_mul_mat on a 3D/4D x runs a separate matmul per batch, which is ~2x slower on Metal and
// ~3.5x slower with BLAS for SAME's chunks of 34 tokens.) x has to be contiguous.
ggml_tensor* build_token_matmul (ggml_context* ctx, ggml_tensor* w, ggml_tensor* x);

ggml_tensor* build_dyt (ggml_context* ctx, const Dyt& norm, ggml_tensor* x);

// NEOX-style (rotate-half) RoPE on the first n_rot dims, positions 0, 1, ...
// x: ne = [dim_heads, n_heads, n, batch]
ggml_tensor* build_rope (ggml_context* ctx, const Model& model, ggml_tensor* x, int32_t n_rot, float base);

// mask: ne = [n_kv] or [n_kv, batch] (1 = attend, 0 = masked)
// -> additive mask for build_attention() (f16): ne = [n_kv, n_q, 1, batch]
ggml_tensor* build_attention_mask (ggml_context* ctx, ggml_tensor* mask, int64_t n_q);

// Scaled dot-product attention (ggml_flash_attn_ext), softmax (q k^T * scale + kq_mask) v, with
// the optional logit softcap (Gemma 2) applied before the mask: softcap * tanh (q k^T * scale / softcap).
// q: ne = [dim_heads, n_q, n_heads, batch], k/v: ne = [dim_heads, n_kv, n_kv_heads, batch]
// (n_heads must be a multiple of n_kv_heads), kq_mask (f16): ne = [n_kv, n_q, 1, 1 or batch] or nullptr
// -> ne = [dim_heads, n_heads, n_q, batch], i.e. ready to merge the heads with a reshape
//
// Differential attention, softmax (q k^T) v - softmax (q' k'^T) v, runs as one attention over twice
// the heads: q holds the heads of q and then those of q', k those of k and then k', and v the values
// twice (ggml_concat (v, v, 2), since ggml's Metal kernel indexes the k and v heads the same way).
// The result has half the heads: ne = [dim_heads, n_heads / 2, n_q, batch].
ggml_tensor* build_attention (ggml_context* ctx,
                              ggml_tensor* q,
                              ggml_tensor* k,
                              ggml_tensor* v,
                              ggml_tensor* kq_mask,
                              float scale,
                              float softcap,
                              bool differential = false);

// For differential attention: the heads of two chunks of a fused projection (e.g. q and q') as one
// view, so that the qk-norm and RoPE run on both at once. Each chunk is n_heads * dim_heads wide.
// fused (contiguous): ne = [n_chunks * n_heads * dim_heads, n, batch] -> ne = [dim_heads, n_heads, 2, n * batch]
ggml_tensor* view_head_pair (ggml_context* ctx, ggml_tensor* fused, int64_t dim_heads, int64_t n_heads, int first, int second);

// x: ne = [dim_heads, n_heads, 2, n * batch] from view_head_pair() (after the qk-norm, which makes
// it contiguous, or it's copied) -> ne = [dim_heads, 2 * n_heads, n, batch]: the first chunk's
// heads, then the second's, like build_attention() takes them. (On a contiguous
// ne = [dim_heads, n_heads, n, batch], it's just a reshape to the same shape.)
ggml_tensor* merge_head_pair (ggml_context* ctx, ggml_tensor* x, int64_t n, int64_t batch);

// x: ne = [dim, n, batch]. With a sliding window, x has to be a single sequence: ne = [dim, n].
ggml_tensor* build_self_attention (ggml_context* ctx, const Model& model, const Transformer_Block& block, ggml_tensor* x, const Sliding_Window* window = nullptr);
ggml_tensor* build_feed_forward (ggml_context* ctx, const Transformer_Block& block, ggml_tensor* x);
ggml_tensor* build_transformer_block (ggml_context* ctx, const Model& model, const Transformer_Block& block, ggml_tensor* x, const Sliding_Window* window = nullptr);
} // namespace sa3
