#include "sa3_transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sa3
{
namespace
{
Dyt load_dyt (Weight_Loader& loader, std::string_view norm_name)
{
    return { loader.get ("{}.alpha", norm_name), loader.get ("{}.gamma", norm_name), loader.get ("{}.beta", norm_name) };
}

// View of the `index`-th dim-sized chunk of a fused projection, split into heads:
// [n_chunks * dim, n, batch] -> [dim_heads, n_heads, n, batch]
ggml_tensor* view_heads (ggml_context* ctx, const Transformer_Block& block, ggml_tensor* fused, int index)
{
    return ggml_view_4d (ctx,
                         fused,
                         block.dim_heads,
                         block.n_heads,
                         fused->ne[1],
                         fused->ne[2],
                         (size_t) block.dim_heads * fused->nb[0],
                         fused->nb[1],
                         fused->nb[2],
                         (size_t) index * (size_t) block.dim * fused->nb[0]);
}

// [dim_heads, n_heads, n, batch], or a view_head_pair() -> normed + rotated: [dim_heads, n_heads (* 2), n, batch]
// (x can be a view into the fused projection: DyT makes the first copy anyway)
ggml_tensor* prepare_qk (ggml_context* ctx, const Model& model, const Transformer_Block& block, const Dyt& norm, ggml_tensor* x, int64_t n, int64_t batch)
{
    x = merge_head_pair (ctx, build_dyt (ctx, norm, x), n, batch); // (just a reshape without the pair)
    if (block.n_rot > 0)
        x = build_rope (ctx, model, x, block.n_rot, block.rope_base);
    return x;
}

// The q (index 0) or k (index 1) heads of qkv: ne = [proj, n, batch] (with q' or k' at index + 3
// if differential), normed and rotated -> flash attention's layout, [dim_heads, n, n_heads (* 2), batch],
// with each head's tokens contiguous. DyT's first op does the copy into that layout, and RoPE runs
// in place through a view in its own order. (Copying RoPE's output is a lot slower on Metal.)
ggml_tensor* prepare_qk_for_attention (ggml_context* ctx, const Model& model, const Transformer_Block& block, const Dyt& norm, ggml_tensor* qkv, int index, int64_t n, int64_t batch)
{
    GGML_ASSERT (ggml_is_contiguous (qkv));
    const auto dim_heads = (int64_t) block.dim_heads;
    const auto n_sets = block.differential ? 2 : 1;
    const auto n_heads = (int64_t) block.n_heads * n_sets;
    const auto element = qkv->nb[0];
    auto* heads = ggml_view_4d (ctx, qkv, dim_heads, n * batch, block.n_heads, n_sets,
                                qkv->nb[1], (size_t) dim_heads * element, (size_t) 3 * (size_t) block.dim * element, (size_t) index * (size_t) block.dim * element);
    auto* x = build_dyt (ctx, norm, heads); // contiguous: [dim_heads, n * batch, n_heads]
    const auto token_bytes = (size_t) dim_heads * x->nb[0];
    const auto head_bytes = (size_t) (n * batch) * token_bytes;
    auto* rope_order = ggml_view_4d (ctx, x, dim_heads, n_heads, n, batch, head_bytes, token_bytes, (size_t) n * token_bytes, 0);
    if (block.n_rot > 0)
        rope_order = ggml_rope_ext_inplace (ctx, rope_order, get_positions (ctx, model, n), nullptr, block.n_rot, GGML_ROPE_TYPE_NEOX, 0, block.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    return ggml_permute (ctx, rope_order, 0, 2, 1, 3);
}

// [dim_heads, n_heads, n] -> the queries of each window chunk: [dim_heads, chunk, n_heads, n_chunks]
ggml_tensor* window_queries (ggml_context* ctx, const Sliding_Window& window, ggml_tensor* x)
{
    const auto n_chunks = window.kq_mask->ne[3];
    const auto pad = n_chunks * window.chunk - x->ne[2];
    if (pad > 0)
        x = ggml_pad_ext (ctx, x, 0, 0, 0, 0, 0, (int) pad, 0, 0);
    x = ggml_reshape_4d (ctx, x, x->ne[0], x->ne[1], window.chunk, n_chunks);
    return ggml_permute (ctx, x, 0, 2, 1, 3);
}

// [dim_heads, n_heads, n] -> the keys/values of each window chunk, with the halo on either side:
// [dim_heads, chunk + left + right, n_heads, n_chunks]
ggml_tensor* window_keys (ggml_context* ctx, const Sliding_Window& window, ggml_tensor* x)
{
    const auto n_chunks = window.kq_mask->ne[3];
    const auto pad_right = n_chunks * window.chunk - x->ne[2] + window.right;
    x = build_pad_front (ctx, ggml_pad_ext (ctx, x, 0, 0, 0, 0, 0, (int) pad_right, 0, 0), 2, window.left);

    // Chunk j's keys are the tokens [j * chunk, (j + 1) * chunk + left + right) of the padded
    // sequence. (ggml doesn't allow overlapping views, so the halos are concatenated.)
    auto part = [&] (int64_t start, int64_t length) // -> [dim_heads, length, n_heads, n_chunks]
    {
        auto* view = ggml_view_4d (ctx, x, x->ne[0], x->ne[1], length, n_chunks, x->nb[1], x->nb[2], (size_t) window.chunk * x->nb[2], (size_t) start * x->nb[2]);
        return ggml_permute (ctx, view, 0, 2, 1, 3);
    };
    auto* keys = part (window.left, window.chunk);
    if (window.left > 0)
        keys = ggml_concat (ctx, part (0, window.left), keys, 1);
    if (window.right > 0)
        keys = ggml_concat (ctx, keys, part (window.left + window.chunk, window.right), 1);
    return keys;
}
} // namespace

bool load_transformer_block (Transformer_Block& block, Arena& arena, const Model& model, std::string_view prefix, int32_t dim_heads, bool sinusoidal)
{
    Weight_Loader loader { model, arena, prefix };

    if (! loader.find ("pre_norm.alpha") || ! loader.find ("self_attn.q_norm.alpha"))
    {
        std::fprintf (stderr, "%.*s: only DyT norms are supported\n", (int) prefix.size(), prefix.data());
        return false;
    }
    if (! loader.find ("self_attn.to_qkv.weight"))
    {
        std::fprintf (stderr, "%.*s: only fused self-attention is supported\n", (int) prefix.size(), prefix.data());
        return false;
    }

    block.pre_norm = load_dyt (loader, "pre_norm");
    block.ff_norm = load_dyt (loader, "ff_norm");
    block.to_qkv = loader.get ("self_attn.to_qkv.weight");
    block.to_out = loader.get ("self_attn.to_out.weight");
    block.q_norm = load_dyt (loader, "self_attn.q_norm");
    block.k_norm = load_dyt (loader, "self_attn.k_norm");
    block.ff_in_w = loader.get ("ff.ff.0.proj.weight");
    block.ff_in_b = loader.get ("ff.ff.0.proj.bias");
    block.ff_out_w = loader.get ("ff.ff.2.weight");
    block.ff_out_b = loader.get ("ff.ff.2.bias");
    if (! loader.success)
        return false;

    block.sinusoidal = sinusoidal;
    block.dim = (int32_t) block.to_out->ne[0];
    block.dim_heads = std::min (dim_heads, block.dim);
    block.n_heads = block.dim / block.dim_heads;
    block.differential = block.to_qkv->ne[1] == 5 * block.dim;
    if (! block.differential && block.to_qkv->ne[1] != 3 * block.dim)
    {
        std::fprintf (stderr, "%.*s: unexpected to_qkv shape\n", (int) prefix.size(), prefix.data());
        return false;
    }

    block.n_rot = 0;
    if (loader.find ("rope.inv_freq") != nullptr)
    {
        if (! load_rope_params (loader.get ("rope.inv_freq"), block.n_rot, block.rope_base) || block.n_rot > block.dim_heads)
            return false;
    }

    return true;
}

bool load_rope_params (ggml_tensor* inv_freq, int32_t& n_rot, float& base)
{
    const auto n_freqs = ggml_nelements (inv_freq);
    if (inv_freq->type != GGML_TYPE_F32 || n_freqs < 2)
    {
        std::fprintf (stderr, "Unexpected RoPE inv_freq tensor: %s\n", ggml_get_name (inv_freq));
        return false;
    }

    float second_freq {}; // the first one is always 1
    ggml_backend_tensor_get (inv_freq, &second_freq, sizeof (float), sizeof (float));

    n_rot = 2 * (int32_t) n_freqs;
    // The base is always an integer in practice (10000), so round off the float error.
    base = std::round (std::pow (second_freq, -0.5f * (float) n_rot));
    return true;
}

ggml_tensor* build_pad_front (ggml_context* ctx, ggml_tensor* x, int dim, int64_t amount)
{
    if (amount <= 0)
        return x;

    // The zeros: one slice of x, padded at the end, without the slice
    int64_t ne[GGML_MAX_DIMS] { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
    ne[dim] = 1;
    auto* slice = ggml_view_4d (ctx, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], 0);
    int pads[GGML_MAX_DIMS] {};
    pads[dim] = (int) amount;
    auto* padded = ggml_pad (ctx, slice, pads[0], pads[1], pads[2], pads[3]);
    ne[dim] = amount;
    auto* zeros = ggml_view_4d (ctx, padded, ne[0], ne[1], ne[2], ne[3], padded->nb[1], padded->nb[2], padded->nb[3], padded->nb[dim]);
    return ggml_concat (ctx, zeros, x, dim);
}

ggml_tensor* build_token_matmul (ggml_context* ctx, ggml_tensor* w, ggml_tensor* x)
{
    if (x->ne[2] == 1 && x->ne[3] == 1)
        return ggml_mul_mat (ctx, w, x);
    auto* y = ggml_mul_mat (ctx, w, ggml_reshape_2d (ctx, x, x->ne[0], ggml_nelements (x) / x->ne[0]));
    return ggml_reshape_4d (ctx, y, w->ne[1], x->ne[1], x->ne[2], x->ne[3]);
}

ggml_tensor* build_dyt (ggml_context* ctx, const Dyt& norm, ggml_tensor* x)
{
    x = ggml_tanh (ctx, ggml_mul (ctx, x, norm.alpha));
    x = ggml_mul (ctx, x, norm.gamma);
    return ggml_add (ctx, x, norm.beta);
}

ggml_tensor* build_rope (ggml_context* ctx, const Model& model, ggml_tensor* x, int32_t n_rot, float base)
{
    return ggml_rope_ext (ctx,
                          x,
                          get_positions (ctx, model, x->ne[2]),
                          nullptr,
                          n_rot,
                          GGML_ROPE_TYPE_NEOX,
                          0,
                          base,
                          1.0f, // freq_scale
                          0.0f, // ext_factor
                          1.0f, // attn_factor
                          0.0f, // beta_fast
                          0.0f); // beta_slow
}

ggml_tensor* build_attention_mask (ggml_context* ctx, ggml_tensor* mask, int64_t n_q)
{
    // 1 -> 0, 0 -> -1e30 (which becomes -inf in f16)
    const auto n_kv = mask->ne[0];
    const auto batch = ggml_nelements (mask) / n_kv;
    auto* bias = ggml_scale_bias (ctx, mask, 1.0e30f, -1.0e30f);
    bias = ggml_reshape_4d (ctx, bias, n_kv, 1, 1, batch);
    return ggml_cast (ctx, ggml_repeat_4d (ctx, bias, n_kv, n_q, 1, batch), GGML_TYPE_F16);
}

ggml_tensor* build_attention (ggml_context* ctx,
                              ggml_tensor* q,
                              ggml_tensor* k,
                              ggml_tensor* v,
                              ggml_tensor* kq_mask,
                              float scale,
                              float softcap,
                              bool differential)
{
    // Metal's flash attention kernel is a lot slower when V is a strided view (e.g. heads
    // interleaved in a fused qkv projection): the whole SAME decoder takes ~1.9x as long. Q and
    // K are usually fine as permuted views (but see build_self_attention()). f32 K/V matters:
    // casting them to f16 brings back most of the error of plain (non-flash) attention on Metal.
    if (! ggml_is_contiguous (v))
        v = ggml_cont (ctx, v);
    auto* out = ggml_flash_attn_ext (ctx, q, k, v, kq_mask, scale, 0.0f, softcap);
    ggml_flash_attn_ext_set_prec (out, GGML_PREC_F32); // already [dim_heads, n_heads, n_q, batch]
    if (! differential)
        return out;

    // The heads of q k^T, minus those of q' k'^T
    const auto n_heads = out->ne[1] / 2;
    auto half = [&] (int64_t index)
    { return ggml_view_4d (ctx, out, out->ne[0], n_heads, out->ne[2], out->ne[3], out->nb[1], out->nb[2], out->nb[3], (size_t) index * (size_t) n_heads * out->nb[1]); };
    return ggml_sub (ctx, half (0), half (1));
}

ggml_tensor* view_head_pair (ggml_context* ctx, ggml_tensor* fused, int64_t dim_heads, int64_t n_heads, int first, int second)
{
    GGML_ASSERT (ggml_is_contiguous (fused));
    const auto chunk_bytes = (size_t) (n_heads * dim_heads) * fused->nb[0];
    return ggml_view_4d (ctx,
                         fused,
                         dim_heads,
                         n_heads,
                         2,
                         ggml_nrows (fused),
                         (size_t) dim_heads * fused->nb[0],
                         (size_t) (second - first) * chunk_bytes,
                         fused->nb[1],
                         (size_t) first * chunk_bytes);
}

ggml_tensor* merge_head_pair (ggml_context* ctx, ggml_tensor* x, int64_t n, int64_t batch)
{
    if (! ggml_is_contiguous (x))
        x = ggml_cont (ctx, x);
    return ggml_reshape_4d (ctx, x, x->ne[0], ggml_nelements (x) / (x->ne[0] * n * batch), n, batch);
}

Sliding_Window build_sliding_window (ggml_context* ctx, int32_t left, int32_t right, int64_t chunk, int64_t n)
{
    GGML_ASSERT (left >= 0 && right >= 0 && left <= chunk && right <= chunk && n > 0);
    const auto n_kv = chunk + left + right;
    const auto n_chunks = (n + chunk - 1) / chunk;
    auto in_range = [&] (ggml_tensor* t, float min, float max) // 1 if min <= t <= max, else 0 (for integer t)
    {
        return ggml_mul (ctx, ggml_step (ctx, ggml_scale_bias (ctx, t, 1.0f, 0.5f - min)), ggml_step (ctx, ggml_scale_bias (ctx, t, -1.0f, max + 0.5f)));
    };

    // In chunk j, key kk is token j * chunk - left + kk and query qq is token j * chunk + qq,
    // so the band is 0 <= kk - qq <= left + right, the same for every chunk
    auto* kk = ggml_arange (ctx, 0.0f, (float) n_kv, 1.0f);
    auto* qq = ggml_arange (ctx, 0.0f, (float) chunk, 1.0f);
    auto* band = in_range (ggml_sub (ctx, ggml_repeat_4d (ctx, kk, n_kv, chunk, 1, 1), ggml_reshape_2d (ctx, qq, 1, chunk)), 0.0f, (float) (left + right));

    // Keys past either end of the sequence: [n_kv, 1, 1, n_chunks]
    auto* chunk_starts = ggml_scale_bias (ctx, ggml_arange (ctx, 0.0f, (float) n_chunks, 1.0f), (float) chunk, (float) -left);
    auto* key_positions = ggml_add (ctx, ggml_repeat_4d (ctx, kk, n_kv, 1, 1, n_chunks), ggml_reshape_4d (ctx, chunk_starts, 1, 1, 1, n_chunks));
    auto* valid = in_range (key_positions, 0.0f, (float) (n - 1));

    // 1 -> 0, 0 -> -1e30 (which becomes -inf in f16)
    auto* allowed = ggml_mul (ctx, ggml_repeat_4d (ctx, band, n_kv, chunk, 1, n_chunks), valid);
    return { left, right, chunk, ggml_cast (ctx, ggml_scale_bias (ctx, allowed, 1.0e30f, -1.0e30f), GGML_TYPE_F16) };
}

ggml_tensor* build_self_attention (ggml_context* ctx, const Model& model, const Transformer_Block& block, ggml_tensor* x, const Sliding_Window* window)
{
    const auto n_tokens = x->ne[1];
    const auto batch = x->ne[2];
    const auto scale = 1.0f / std::sqrt ((float) block.dim_heads);
    GGML_ASSERT (window == nullptr || (batch == 1 && x->ne[3] == 1));

    // [dim_heads, n_heads, n, batch] -> what build_attention() takes
    auto queries = [&] (ggml_tensor* t) { return window != nullptr ? window_queries (ctx, *window, t) : ggml_permute (ctx, t, 0, 2, 1, 3); };
    auto keys = [&] (ggml_tensor* t) { return window != nullptr ? window_keys (ctx, *window, t) : ggml_permute (ctx, t, 0, 2, 1, 3); };

    // q, k, v (then q', k' if differential). With differential attention, q and q' (and k and k')
    // run as one tensor with twice the heads (they share the norms), see build_attention().
    // On the GPU (without a window), q and k go straight into flash attention's layout: with
    // SAME's short chunks, Metal's flash attention is a lot faster on contiguous keys. On the CPU,
    // views of the projection are a little faster.
    auto* qkv = build_token_matmul (ctx, block.to_qkv, x);
    const bool cpu = ggml_backend_dev_type (ggml_backend_get_device (model.backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    ggml_tensor* q {};
    ggml_tensor* k {};
    if (window != nullptr || cpu)
    {
        auto heads = [&] (int index)
        { return block.differential ? view_head_pair (ctx, qkv, block.dim_heads, block.n_heads, index, index + 3) : view_heads (ctx, block, qkv, index); };
        q = queries (prepare_qk (ctx, model, block, block.q_norm, heads (0), n_tokens, batch));
        k = keys (prepare_qk (ctx, model, block, block.k_norm, heads (1), n_tokens, batch));
    }
    else
    {
        q = prepare_qk_for_attention (ctx, model, block, block.q_norm, qkv, 0, n_tokens, batch);
        k = prepare_qk_for_attention (ctx, model, block, block.k_norm, qkv, 1, n_tokens, batch);
    }

    // v gets copied anyway (padding and flash attention need a contiguous tensor), and with
    // differential attention, concatenating it with itself is that copy
    auto* v = view_heads (ctx, block, qkv, 2);
    if (window != nullptr)
    {
        v = keys (block.differential ? ggml_concat (ctx, v, v, 1) : ggml_cont (ctx, v));
    }
    else
    {
        v = ggml_permute (ctx, v, 0, 2, 1, 3);
        if (block.differential)
            v = ggml_concat (ctx, v, v, 2);
    }
    auto* out = build_attention (ctx, q, k, v, window != nullptr ? window->kq_mask : nullptr, scale, 0.0f, block.differential);

    if (window != nullptr)
    {
        // [dim_heads, n_heads, chunk, n_chunks] -> the tokens of the sequence, without the chunk padding
        out = ggml_reshape_2d (ctx, out, block.dim, ggml_nelements (out) / block.dim);
        out = ggml_view_2d (ctx, out, block.dim, n_tokens, out->nb[1], 0);
    }
    out = ggml_reshape_3d (ctx, out, block.dim, n_tokens, batch);
    return build_token_matmul (ctx, block.to_out, out);
}

ggml_tensor* build_feed_forward (ggml_context* ctx, const Transformer_Block& block, ggml_tensor* x)
{
    x = ggml_add (ctx, build_token_matmul (ctx, block.ff_in_w, x), block.ff_in_b);
    if (block.sinusoidal)
    {
        // first half * sin (pi * second half)
        const auto inner = x->ne[0] / 2;
        auto* value = ggml_view_3d (ctx, x, inner, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
        auto* gate = ggml_cont (ctx, ggml_view_3d (ctx, x, inner, x->ne[1], x->ne[2], x->nb[1], x->nb[2], (size_t) inner * x->nb[0]));
        x = ggml_mul (ctx, value, ggml_sin (ctx, ggml_scale (ctx, gate, 3.14159265359f)));
    }
    else
    {
        x = ggml_swiglu_swapped (ctx, x); // first half * silu (second half)
    }
    return ggml_add (ctx, build_token_matmul (ctx, block.ff_out_w, x), block.ff_out_b);
}

ggml_tensor* build_transformer_block (ggml_context* ctx, const Model& model, const Transformer_Block& block, ggml_tensor* x, const Sliding_Window* window)
{
    x = ggml_add (ctx, x, build_self_attention (ctx, model, block, build_dyt (ctx, block.pre_norm, x), window));
    x = ggml_add (ctx, x, build_feed_forward (ctx, block, build_dyt (ctx, block.ff_norm, x)));
    return x;
}
} // namespace sa3
