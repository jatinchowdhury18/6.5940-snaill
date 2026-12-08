#pragma once

#include <cstdint>
#include <random>
#include <span>

// The plugin's controls, as the latent edit sees them. The worker sets these before every block.
struct Latent_Edit_Params
{
    float amount {}; // the "Amount" knob, 0 to 1
};

/**
 * Edits the latents of one block, in place, between the encoder and the decoder.
 *
 * Runs on the CPU, from inside the model's graph (on the worker thread, or a thread of ggml's CPU
 * backend), so it doesn't have to be real-time safe, but it adds to the time per block.
 */
inline void edit_latents (std::span<float> latents, int32_t n_latents, int32_t latent_dim, const Latent_Edit_Params& params)
{
    static std::default_random_engine gen { std::random_device {}() };
    static std::uniform_real_distribution<float> dist { -1.0f, 1.0f };

    for (int32_t d = 0; d < latent_dim; ++d)
    {
        for (int32_t t = 0; t < n_latents; ++t)
        {
            const auto idx = (size_t) (d * n_latents + t);
            latents[idx] *= (1.0f + dist (gen) * params.amount * 0.5f);
        }
    }
}
