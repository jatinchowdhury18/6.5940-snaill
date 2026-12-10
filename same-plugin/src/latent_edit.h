#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

// The plugin's controls, as the latent edit sees them. The worker sets these before every block.
// Each effect is off at its default.
struct Latent_Edit_Params
{
    float echo_ms { 250.0f };
    float echo_feedback {}; // 0 to 1 (0 is off)
    float blur_ms {}; // the time constant of the smoothing (0 is off)
    bool stutter {}; // loops the last stutter_ms of latents from before it came on, while it's on
    float stutter_ms { 60.0f }; // (can change while it's looping)
    float stutter_mix { 0.5f }; // 0 is only the new latents, 1 is only the loop
};

// What the effects remember between blocks
struct Latent_Edit_State
{
    static constexpr float max_echo_ms = 500.0f;
    static constexpr float max_stutter_ms = 500.0f;
    static constexpr float blur_level_ms = 300.0f; // the time constant of the level matching after the blur
    static constexpr float blur_level_boost = 1.5f; // the exponent on the level matching's gain

    int32_t latent_dim {};
    float latent_ms {}; // the audio per latent

    std::vector<float> frame {}; // the latent being edited, [d]

    std::vector<float> echo {}; // the echo's output, [slot][d]
    int32_t echo_write {};

    std::vector<float> blur {}; // [d]
    float blur_in_power {}; // the mean square of the latents going into the blur, and coming out of it
    float blur_out_power {};

    std::vector<float> history {}; // the latents going into the stutter, [slot][d]
    int32_t history_write {};
    bool stuttering {};
    int32_t loop_pos {};
};

// Not real-time safe (allocates)
inline void latent_edit_prepare (Latent_Edit_State& state, int32_t latent_dim, float latent_ms)
{
    const auto slots = [latent_ms] (float ms)
    { return (size_t) std::ceil (ms / latent_ms) + 2; };

    state.latent_dim = latent_dim;
    state.latent_ms = latent_ms;
    state.frame.resize ((size_t) latent_dim);
    state.echo.resize (slots (Latent_Edit_State::max_echo_ms) * (size_t) latent_dim);
    state.blur.resize ((size_t) latent_dim);
    state.history.resize (slots (Latent_Edit_State::max_stutter_ms) * (size_t) latent_dim);
}

inline void latent_edit_reset (Latent_Edit_State& state)
{
    for (auto* v : { &state.frame, &state.echo, &state.blur, &state.history })
        std::fill (v->begin(), v->end(), 0.0f);
    state.echo_write = 0;
    state.history_write = 0;
    state.blur_in_power = state.blur_out_power = 0.0f;
    state.stuttering = false;
    state.loop_pos = 0;
}

/**
 * Edits the latents of one block, in place, between the encoder and the decoder. The latents are
 * [d * n_latents + t], and are about unit variance (means within +-1, peaks of 4 to 7).
 *
 * The effects run one latent at a time, in this order: echo, stutter, blur.
 *
 * Runs on the CPU, from inside the model's graph (on the worker thread, or a thread of ggml's CPU
 * backend), so it doesn't have to be real-time safe, but it adds to the time per block.
 */
inline void edit_latents (std::span<float> latents,
                          int32_t n_latents,
                          int32_t latent_dim,
                          const Latent_Edit_Params& params,
                          Latent_Edit_State& state)
{
    assert (latent_dim == state.latent_dim);
    const auto dim = (size_t) latent_dim;
    auto* z = state.frame.data();

    // Echo: y[t] = g * x[t] + feedback * y[t - delay], with g = sqrt (1 - feedback^2), which keeps
    // uncorrelated latents at unit variance however long the tail is
    const auto echo_slots = (int32_t) (state.echo.size() / dim);
    const auto echo_delay = std::clamp ((int32_t) std::lround (params.echo_ms / state.latent_ms), 1, echo_slots - 1);
    const auto echo_feedback = std::clamp (params.echo_feedback, 0.0f, 0.99f);
    const auto echo_dry = std::sqrt (1.0f - echo_feedback * echo_feedback);

    // Stutter: the loop is the loop_length latents before the stutter came on. The history isn't
    // written while it's looping, so the loop always ends where the history stops, and the length
    // can change on the fly. The loop and the new latents are mixed with a constant power crossfade.
    const auto history_slots = (int32_t) (state.history.size() / dim);
    const auto loop_length = std::clamp ((int32_t) std::lround (params.stutter_ms / state.latent_ms), 1, history_slots - 1);
    const auto stutter_mix = std::clamp (params.stutter_mix, 0.0f, 1.0f);
    const auto loop_gain = std::sin (0.5f * std::numbers::pi_v<float> * stutter_mix);
    const auto new_gain = std::cos (0.5f * std::numbers::pi_v<float> * stutter_mix);

    // Blur: a one-pole lowpass over time. The lowpass makes the latents smaller (and the audio
    // quieter), so its output is scaled to match the level going in, measured over the last
    // blur_level_ms. (A fixed gain of sqrt ((1 + a) / (1 - a)) would be right for uncorrelated
    // latents, but too much for sustained sounds, whose latents change slowly.)
    const auto blur_coeff = params.blur_ms > 0.0f ? std::exp (-state.latent_ms / params.blur_ms) : 0.0f;
    const auto level_coeff = std::exp (-state.latent_ms / Latent_Edit_State::blur_level_ms);

    for (int32_t t = 0; t < n_latents; ++t)
    {
        for (size_t d = 0; d < dim; ++d)
            z[d] = latents[d * (size_t) n_latents + (size_t) t];

        {
            const auto read = (size_t) ((state.echo_write - echo_delay + echo_slots) % echo_slots);
            auto* echo_out = state.echo.data() + (size_t) state.echo_write * dim;
            const auto* echo_in = state.echo.data() + read * dim;
            for (size_t d = 0; d < dim; ++d)
                z[d] = echo_out[d] = echo_dry * z[d] + echo_feedback * echo_in[d];
            state.echo_write = (state.echo_write + 1) % echo_slots;
        }

        if (params.stutter && ! state.stuttering)
            state.loop_pos = 0;
        state.stuttering = params.stutter;

        if (state.stuttering)
        {
            state.loop_pos %= loop_length;
            const auto slot = (size_t) ((state.history_write - loop_length + state.loop_pos + history_slots) % history_slots);
            const auto* loop = state.history.data() + slot * dim;
            for (size_t d = 0; d < dim; ++d)
                z[d] = new_gain * z[d] + loop_gain * loop[d];
            state.loop_pos++;
        }
        else
        {
            std::copy_n (z, dim, state.history.data() + (size_t) state.history_write * dim);
            state.history_write = (state.history_write + 1) % history_slots;
        }

        {
            auto in_power = 0.0f;
            auto out_power = 0.0f;
            for (size_t d = 0; d < dim; ++d)
            {
                in_power += z[d] * z[d];
                z[d] = state.blur[d] = blur_coeff * state.blur[d] + (1.0f - blur_coeff) * z[d];
                out_power += z[d] * z[d];
            }
            state.blur_in_power = level_coeff * state.blur_in_power + (1.0f - level_coeff) * in_power;
            state.blur_out_power = level_coeff * state.blur_out_power + (1.0f - level_coeff) * out_power;

            if (blur_coeff > 0.0f)
            {
                // (A bit more than matching the latents' level, since the audio still comes out quieter)
                const auto gain = std::clamp (std::pow (state.blur_in_power / (state.blur_out_power + 1.0e-6f), 0.5f * Latent_Edit_State::blur_level_boost), 1.0f, 6.0f);
                for (size_t d = 0; d < dim; ++d)
                    z[d] *= gain;
            }
        }

        for (size_t d = 0; d < dim; ++d)
            latents[d * (size_t) n_latents + (size_t) t] = z[d];
    }
}
