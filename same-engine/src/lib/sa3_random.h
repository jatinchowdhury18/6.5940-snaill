#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace sa3
{
/**
 * Minimal random numbers, based on chowdsp::RandomFloat (https://audiodev.blog/random-numbers/):
 * a 64-bit linear congruential generator. It has 8 bytes of state (so it's no trouble on a
 * small stack, unlike std::mt19937's 2.5 KB), and it gives the same numbers on every
 * platform, unlike std::normal_distribution, whose algorithm is up to the standard library.
 * (It's not torch.randn, though.)
 *
 * The seed is scrambled first (with the SplitMix64 finalizer). Without that, the streams of
 * neighbouring seeds are linearly related, which is bad when people pick seeds like 1, 2, 3.
 */
class Random
{
public:
    explicit Random (uint64_t seed) : state { scramble (seed) } {}

    // Uniform in [0, 1)
    double uniform()
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double> (state >> 11) / 9007199254740992.0;
    }

    // Standard normal (Box-Muller: each pair of uniforms makes two numbers, and the second
    // one of the last pair is dropped if `out` has an odd size)
    void fill_gaussian (std::span<float> out)
    {
        for (size_t i = 0; i < out.size(); i += 2)
        {
            const auto radius = std::sqrt (-2.0 * std::log (1.0 - uniform())); // 1 - u is in (0, 1]
            const auto angle = 6.283185307179586 * uniform();
            out[i] = static_cast<float> (radius * std::cos (angle));
            if (i + 1 < out.size())
                out[i + 1] = static_cast<float> (radius * std::sin (angle));
        }
    }

private:
    static constexpr uint64_t scramble (uint64_t seed)
    {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    uint64_t state;
};
} // namespace sa3
