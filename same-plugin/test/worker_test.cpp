// Streams a clip through Same_Worker the way a host would (callbacks paced in real time), and
// compares the output with a whole-clip render, shifted by the latency that the plugin reports.
//
// Usage: same_worker_test <model.gguf> <input.wav> <reference.wav> [--block N] [--misalign N] [--cpu] [--headroom-ms MS] [--edit NAME X] [--trim N] [--dump out.f32]
//                         [--direct [--gap-ms MS [--spin]] [--other <model2.gguf>]]
// The reference is the engine's encode and decode of the whole input (the export's examples/clipN_engine.wav).
// Since it's a 16-bit WAV, the SNR tops out in the 40s of dB (46.6 dB for clip0, the same as the
// engine's own whole-clip render gets against it).
//
// --direct runs Same_Stream block after block without the worker (offline, so the output is only
// lookahead_samples behind). --gap-ms sleeps between blocks (like the gaps in real time), or spins
// the CPU with --spin. --other loads a second model, and runs it on silence after every block (to
// check that models can take turns, as when switching between them).

#include <juce_audio_formats/juce_audio_formats.h>

#include "same_worker.h"

namespace
{
juce::AudioBuffer<float> read_wav (const char* path)
{
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader { formats.createReaderFor (juce::File { path }) };
    if (reader == nullptr)
        return {};
    juce::AudioBuffer<float> buffer { (int) reader->numChannels, (int) reader->lengthInSamples };
    reader->read (&buffer, 0, buffer.getNumSamples(), 0, true, true);
    return buffer;
}
} // namespace

int main (int argc, char** argv)
{
    if (argc < 4)
    {
        std::fprintf (stderr, "Usage: %s <model.gguf> <input.wav> <reference.wav> [--block N] [--misalign N] [--cpu] [--headroom-ms MS] [--edit NAME X] [--trim N] [--dump out.f32] [--direct [--gap-ms MS [--spin]] [--other <model2.gguf>]]\n", argv[0]);
        return 1;
    }

    int block_size = 512;
    bool use_gpu = true;
    const char* dump_path = nullptr;
    bool direct = false;
    double gap_ms = 0.0;
    bool spin = false;
    Latent_Edit_Params edit_params {};
    int misalign = 0;
    const char* other_path = nullptr;
    double headroom_ms = 35.0;
    int trim = 0;
    for (int i = 4; i < argc; ++i)
    {
        if (std::strcmp (argv[i], "--block") == 0 && i + 1 < argc)
            block_size = std::atoi (argv[++i]);
        else if (std::strcmp (argv[i], "--cpu") == 0)
            use_gpu = false;
        else if (std::strcmp (argv[i], "--direct") == 0)
            direct = true;
        else if (std::strcmp (argv[i], "--gap-ms") == 0 && i + 1 < argc)
            gap_ms = std::atof (argv[++i]);
        else if (std::strcmp (argv[i], "--spin") == 0)
            spin = true;
        else if (std::strcmp (argv[i], "--trim") == 0 && i + 1 < argc)
            trim = std::atoi (argv[++i]); // samples to leave out of the SNR at each end (the whole-clip render's edges differ from a stream's)
        else if (std::strcmp (argv[i], "--headroom-ms") == 0 && i + 1 < argc)
            headroom_ms = std::atof (argv[++i]); // the worker's compute headroom (see models.h)
        else if (std::strcmp (argv[i], "--other") == 0 && i + 1 < argc)
            other_path = argv[++i];
        else if (std::strcmp (argv[i], "--misalign") == 0 && i + 1 < argc)
            misalign = std::atoi (argv[++i]); // the first callback is this many samples short, like a host sending one odd block
        else if (std::strcmp (argv[i], "--edit") == 0 && i + 2 < argc)
        {
            // a latent effect (see latent_edit.h): echo (feedback), blur (ms), stutter (ms, on for the second half of the clip with --direct, or all the time) or stutter_mix
            const std::string name = argv[++i];
            const auto value = (float) std::atof (argv[++i]);
            if (name == "echo")
                edit_params.echo_feedback = value;
            else if (name == "blur")
                edit_params.blur_ms = value;
            else if (name == "stutter")
            {
                edit_params.stutter = true;
                edit_params.stutter_ms = value;
            }
            else if (name == "stutter_mix")
                edit_params.stutter_mix = value;
        }
        else if (std::strcmp (argv[i], "--dump") == 0 && i + 1 < argc)
            dump_path = argv[++i]; // the output as raw f32, one channel after the other
    }

    const auto input = read_wav (argv[2]);
    const auto reference = read_wav (argv[3]);
    if (input.getNumSamples() == 0 || reference.getNumSamples() != input.getNumSamples())
    {
        std::fprintf (stderr, "Couldn't read the WAVs (or their lengths differ)\n");
        return 1;
    }

    Same_Stream stream {};
    if (! same_stream_load (stream, argv[1], use_gpu))
    {
        std::fprintf (stderr, "Couldn't load the model: %s\n", stream.error);
        return 1;
    }
    const auto sample_rate = (double) stream.config.sample_rate;
    stream.edit_params = edit_params;

    Same_Stream other {};
    if (other_path != nullptr && ! same_stream_load (other, other_path, use_gpu))
    {
        std::fprintf (stderr, "Couldn't load the other model: %s\n", other.error);
        return 1;
    }

    if (direct)
    {
        juce::AudioBuffer<float> other_io { other_path != nullptr ? other.config.n_channels : 0, other_path != nullptr ? other.config.block_samples : 0 };
        other_io.clear();
        const auto block = stream.config.block_samples;
        const auto latency = stream.config.lookahead_samples; // (offline, so no buffering delay)
        const auto num_blocks = (input.getNumSamples() + latency) / block + 1;
        juce::AudioBuffer<float> in { input.getNumChannels(), num_blocks * block };
        juce::AudioBuffer<float> out { input.getNumChannels(), num_blocks * block };
        in.clear();
        for (int ch = 0; ch < in.getNumChannels(); ++ch)
            in.copyFrom (ch, 0, input, ch, 0, input.getNumSamples());
        double total_ms = 0.0, max_ms = 0.0;
        for (int b = 0; b < num_blocks; ++b)
        {
            const float* ins[2] = { in.getReadPointer (0, b * block), in.getReadPointer (1, b * block) };
            float* outs[2] = { out.getWritePointer (0, b * block), out.getWritePointer (1, b * block) };
            if (gap_ms > 0.0)
            {
                const auto until = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration> (std::chrono::duration<double, std::milli> (gap_ms));
                if (spin)
                    while (std::chrono::steady_clock::now() < until) {}
                else
                    std::this_thread::sleep_until (until);
            }
            stream.edit_params.stutter = edit_params.stutter && b >= num_blocks / 2;
            const auto t0 = std::chrono::steady_clock::now();
            same_stream_process (stream, ins, outs);
            const auto ms = std::chrono::duration<double, std::milli> (std::chrono::steady_clock::now() - t0).count();
            total_ms += ms;
            max_ms = juce::jmax (max_ms, ms);

            if (other_path != nullptr)
            {
                other_io.clear();
                same_stream_process (other, other_io.getArrayOfReadPointers(), other_io.getArrayOfWritePointers());
            }
        }
        double signal = 0.0, error = 0.0, output_power = 0.0;
        for (int ch = 0; ch < reference.getNumChannels(); ++ch)
            for (int n = trim; n < reference.getNumSamples() - trim; ++n)
            {
                const auto ref = (double) reference.getSample (ch, n);
                const auto diff = (double) out.getSample (ch, n + latency) - ref;
                signal += ref * ref;
                error += diff * diff;
                output_power += (double) out.getSample (ch, n + latency) * out.getSample (ch, n + latency);
            }
        std::printf ("per block: mean %.1f ms, max %.1f ms\n", total_ms / num_blocks, max_ms);
        std::printf ("output level against the reference: %.1f dB\n", 10.0 * std::log10 (output_power / signal));
        std::printf ("direct, latency %d: SNR against the whole-clip render: %.1f dB\n", latency, 10.0 * std::log10 (signal / error));
        return 0;
    }

    Same_Worker worker {};
    worker.prepare (stream, sample_rate, block_size, headroom_ms);
    const auto latency = worker.get_latency_samples();
    std::printf ("%s, block %d, latency %d samples (%.1f ms)\n", ggml_backend_name (stream.model.backend), block_size, latency, 1000.0 * latency / sample_rate);
    worker.get_edit_params = [edit_params]
    { return edit_params; };
    worker.start();

    // Run past the end of the input by the latency, so the whole clip comes out
    const auto num_samples = input.getNumSamples() + latency;
    juce::AudioBuffer<float> output { input.getNumChannels(), num_samples };
    juce::AudioBuffer<float> io { input.getNumChannels(), block_size };
    const auto block_duration = std::chrono::duration<double> (block_size / sample_rate);
    auto next_callback = std::chrono::steady_clock::now();
    for (int start = 0; start < num_samples;)
    {
        const auto n = juce::jmin (start == 0 ? block_size - misalign : block_size, num_samples - start);
        io.setSize (io.getNumChannels(), n, false, false, true);
        io.clear();
        for (int ch = 0; ch < io.getNumChannels(); ++ch)
            if (start < input.getNumSamples())
                io.copyFrom (ch, 0, input, ch, start, juce::jmin (n, input.getNumSamples() - start));

        next_callback += std::chrono::duration_cast<std::chrono::steady_clock::duration> (block_duration);
        std::this_thread::sleep_until (next_callback);
        worker.process (io);

        for (int ch = 0; ch < io.getNumChannels(); ++ch)
            output.copyFrom (ch, start, io, ch, 0, n);
        start += n;
    }
    worker.stop();

    if (dump_path != nullptr)
    {
        auto* file = std::fopen (dump_path, "wb");
        for (int ch = 0; ch < output.getNumChannels(); ++ch)
            std::fwrite (output.getReadPointer (ch), sizeof (float), (size_t) num_samples, file);
        std::fclose (file);
    }

    // output[n + latency] should match reference[n]
    double signal = 0.0, error = 0.0;
    for (int ch = 0; ch < reference.getNumChannels(); ++ch)
    {
        for (int n = trim; n < reference.getNumSamples() - trim; ++n)
        {
            const auto ref = (double) reference.getSample (ch, n);
            const auto diff = (double) output.getSample (ch, n + latency) - ref;
            signal += ref * ref;
            error += diff * diff;
        }
    }

    std::printf ("SNR against the whole-clip render: %.1f dB\n", 10.0 * std::log10 (signal / error));
    std::printf ("underruns %d, overruns %d, failures %d, longest block %.1f ms, misaligned blocks %d\n", worker.underruns.load(), worker.overruns.load(), worker.failures.load(), (double) worker.max_block_ms.load(), worker.misaligned_blocks.load());
    same_stream_free (stream);
    return 0;
}
