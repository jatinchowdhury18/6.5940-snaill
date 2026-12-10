#pragma once

#include <functional>
#include <semaphore>

#include <juce_audio_basics/juce_audio_basics.h>
#include <chowdsp_buffers/chowdsp_buffers.h>
#include <chowdsp_math/chowdsp_math.h>

#include "same_stream.h"

/**
 * Runs a Same_Stream on a background thread, so that the audio thread never waits on the model
 * (and on the GPU, whose calls aren't real-time safe).
 *
 * The audio thread pushes its input into a FIFO, and wakes the worker once a whole block is
 * there. The worker runs the model on every whole block, and pushes the results into an output
 * FIFO, which the audio thread reads from. The output FIFO starts with some silence, which is
 * the time the worker has to process a block:
 *   - block_samples, since a block's first output sample is due as soon as the block's last
 *     input sample arrives,
 *   - the host's maximum block size, since a block can be completed at the start of a callback
 *     and only be handed over at its end,
 *   - compute_headroom_ms for the model itself (plus any jitter in scheduling the worker).
 * So the latency is the model's (block_samples + lookahead_samples) plus the last two.
 */
struct Same_Worker : juce::Thread
{
    using steady_ticks = std::chrono::steady_clock::duration::rep;

    // The worker spins between blocks instead of sleeping, which keeps one CPU core busy the whole
    // time (fine for a single-instance demo). L1024 P256 on the M1 Pro GPU takes 10 ms per block
    // back to back, but with one block every 93 ms (as in real time) it takes up to 40 to 47 ms if
    // the worker sleeps in between, and up to 30 ms if it spins (over about 780 blocks). About half
    // of the slowdown is the CPU side of ggml's Metal backend while the thread sleeps
    // (test/worker_test.cpp, and --direct --gap-ms 80 [--spin]).
    static constexpr bool spin_between_blocks = true;

    // We assume the host block size is always a power of 2 (seems to be true for Bitwig)
    static constexpr bool assume_constant_host_blocks = true;

    Same_Worker() : juce::Thread { "SAME worker" } {}
    ~Same_Worker() override { stop(); }

    // Not real-time safe. Call while the worker is stopped, and the audio thread isn't in process().
    // compute_headroom_ms is the time the worker gets to process each block (the slowest block for
    // this model and backend, plus some margin).
    void prepare (Same_Stream& new_stream, double sample_rate, int max_block_size, double compute_headroom_ms)
    {
        jassert (! isThreadRunning());
        stream = &new_stream;
        headroom_ms = compute_headroom_ms;
        const auto& config = stream->config;
        const auto block_samples = config.block_samples;

        const auto blocks_line_up = assume_constant_host_blocks && block_samples % max_block_size == 0;
        extra_latency_samples = (blocks_line_up ? 0 : max_block_size) + (int) std::ceil (compute_headroom_ms * 0.001 * sample_rate);
        const auto fifo_size = 2 * (block_samples + extra_latency_samples + max_block_size) + 1;
        in_fifo.setTotalSize (fifo_size);
        out_fifo.setTotalSize (fifo_size);

        // (64 bytes per channel for make_temp_buffer()'s SIMD padding and alignment)
        const auto buffer_bytes = [&config] (int num_samples)
        { return (size_t) config.n_channels * ((size_t) num_samples * sizeof (float) + 64); };
        arena.reset (2 * buffer_bytes (fifo_size) + 2 * buffer_bytes (block_samples));
        in_data = chowdsp::make_temp_buffer<float> (arena, config.n_channels, fifo_size);
        out_data = chowdsp::make_temp_buffer<float> (arena, config.n_channels, fifo_size);
        reset();
    }

    // Not real-time safe. Call while the worker is stopped, and the audio thread isn't in process().
    void reset()
    {
        jassert (! isThreadRunning());
        same_stream_reset (*stream);

        in_fifo.reset();
        out_fifo.reset();
        in_data.clear();
        out_data.clear();
        output_debt = 0;
        samples_pushed = 0;
        min_call_samples = std::numeric_limits<int>::max();
        max_call_samples = 0;
        misaligned_blocks = 0;
        underruns = 0;
        overruns = 0;
        failures = 0;
        max_block_ms = 0.0f;
        while (blocks_ready.try_acquire()) {}

        // the silence at the start of the output (see above)
        const auto write = out_fifo.write (stream->config.block_samples + extra_latency_samples);
        jassert (write.blockSize2 == 0);
    }

    void start()
    {
        startRealtimeThread (juce::Thread::RealtimeOptions {}.withProcessingTimeMs (headroom_ms));
    }

    void stop()
    {
        signalThreadShouldExit();
        blocks_ready.release();
        stopThread (2'000);
    }

    int get_latency_samples() const
    {
        return stream->config.latency_samples() + extra_latency_samples;
    }

    // Audio thread. The buffer's channels are mapped onto the model's (so a mono buffer goes to both
    // channels of a stereo model, and comes back from the first one).
    void process (const chowdsp::BufferView<float>& buffer)
    {
        const auto num_samples = buffer.getNumSamples();
        const auto num_buffer_channels = buffer.getNumChannels();
        const auto num_model_channels = stream->config.n_channels;
        min_call_samples.store (juce::jmin (min_call_samples.load (std::memory_order_relaxed), num_samples), std::memory_order_relaxed);
        max_call_samples.store (juce::jmax (max_call_samples.load (std::memory_order_relaxed), num_samples), std::memory_order_relaxed);

        {
            // (This only overflows if the worker has stalled for a while)
            const auto write = in_fifo.write (juce::jmin (num_samples, in_fifo.getFreeSpace()));
            if (write.blockSize1 + write.blockSize2 < num_samples)
                overruns.fetch_add (1, std::memory_order_relaxed);
            for (int ch = 0; ch < num_model_channels; ++ch)
            {
                const auto* src = buffer.getReadPointer (juce::jmin (ch, num_buffer_channels - 1));
                auto* dst = in_data.getWritePointer (ch);
                std::copy_n (src, write.blockSize1, dst + write.startIndex1);
                std::copy_n (src + write.blockSize1, write.blockSize2, dst + write.startIndex2);
            }
        }

        // Wake the worker when a block has been completed
        const auto block_samples = stream->config.block_samples;
        const auto blocks_before = samples_pushed / block_samples;
        samples_pushed += num_samples;
        if (samples_pushed / block_samples != blocks_before)
        {
            if (samples_pushed % block_samples != 0)
                misaligned_blocks.fetch_add (1, std::memory_order_relaxed); // (completed before the end of this call)
            block_ready_ticks.store (std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
            blocks_ready.release();
        }

        {
            // After an underrun, the samples that were late get skipped, to keep the latency constant
            if (output_debt > 0)
            {
                const auto skip = out_fifo.read (juce::jmin (output_debt, out_fifo.getNumReady()));
                output_debt -= skip.blockSize1 + skip.blockSize2;
            }

            const auto read = out_fifo.read (juce::jmin (num_samples, out_fifo.getNumReady()));
            const auto num_read = read.blockSize1 + read.blockSize2;
            if (num_read < num_samples)
            {
                underruns.fetch_add (1, std::memory_order_relaxed);
                output_debt += num_samples - num_read;
            }
            for (int ch = 0; ch < num_buffer_channels; ++ch)
            {
                const auto* src = out_data.getReadPointer (juce::jmin (ch, num_model_channels - 1));
                auto* dst = buffer.getWritePointer (ch);
                std::copy_n (src + read.startIndex1, read.blockSize1, dst);
                std::copy_n (src + read.startIndex2, read.blockSize2, dst + read.blockSize1);
                std::fill (dst + num_read, dst + num_samples, 0.0f);
            }
        }
    }

    void run() override
    {
        const auto block_samples = stream->config.block_samples;
        while (! threadShouldExit())
        {
            // (Not try_acquire_for(): libc++ polls in that, sleeping for half the time it's waited so far)
            if constexpr (spin_between_blocks)
            {
                while (! blocks_ready.try_acquire())
                {
                }
            }
            else
            {
                blocks_ready.acquire();
            }

            while (! threadShouldExit()
                   && in_fifo.getNumReady() >= block_samples
                   && out_fifo.getFreeSpace() >= block_samples)
            {
                const auto _ = arena.create_frame();
                const auto block_in = chowdsp::make_temp_buffer<float> (arena, stream->config.n_channels, block_samples);
                auto block_out = chowdsp::make_temp_buffer<float> (arena, stream->config.n_channels, block_samples);

                {
                    const auto read = in_fifo.read (block_samples);
                    chowdsp::BufferMath::copyBufferData (in_data, block_in, read.startIndex1, 0, read.blockSize1);
                    chowdsp::BufferMath::copyBufferData (in_data, block_in, read.startIndex2, read.blockSize1, read.blockSize2);
                }

                if (get_edit_params != nullptr)
                    stream->edit_params = get_edit_params();
                if (! same_stream_process (*stream, block_in.getArrayOfReadPointers(), block_out.getArrayOfWritePointers()))
                {
                    failures.fetch_add (1, std::memory_order_relaxed);
                    block_out.clear();
                }

                {
                    const auto write = out_fifo.write (block_samples);
                    chowdsp::BufferMath::copyBufferData (block_out, out_data, 0, write.startIndex1, write.blockSize1);
                    chowdsp::BufferMath::copyBufferData (block_out, out_data, write.blockSize1, write.startIndex2, write.blockSize2);
                }

                // (If the worker is behind, this is measured from a later block, so it's too short)
                const auto block_ready_time = std::chrono::steady_clock::time_point { std::chrono::steady_clock::duration { block_ready_ticks.load (std::memory_order_relaxed) } };
                const auto block_ms = std::chrono::duration<float, std::milli> (std::chrono::steady_clock::now() - block_ready_time).count();
                max_block_ms.store (juce::jmax (max_block_ms.load (std::memory_order_relaxed), block_ms), std::memory_order_relaxed);
            }
        }
    }

    Same_Stream* stream {};
    double headroom_ms {};
    int extra_latency_samples {};

    // The FIFOs' storage (allocated in prepare()), and then the worker's scratch buffers for each
    // block. Only the worker allocates from it while it's running.
    chowdsp::ArenaAllocator<> arena {};

    // Single producer, single consumer: the audio thread writes in_fifo and reads out_fifo,
    // and the worker does the opposite. The buffers are the FIFOs' storage.
    juce::AbstractFifo in_fifo { 1 };
    juce::AbstractFifo out_fifo { 1 };
    chowdsp::BufferView<float> in_data {};
    chowdsp::BufferView<float> out_data {};
    int output_debt {}; // audio thread only
    int64_t samples_pushed {}; // audio thread only

    // Released by the audio thread when there's a whole block to process. (On macOS, a release
    // is an atomic plus a syscall to wake the worker, which doesn't block.)
    std::counting_semaphore<> blocks_ready { 0 };

    // Reads the controls for the latent edit, on the worker thread before every block (so it has to
    // be thread safe, e.g. by reading the parameters' atomics). Set it before start().
    std::function<Latent_Edit_Params()> get_edit_params {};

    // for the editor (reset by reset())
    std::atomic<int> underruns {};
    std::atomic<int> overruns {};
    std::atomic<int> failures {};
    std::atomic<int> misaligned_blocks {}; // blocks that didn't end at the end of a call (see assume_constant_host_blocks)
    std::atomic<int> min_call_samples {}; // the smallest and largest process() calls
    std::atomic<int> max_call_samples {};
    std::atomic<float> max_block_ms {}; // the longest from a block being handed over to its output being ready
    std::atomic<steady_ticks> block_ready_ticks {}; // when the audio thread last handed over a block
};
