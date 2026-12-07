#include <chowdsp_plugin_base/chowdsp_plugin_base.h>
#include <chowdsp_math/chowdsp_math.h>
#include <chowdsp_logging/chowdsp_logging.h>

#include "params.h"
#include "same_worker.h"

using State = chowdsp::PluginStateImpl<Params>;

struct Plugin : chowdsp::PluginBase<State>
{
    Plugin() = default;

    ~Plugin() override
    {
        worker.stop();
    }

    void prepareToPlay (double sample_rate, int samples_per_block) override
    {
        worker.stop();
        model_running = false;

        if (stream == nullptr && ! load_model (model_path))
        {
            setLatencySamples (0);
            return;
        }

        // We assume the host runs at the model's rate (44.1 kHz) for now
        const auto& config = stream->config;
        jassert (juce::exactlyEqual (sample_rate, (double) config.sample_rate));

        worker.prepare (*stream, sample_rate, samples_per_block);
        setLatencySamples (worker.get_latency_samples());
        chowdsp::log ("Latency: {} samples ({} from the model, {} for the worker)",
                      worker.get_latency_samples(),
                      config.latency_samples(),
                      worker.extra_latency_samples);

        worker.start();
        model_running = true;
    }

    void releaseResources() override
    {
        // (the model stays loaded, since loading it again takes a while)
        worker.stop();
        model_running = false;
    }

    void processAudioBlock (juce::AudioBuffer<float>& buffer) override
    {
        // Without a model, the audio passes through
        if (! model_running)
            return;

        worker.amount.store (state.params.amount->getCurrentValue(), std::memory_order_relaxed);
        worker.process (buffer);
        chowdsp::BufferMath::sanitizeBuffer (buffer, 20.0f);
    }

    // Not real-time safe: loads the model and runs it once. Any architecture that Same_Stream supports
    // works, since the block size, latency and channel count all come from the model.
    bool load_model (const juce::String& path)
    {
        jassert (! worker.isThreadRunning());
        chowdsp::log ("Loading SAME model: {}", path.toStdString());

        auto new_stream = std::make_unique<Same_Stream>();
        if (! same_stream_load (*new_stream, path.toRawUTF8(), true))
        {
            chowdsp::log ("Couldn't load the model: {}", new_stream->error);
            return false;
        }

        const auto& config = new_stream->config;
        chowdsp::log ("Loaded on {}: {} Hz, {} channels, {} latents per block of {} samples, {} samples of lookahead",
                      ggml_backend_name (new_stream->model.backend),
                      config.sample_rate,
                      config.n_channels,
                      config.latents_per_block,
                      config.block_samples,
                      config.lookahead_samples);
        stream = std::move (new_stream);
        model_path = path;
        return true;
    }

    juce::String get_status() const
    {
        if (stream == nullptr)
            return "No model loaded";
        if (! model_running)
            return "Model not running (see the log)";

        return juce::String { ggml_backend_name (stream->model.backend) }
               + ", latency " + juce::String (1000.0 * getLatencySamples() / getSampleRate(), 1) + " ms"
               + ", slowest block " + juce::String (worker.max_block_ms.load(), 1) + " ms"
               + ", underruns " + juce::String (worker.underruns.load())
               + "\nhost blocks " + juce::String (worker.min_call_samples.load()) + " to " + juce::String (worker.max_call_samples.load())
               + ", misaligned blocks " + juce::String (worker.misaligned_blocks.load())
               + ", failures " + juce::String (worker.failures.load());
    }

    juce::AudioProcessorEditor* createEditor() override;

    chowdsp::Logger logger { { "ChowdhuryDSP/SAME/Logs", "SAME_Log_" } };

    juce::String model_path { SAME_MODEL_PATH };
    std::unique_ptr<Same_Stream> stream {}; // (declared before the worker, so it outlives it)
    Same_Worker worker {};
    bool model_running {};
};

#include "editor.h"

juce::AudioProcessorEditor* Plugin::createEditor()
{
    return new Editor { *this };
}

// This creates new instances of the plugin
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new Plugin();
}
