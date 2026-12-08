#include <chowdsp_plugin_base/chowdsp_plugin_base.h>
#include <chowdsp_math/chowdsp_math.h>
#include <chowdsp_logging/chowdsp_logging.h>

#include "params.h"
#include "same_worker.h"

using State = chowdsp::PluginStateImpl<Params>;

struct Plugin : chowdsp::PluginBase<State>
{
    Plugin()
    {
        model_change_callback = state.addParameterListener (*state.params.model,
                                                            chowdsp::ParameterListenerThread::MessageThread,
                                                            [this]
                                                            { switch_model(); });
    }

    ~Plugin() override
    {
        worker.stop();
    }

    void prepareToPlay (double sample_rate, int samples_per_block) override
    {
        // The latency isn't reported to the host (it changes with the model)
        setLatencySamples (0);

        prepared_sample_rate = sample_rate;
        prepared_block_size = samples_per_block;
        if (! models_loaded)
        {
            load_models();
            models_loaded = true;
        }

        pause_audio();
        start_model();
        resume_audio();
    }

    void releaseResources() override
    {
        // (the models stay loaded, since loading them again takes a while)
        pause_audio();
        worker.stop();
        model_running = false;
        resume_audio();
    }

    void processAudioBlock (juce::AudioBuffer<float>& buffer) override
    {
        // While the message thread is switching models, the output is silent
        audio_in_process.store (true);
        if (audio_paused.load())
        {
            audio_in_process.store (false);
            buffer.clear();
            return;
        }

        // Without a model, the audio passes through
        if (model_running)
        {
            worker.amount.store (state.params.amount->getCurrentValue(), std::memory_order_relaxed);
            worker.process (buffer);
            chowdsp::BufferMath::sanitizeBuffer (buffer, 20.0f);
        }
        audio_in_process.store (false);
    }

    // Message thread
    void switch_model()
    {
        if (! models_loaded)
            return; // (prepareToPlay() starts whichever model is selected)

        pause_audio();
        start_model();
        resume_audio();
    }

    // Message thread, with the audio thread paused. Starts the worker on the selected model.
    void start_model()
    {
        worker.stop();
        model_running = false;

        running_model = state.params.model->getIndex();
        auto* stream = streams[(size_t) running_model].get();
        if (stream == nullptr)
            return;

        // We assume the host runs at the models' rate (44.1 kHz) for now
        const auto& config = stream->config;
        jassert (juce::exactlyEqual (prepared_sample_rate, (double) config.sample_rate));

        worker.prepare (*stream, prepared_sample_rate, prepared_block_size, model_infos[(size_t) running_model].headroom_ms);
        chowdsp::log ("Running the {} model. Latency: {} samples ({} from the model, {} for the worker)",
                      model_infos[(size_t) running_model].name,
                      worker.get_latency_samples(),
                      config.latency_samples(),
                      worker.extra_latency_samples);
        worker.start();
        model_running = true;
    }

    // Stops the audio thread from using the worker (it outputs silence instead), and waits for it to
    // finish the call that it's in. (Not suspendProcessing(): the CLAP wrapper doesn't take the
    // callback lock.)
    void pause_audio()
    {
        audio_paused.store (true);
        while (audio_in_process.load())
            std::this_thread::yield();
    }

    void resume_audio()
    {
        audio_paused.store (false);
    }

    // Not real-time safe: loads all the models, and runs each once. Any architecture that Same_Stream
    // supports works, since the block size, latency and channel count all come from the model.
    void load_models()
    {
        for (size_t i = 0; i < model_infos.size(); ++i)
        {
            const auto& info = model_infos[i];
            const auto path = juce::File { SAME_MODELS_DIR }.getChildFile (info.file).getFullPathName();
            chowdsp::log ("Loading the {} model: {}", info.name, path.toStdString());

            auto stream = std::make_unique<Same_Stream>();
            if (! same_stream_load (*stream, path.toRawUTF8(), info.use_gpu))
            {
                chowdsp::log ("Couldn't load the model: {}", stream->error);
                continue;
            }

            const auto& config = stream->config;
            chowdsp::log ("Loaded on {}: {} Hz, {} channels, {} latents per block of {} samples, {} samples of lookahead",
                          ggml_backend_name (stream->model.backend),
                          config.sample_rate,
                          config.n_channels,
                          config.latents_per_block,
                          config.block_samples,
                          config.lookahead_samples);
            streams[i] = std::move (stream);
        }
    }

    juce::String get_status() const
    {
        if (! models_loaded)
            return "Models not loaded yet";
        if (! model_running)
            return "Model not running (see the log)";

        const auto* stream = streams[(size_t) running_model].get();
        return juce::String { ggml_backend_name (stream->model.backend) }
               + ", latency " + juce::String (1000.0 * worker.get_latency_samples() / prepared_sample_rate, 1) + " ms"
               + ", slowest block " + juce::String (worker.max_block_ms.load(), 1) + " ms"
               + ", underruns " + juce::String (worker.underruns.load())
               + "\nhost blocks " + juce::String (worker.min_call_samples.load()) + " to " + juce::String (worker.max_call_samples.load())
               + ", misaligned blocks " + juce::String (worker.misaligned_blocks.load())
               + ", failures " + juce::String (worker.failures.load());
    }

    juce::AudioProcessorEditor* createEditor() override;

    chowdsp::Logger logger { { "ChowdhuryDSP/SAME/Logs", "SAME_Log_" } };

    // (declared before the worker, so they outlive it)
    std::array<std::unique_ptr<Same_Stream>, model_infos.size()> streams {};
    bool models_loaded {};

    Same_Worker worker {};
    double prepared_sample_rate {};
    int prepared_block_size {};

    // These only change on the message thread, while the audio thread is paused
    int running_model {};
    bool model_running {};

    std::atomic<bool> audio_paused {};
    std::atomic<bool> audio_in_process {};

    chowdsp::ScopedCallback model_change_callback;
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
