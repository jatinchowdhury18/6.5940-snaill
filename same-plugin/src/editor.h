#include <chowdsp_gui/chowdsp_gui.h>

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    Plugin& plugin;

    static constexpr int default_width = 500;
    static constexpr int default_height = 500;
    static constexpr int stutter_height = 50;
    static constexpr int status_height = 45;

    chowdsp::ParametersView params_view;
    juce::Label status;

    // Holds the stutter on while it's pressed (the Stutter parameter is a toggle otherwise)
    juce::TextButton stutter_button { "Stutter (hold)" };

    explicit Editor (Plugin& p)
        : AudioProcessorEditor { p },
          plugin { p },
          params_view { plugin.getState(), plugin.getState().params }
    {
        addAndMakeVisible (params_view);
        addAndMakeVisible (status);
        addAndMakeVisible (stutter_button);
        stutter_button.onStateChange = [this]
        {
            auto& stutter = *plugin.getState().params.stutter;
            const auto down = stutter_button.isDown();
            if (down == stutter.get())
                return;
            stutter.beginChangeGesture();
            stutter.setValueNotifyingHost (down ? 1.0f : 0.0f);
            stutter.endChangeGesture();
        };
        status.setJustificationType (juce::Justification::centred);

        setSize (default_width, default_height);
        timerCallback();
        startTimerHz (4);
    }

    ~Editor() override = default;

    void timerCallback() override
    {
        status.setText (plugin.get_status(), juce::dontSendNotification);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
    }

    void resized() override
    {
        auto bounds = getLocalBounds();
        status.setBounds (bounds.removeFromBottom (status_height));
        stutter_button.setBounds (bounds.removeFromBottom (stutter_height).reduced (10, 5));
        params_view.setBounds (bounds);
    }
};
