#include <chowdsp_gui/chowdsp_gui.h>

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    Plugin& plugin;

    static constexpr int default_width = 500;
    static constexpr int default_height = 200;
    static constexpr int status_height = 30;

    chowdsp::ParametersView params_view;
    juce::Label status;

    explicit Editor (Plugin& p)
        : AudioProcessorEditor { p },
          plugin { p },
          params_view { plugin.getState(), plugin.getState().params }
    {
        addAndMakeVisible (params_view);
        addAndMakeVisible (status);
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
        params_view.setBounds (bounds);
    }
};
