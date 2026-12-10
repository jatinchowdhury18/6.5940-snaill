#pragma once

#include <chowdsp_plugin_state/chowdsp_plugin_state.h>

#include "latent_edit.h"
#include "models.h"

struct Params : chowdsp::ParamHolder
{
    // Which model to run (see models.h)
    chowdsp::ChoiceParameter::Ptr model {
        PID { "model", 100 },
        "Model",
        []
        {
            juce::StringArray names;
            for (const auto& info : model_infos)
                names.add (info.name);
            return names;
        }(),
        0,
    };

    // The latent effects (see latent_edit.h)
    chowdsp::TimeMsParameter::Ptr echo_time {
        PID { "echo_time", 100 },
        "Echo Time",
        chowdsp::ParamUtils::createNormalisableRange (50.0f, 500.0f, 150.0f),
        250.0f,
    };
    chowdsp::PercentParameter::Ptr echo_feedback { PID { "echo_feedback", 100 }, "Echo Feedback", 0.0f };
    chowdsp::TimeMsParameter::Ptr blur {
        PID { "blur", 100 },
        "Blur",
        chowdsp::ParamUtils::createNormalisableRange (0.0f, 200.0f, 50.0f),
        0.0f,
    };
    chowdsp::BoolParameter::Ptr stutter { PID { "stutter", 100 }, "Stutter", false };
    chowdsp::TimeMsParameter::Ptr stutter_time {
        PID { "stutter_time", 100 },
        "Stutter Time",
        chowdsp::ParamUtils::createNormalisableRange (20.0f, 500.0f, 100.0f),
        60.0f,
    };
    chowdsp::PercentParameter::Ptr stutter_mix { PID { "stutter_mix", 100 }, "Stutter Mix", 0.5f };

    Params()
    {
        add (model, echo_time, echo_feedback, blur, stutter, stutter_time, stutter_mix);
    }

    // Thread safe (reads the parameters' atomics)
    Latent_Edit_Params get_edit_params() const
    {
        return {
            .echo_ms = echo_time->getCurrentValue(),
            .echo_feedback = echo_feedback->getCurrentValue(),
            .blur_ms = blur->getCurrentValue(),
            .stutter = stutter->get(),
            .stutter_ms = stutter_time->getCurrentValue(),
            .stutter_mix = stutter_mix->getCurrentValue(),
        };
    }
};
