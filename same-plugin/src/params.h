#pragma once

#include <chowdsp_plugin_state/chowdsp_plugin_state.h>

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

    // For the latent edit (see latent_edit.h)
    chowdsp::PercentParameter::Ptr amount {
        PID { "amount", 100 },
        "Amount",
        0.0f,
    };

    Params()
    {
        add (model, amount);
    }
};
