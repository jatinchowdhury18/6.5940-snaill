#pragma once

#include <chowdsp_plugin_state/chowdsp_plugin_state.h>

struct Params : chowdsp::ParamHolder
{
    // For the latent edit (see latent_edit.h)
    chowdsp::PercentParameter::Ptr amount {
        PID { "amount", 100 },
        "Amount",
        0.0f,
    };

    Params()
    {
        add (amount);
    }
};
