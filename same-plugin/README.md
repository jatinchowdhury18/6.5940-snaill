# SAME plugin

Prototype plugin that passes audio through a SAME autoencoder (encode, then decode) with the GGML engine in `../same-engine`.

## Build

```sh
cmake -B build -G "Ninja Multi-Config"
cmake --build build
```

Builds VST3, AU, CLAP and Standalone. The host has to run at 44.1 kHz (the model's rate). The models (`src/models.h`) are loaded from disk, from `SAME_MODELS_DIR` (a CMake cache variable, `runs/export` by default).
