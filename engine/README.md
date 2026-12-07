# SAME inference engine (GGML)

C++ inference engine for the SAME auto-encoder.

## Build

```sh
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build engine/build
```

Uses ggml v0.9.9 (fetched with CPM). Uses Metal by default on MacOS.

## Benchmark

```sh
engine/build/same_bench <model.gguf> --module encoder|decoder --latents N [--runs N] [--gpu] [--f16]
```
