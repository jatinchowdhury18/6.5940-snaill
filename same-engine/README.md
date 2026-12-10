# SAME inference engine (GGML)

C++ inference engine for the SAME auto-encoder.

Models trained with snaill also have an encoder shortcut: a strided linear map (kernel = stride) from each latent's input patches straight to that latent, added to the encoder block's output. Without it, encoders with larger strides don't train from scratch, since every latent starts as an input-independent constant. It's loaded only if the GGUF has the `shortcut` tensors, so the released SAME models still work.

## Build

```sh
cmake -S same-engine -B same-engine/build -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake --build same-engine/build
```

Uses ggml v0.9.9 (fetched with CPM). Uses Metal by default on MacOS.

## Benchmark

```sh
same-engine/build/same_bench <model.gguf> --module encoder|decoder --latents N [--runs N] [--gpu] [--f16]
```
