# SNAILL: Searching Neural Architectures Intended for Low-Latency

## SAME-S task setup

The SAME-S task uses the model code from
[stable-audio-3](https://github.com/Stability-AI/stable-audio-3). That package pins
`torch==2.7.1`, so install it without its dependencies, and install the ones the SAME code
needs through the `same` extra:

```bash
pip install -e ".[same]"
pip install --no-deps "stable-audio-3 @ git+https://github.com/Stability-AI/stable-audio-3@77e0398c26f7d22d801ec1bb036307e8b231f741"
```

`torchaudio` must match the installed `torch` version.
