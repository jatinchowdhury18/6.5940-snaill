# SNAILL: Searching Neural Architectures Intended for Low-Latency

latency-aware neural architecture search for streaming audio autoencoders. candidates are trained for a fixed budget and their latency is measured with onset probes. with approach A, a candidate whose static latency bound is already over the target is skipped before training, and with approach B every candidate is trained. the search then reports the quality versus latency pareto front.

we search two model families, BRAVE [1], a causal convolutional autoencoder from the RAVE family [2], and SAME-S [3], a transformer autoencoder. we also implement a search over a simple wavenet architecture as a toy example to validate the mechanics of the neural architecture search.

final project for MIT 6.5940 (TinyML and efficient deep learning computing), fall 2026, by Jatin Chowdhury, Alex Tung, Facundo Franchino and Suwan Kim.

## install

```bash
pip install -e ".[dev]"
```

the SAME-S task needs a couple more steps, see [SAME-S task setup](#same-s-task-setup) below.

## push-the-button

```bash
./reproduce.sh quick            # toy wavenet search on cpu, no data needed, about 5 minutes
./reproduce.sh brave            # BRAVE search, downloads the BRAVE drumset (620 MB) on first run
./reproduce.sh same DATA_ROOT   # SAME-S search, about 5 hours
```

each run writes to `runs/<name>/`, with every candidate in `results.jsonl`, the front in `pareto.json` and the plot in `pareto.png`. `DEVICE` sets the device for the BRAVE and SAME-S searches (`cuda` by default, or `mps` or `cpu`).

the music behind our SAME-S results comes from a personal library, so it isn't included. build your own from a folder of albums (`SRC/<album>/<track>`, needs `ffmpeg`) and pass the output folder as `DATA_ROOT`.

```bash
python tools/make_dataset.py --src ~/my_music --out data/my_music_2h --hours 2
./reproduce.sh same data/my_music_2h
```

## running a search by hand

```bash
python -m snaill.run --task wavenet --target-ms 4 --target-loss 0.1 --n-evals 40 --out runs/my_search
python -m snaill.plot runs/my_search
```

`python -m snaill.run --help` lists every option. the main ones are `--task`, the latency and quality targets (`--target-ms`, `--target-loss`), the training steps per candidate (`--budget`), the number of candidates (`--n-evals`) and `--no-static-filter`, which turns approach A off so every candidate gets trained. a search resumes from its `results.jsonl` if you run it again with the same `--out`.

## layout

- `snaill/` has the search, the latency analysis and measurement, and the plots
- `snaill/tasks/` has one file per model family (the toy wavenet, SAME-S and BRAVE)
- `tools/` has the dataset builder and the two-stage SAME training script
- `same-engine/` is a C++ (GGML) inference engine for SAME models
- `same-plugin/` is an audio plugin (VST3, AU, CLAP and standalone) built on that engine

## references

1. F. Caspe et al., Designing Neural Synthesizers for Low-Latency Interaction, Journal of the Audio Engineering Society 73(5), 2025. [arXiv 2503.11562](https://arxiv.org/abs/2503.11562)
2. A. Caillon and P. Esling, RAVE, a variational autoencoder for fast and high-quality neural audio synthesis, 2021. [arXiv 2111.05011](https://arxiv.org/abs/2111.05011)
3. J. D. Parker et al., SAME, 2026. [arXiv 2605.18613](https://arxiv.org/abs/2605.18613)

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

## license

MIT (see `LICENSE`), except `snaill/tasks/brave_model.py`. that file ports modules from [acids-rave](https://github.com/acids-ircam/RAVE) (ACIDS-IRCAM), so it keeps RAVE's [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license and can't be used commercially.

the SAME-S task and `same-engine` build on [stable-audio-3](https://github.com/Stability-AI/stable-audio-3) (MIT, copyright (c) 2026 Stability AI), and the engine uses [ggml](https://github.com/ggml-org/ggml) (MIT). `same-plugin` builds against [JUCE](https://juce.com), so plugin binaries also fall under JUCE's license.
