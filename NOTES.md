# SNAILL notes

Decisions, results for the report, and open items. PLAN.md tracks the plan and progress.

**Code state (2026-12-01):** the experiment code behind the results below is commit e74de20 on `same-training` (snapshot before cleanup). The `tools/same_s_*.py`, `make_teacher.py`, `prune_same_s.py` and `reinit_ladder.py` scripts named below, and the `/tmp/snaill_probe` scripts, now live in `scratch/` (git ignored, not committed). They need the snapshot's task options. The dataset is in `data/test_music_2h` (git ignored). The cleaned up task keeps the paper loss at the paper's settings plus waveform MSE (weight 10), lr 1e-4, the Stage 1 adversarial set, and `frame_depth_db` in validation.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-30 | Use stable-audio-3's SAME code, installed `--no-deps` at `77e0398` | Its `torch==2.7.1` pin clashes with our torch 2.11 |
| 2026-11-30 | Tasks can override the static bound (`StaticInfo.latency_bound_samples`). SAME-S uses `future` | An autoencoder reconstructs an onset near where it happened, so `past + future` double counts |
| 2026-11-30 | `NOISE_FLOOR = 1e-6` for dead probes | Near silent probes were flagged as false lookahead violations |
| 2026-11-30 | 2 h dataset from the personal library, split by album | Enough for the search; album split avoids leaking mix and mastering |
| 2026-11-30 | SAME reconstruction loss only (no adversarial, distillation, semantic, contrastive) | No training code released; the rest is too costly for a short per-candidate budget |
| 2026-11-30 | Search loss: 4 STFT sizes (64 to 2048) at 50% overlap | About 3x cheaper than the paper's 7 at 75%. Superseded: 50% overlap caused the patch-edge buzz, use 75% (see "For the report") |
| 2026-11-30 | Follow the released SAME-S config over the paper (differential attention on) | They disagree; the weights are what we compare against |
| 2026-11-30 | First search space: patch, stride, chunk (1, 2, 4), shift, decoder conv, depth, width, latent size | Chunking and patching set the latency |
| 2026-11-30 | Validation score excludes the complex distance term (`val_score`); training keeps it | Its value barely depends on error size (about 4 at 40 dB and 0 dB SNR), but its gradient still helps |
| 2026-11-30 | Keep `kl_weight = 0.01`, and log `train_kl` | No weight in the paper. Weighted, it's about 0.4% of the loss early in training |
| 2026-11-30 | Fix compression at 32x like SAME-S: `latent_dim = 2 × patch × stride / 32`, no longer searched | Otherwise the search drifts to low compression (the best proxy config compressed 2x) |
| 2026-11-30 | Compression is a search choice (8x, 16x, 32x), with one search per level (`--task-kwargs '{"compressions": [32]}'`) | Lower compression always wins on loss, so levels are compared as separate loss vs latency fronts |
| 2026-11-30 | Patch size fixed at 64 (`patch_sizes` task argument). Still holds on 2026-12-01: P256 S4 and the SAME-S architecture stay stuck at lr 1e-4 too | Patch 128 and 256 at stride 4 or more don't train in 3000 steps. Patch 64 at strides 2 to 16 covers the same samples per latent (128 to 1024). Cost: 4x more tokens than patch 256 for the same latent rate |
| 2026-11-30 | Strides 2, 4, 8 (`strides` task argument) | P64 S16 is stuck at 3000 steps (6.66), like the large patches. Stride 4 is untested but sits between 2 and 8, which both learn. 126 configs within 100 ms at one compression level with widths 128 and 256 |
| 2026-12-01 | Paper loss settings (7 FFT sizes, 75% overlap) for training | 50% overlap made the loss weight frame centres more, which put patch-locked energy at positions 0 and 32. Cost: 0.28 s per step vs about 0.18 for P64 S2 w256 d4 on MPS |
| 2026-12-01 | lr 1e-4, not 1e-3 | 1e-3 is unstable for the SAME-S architecture (overfit test) and spiky for P64 S2; the released weights collapse at 1e-4 and above when fine-tuned. The lr sweep never went below 3e-4 |
| 2026-12-01 | Keep MPS | 0.28 s per step vs 0.66 on CPU for P64 S2 w256 d4 with the paper loss |
| 2026-11-30 | (Superseded 2026-12-01: lr 1e-4) Training defaults lr 1e-3, warmup 100, budget 3000 steps | lr sweep. At 1000 steps two runs of the same config and seed scored 2.40 and 3.40 (MPS nondeterminism). At 3000, P64 S2 agreed (2.38, 2.44) but P64 S8 didn't (2.43, 2.81): configs that escape the plateau late stay noisy |
| 2026-11-30 | 5 hour runs: one compression level, widths 128 and 256 (`--task-kwargs '{"compressions": [32], "widths": [128, 256]}'`) | Width 512 takes 20 to 26 min per candidate. About 7 min average without it, so about 40 candidates per run, from 153 configs within 100 ms |

## For the report

- **SAME-S latency comes from chunked attention.** Attention only mixes latents within a chunk of 2, and the shifted layers extend that. The encoder and decoder each look up to 2 latents ahead, plus 1 latent of buffering and 1 patch from the decoder conv: `5 × 4096 + 255 = 20735` samples (470 ms).
- **Baseline reproduced** (`tools/same_s_baseline.py`): measured 470.1 ms max (466.3 mean) against a 470.2 ms bound. Validation score 1.88 (search loss settings), 2.89 (paper settings), both without the complex distance term.
- **Exact static latency for the whole space** (`receptive_field`): matches perturbation tests on 26 configs (`tools/same_s_check_rf.py`). 1845 of 2610 valid configs are within 100 ms.
- **What 3000 steps sounds like** (`tools/same_s_inspect.py`, 4 test clips of 6 s, `runs/same_s_inspect/`):

  | Model | Val score | NMSE dB | SI-SDR dB | LSD dB | Mel L1 dB |
  |---|---|---|---|---|---|
  | SAME-S (released) | 1.91 | -9.3 | 8.9 | 7.0 | 4.0 |
  | P64 S2 32x | 2.50 | -7.7 | 6.9 | 10.0 | 6.7 |
  | P64 S8 32x | 2.97 | -6.1 | 5.5 | 10.1 | 6.9 |
  | P256 S4 32x (stuck) | 6.85 | 2.8 | -43.7 | 11.2 | 8.6 |

  Patch 64 models track the waveform below about 500 Hz as well as SAME-S, then lose level above 1 kHz (about -5 dB, and -15 dB above 10 kHz). Harmonics in the mids are blurred and the gaps between them fill with noise. SAME-S stays within about 3 dB everywhere.
- **Block edge artifacts** (`tools/same_s_artifacts.py`, `runs/same_s_artifacts/`). The 3000 step patch 64 models (decoder conv off) jump at every patch edge (output step size 3.4 to 3.8x normal there, relative to the original) and their error has peaks of +11 to +12 dB at the patch rate (689 Hz and harmonics), plus smaller spikes at latent and chunk edges. SAME-S shows none (edge jump 0.91, +2 dB).
- **Longer training and the decoder conv** (`runs/same_s_long.jsonl`, checkpoints in `runs/ckpt_long/`, audio in `runs/same_s_inspect_long/`, artifacts in `runs/same_s_artifacts_long/`). P64 S2 C2 shift d4 w256 32x, lr 1e-3, trained to 12000 steps with and without the decoder conv:

  | Model | 1000 | 3000 | 6000 | 12000 | Edge jump (patch) | Patch-rate peak dB | LSD dB | Mel L1 dB |
  |---|---|---|---|---|---|---|---|---|
  | SAME-S (released) | | | | 1.88 | 0.91 | +2.1 | 7.0 | 4.0 |
  | Decoder conv | 3.36 | 2.37 | 2.22 | 2.18 | 2.68 → 2.34 | +11.3 → +11.0 | 9.8 → 9.2 | 6.6 → 5.9 |
  | No decoder conv | 3.40 | 2.44 | 2.23 | 2.17 | 3.41 → 2.55 | +11.9 → +10.3 | 10.0 → 9.2 | 6.7 → 6.2 |

  (Arrows are 3000 → 12000 steps.) The score keeps improving but flattens out after 6000 steps, about 0.3 above SAME-S. The buzz at the patch rate doesn't go away with either change, so it's structural, not a matter of training time. The top octave stays about 15 dB down at 12000 steps too. The waveform metrics get slightly worse with training (SI-SDR 7.0 → 6.4) while the spectral ones improve, because the loss is all spectral.
- **The 3000 step ranking doesn't hold across strides.** P64 S8 C2 shift conv d4 w256 32x scores 7.09, 4.03, 2.48 and 2.16 at 1000, 3000, 6000 and 12000 steps: last at 3000 and 6000, tied for first at 12000. At 12000 steps it has the best metrics of the three (LSD 8.7, mel L1 5.6, SI-SDR 7.1) and the same patch-rate buzz (+11.5 dB, edge jump 2.07). Within stride 2, conv vs no conv stays within noise at every budget. A short budget search therefore favours small strides because they learn faster, not because they end up better.
- **For SAME, latency is almost all architectural**, so approach A does most of the work and approach B should add little.
- **Pitfalls worth a sentence:**
  - stable-audio-3 silently drops the decoder conv when `width == 2 × patch_size`
  - float32 rounding in batched kernels leaks about 1e-7 into neighbouring chunks, so perturbation tests need float64
  - the decoder adds noise even in eval mode, which breaks silence subtraction
  - numpy 1.26 on Python 3.14 silently squared clips of 33k samples or more in place (`clip**2` in `ClipDataset.sample`), because its temporary elision misreads 3.14's borrowed references. Training and validation clips (24576 samples) were below its 256 KB threshold, so no reported result was affected. Fixed with `np.square`
- **Training cost** (batch 4): MPS with compile 60 to 140 ms per step, CPU 145 to 365 ms.
- **Short vs long training** (`tools/same_s_proxy_check.py`, 10 configs within 100 ms, 2 seeds, `runs/same_s_proxy.jsonl`):

  | Budget | Spearman vs 1000 | Top 3 overlap | Seed 0 vs seed 1 | s/run |
  |---|---|---|---|---|
  | 100 | 0.73 | 2/3 | 0.42 | 28 |
  | 300 | 0.88 | 2/3 | 0.98 | 69 |
  | 1000 | 1.00 | 3/3 | 0.95 | 211 |

  At 100 steps the ranking is mostly noise. At 300 it is stable across seeds and close to the 1000 step ranking. Half the configs are still near the initial loss (about 7) at 1000 steps, and all of them have stride 4 or 8.

## Plan after the night of 2026-11-30 (not started)

**Status:** no training setup we have produces artifact-free models from scratch. Reconstruction-only training (any overlap, lr, length, distillation through the same loss, postfilter, 8x compression) gives buzz of 12 to 18 dB on our measure (SAME-S 3.4) and a dull high band, because the loss prefers no high band to a wrong one and doesn't constrain how high band energy is spread across a patch. Adversarial training is the only thing that cut the buzz a lot (7.2 dB from scratch at 3000 steps, weight 0.1, rpgan), at about 4x the cost per step and with worse reconstruction. It's being continued to 9000 steps (`adv_scratch_cont`).

**Gate:** don't run the NAS until one config trained with our recipe sounds acceptable. Everything after the search depends on that.

**Proposed search, if the gate passes with a two-stage recipe** (reconstruction proxy for the search, adversarial finishing for the finalists):
- Space: P64; strides 2, 4, 8; chunk 1, 2, 4; shift; decoder conv; depth 2, 4, 6; width 128, 256; one compression level per search (32x, or relax to 16x or 8x: 8x scored 2.34 vs 2.69 at 3000 steps and buzzed the same).
- Proxy: reconstruction only, paper loss, lr 1e-4, 3000 steps. About 0.28 s per step for w256 d4 on MPS (less for smaller ones), so about 10 to 14 min per candidate and 25 to 35 candidates in 6 to 8 hours.
- Justification for a reconstruction proxy: the buzz and dull high band come from the loss and look the same across every P64 variant (12 to 18 dB), so they don't separate architectures. The proxy ranks how well an architecture reconstructs. Needs a ranking check at lr 1e-4 with the paper loss (the old one was lr 1e-3, 50% overlap): about 6 configs at 3000 vs 9000 steps, roughly 3 hours.
- Finalists (Pareto front plus top-k): adversarial finishing, then listening and the buzz measure. `tools/same_s_rescore.py` for extra seeds.

**Open work before the gate can pass:** the adversarial setup. Our discriminator is the MS-STFT part of the paper's only. The paper adds PQMF subband and chroma discriminators, and later patched-waveform ones at prime sizes. Prime periods with our period discriminator at weight 1.0 didn't help (buzz 9.6, val 4.74). Loss balancing is untested.

## Paper training pipeline vs ours (2026-12-01)

Every item in the paper's training description (arXiv 2605.18613, Secs. 3.2, 3.3, 4.1, 4.2), and its task options. "Chosen" marks a value the paper doesn't give.

| Paper | Ours | Status |
|---|---|---|
| MRSTFT: 7 FFT sizes 32 to 2048, 75% overlap, SC + adaptive log magnitude + IF/GD, K-weighting, L/R + M/S | `loss_fft_sizes=FFT_SIZES`, `loss_overlap=0.75` | Same |
| SoftNorm bottleneck, KL with 0.4 on the channel term, noise 5e-2 in training, 1e-3 at inference | stable-audio-3 bottleneck | Same. Outer KL weight not given (chosen 0.01) |
| Relativistic softplus GAN (Eqs. 8, 9), feature matching (Eq. 10), adversarial coefficient 1 (Eq. 11) | `adv_loss="rpgan"`, `adv_weight=1`, `fm_weight` | Same. lambda_fm not given (chosen 5, Oobleck's) |
| Stage 1 and 2 discriminators: MS-STFT 128 to 2048, PQMF, 48-bin chroma (7) | `disc_stage=1` | PQMF band count, filter, layers and the chroma computation not given (chosen: 16 band Kaiser PQMF, STFT conv stack, Gaussian pitch class filterbank) |
| Stage 3 discriminators: STFT 128/1024/4096, chroma at octaves 1/5/9, patched waveform at 29/443/953 (transformer based), PQMF (10) | `disc_stage=3` | Conv versions, not transformer based |
| Adversarial from the start of Stage 1 | `adv_start=0` | Same |
| Cautious AdamW, betas (0.9, 0.95), wd 1e-4; discriminator betas (0.8, 0.99) | `optimizer="cautious"`, `adam_betas`, `weight_decay`, `disc_betas` | Same. Discriminator wd not given (chosen 1e-4) |
| Inverse square root schedule | `schedule="inv_sqrt"`, `warmup` | Same shape. Peak lr and warmup not given (chosen 1e-4, 100) |
| EMA weights | `ema_decay` | Decay not given (chosen 0.999 for short runs) |
| Semantic regression: 1x1 conv regressors from z to chroma (octaves 1/5/9, 128 bins, 8192 FFT) and 32-band mel ILD | `semantic_weight`, `same_semantic.py` | lambda_i, octave convention and normalisation not given (chosen, see the module docstring) |
| SAME-S Stage 1: latent distillation `|z_S - z_T|_1` from SAME-L, cross-decoded terms at 0.25 | `teacher="same-l"`, `latent_weight`, `cross_weight`, `distill_weight` | Only for the SAME latent shape. D_T(z_S) left out (needs the 426M SAME-L decoder every step). Distillation weight not given |
| Stages 2 and 3: decoder only, 100k steps each | `decoder_only=True` with `--init` | Same |
| Stage 3: synthetic linear chirps, 100 Hz to 22 kHz, 2 to 6.5 octaves, -24 to -6 dBFS | `chirps=n` | Fraction of the batch not given |
| Flow-matching alignment and contrastive losses | Not implemented | For diffusion usability of the latents, not reconstruction |
| Batch 1024, 500k + 100k + 100k steps, 19,500 h, 32 H100 | Batch 4, a few thousand steps, 2 h of music, one Mac | Not reachable |

**Decoder bisection: the paper's reconstruction loss traps training (2026-12-01, `tools/reinit_ladder.py`, `runs/ckpt_ladder/`).** Released SAME-S, encoder frozen, part of the decoder re-initialised, and only the re-initialised part trained (lr 1e-4, batch 4, 500 steps, target the SAME-S output). Every level has a known solution, the released weights. Val (paper loss, released 2.89):
- Output mapping only: 16.2, 4.4, 3.0 at 0, 250, 500 steps. Learns.
- Output mapping + last decoder block, paper loss: 16.2, 10.2, 10.1. Stuck at the same plateau as from scratch. Also stuck at lr 3e-5 (10.1) and 1e-5 (10.3), and with decoder mask noise off (10.1).
- Same level, normalised waveform MSE to the SAME-S output instead: 16.2, **7.3, 5.7**, still falling.
- Same level, one paper loss term at a time: contrast 10.4, 10.3; log magnitude 11.4, 11.0; IF + GD 11.5, 11.1; cd 14.9, 13.0 (slow, still falling); all but cd 10.2, 10.1.

So the training loop, data, optimizer and device train this block (MSE does), and the paper's MRSTFT loss doesn't. Our loss matches the paper's Eqs. 2 to 7, including cd's normaliser (Eq. 7: "the stop-gradient standard deviation of |X−Y|²"). Every term is invariant to the overall error scale: contrast and log magnitude are normalised by the signal (the paper says so), IF and GD compare phase differences between neighbouring frames and bins, and cd is normalised by the residual itself. None of them pushes the error down directly, which fits silence scoring better than wrong structure and the outputs being polarity invariant. In the paper this loss never trained a model alone: SAME-L had adversarial and semantic losses at batch 1024 for 500k steps, and SAME-S was distilled from SAME-L.

The released decoder writes its output in its last block: output token RMS 0.005 to 0.009 after blocks 0 to 4, 0.217 after block 5 (latent tokens 0.16 rising to 23). So learning the decoder means learning that last block's attention from the latent tokens to the output tokens, which is the level that fails.

CPU vs MPS gradients agree (loss to 3e-5; the fresh block's gradients within 0.4%, 1% with compile). The released blocks' saturated q/k DyT parameters differ by 57 to 93%, with tiny gradients. Noted, not the cause.

**Frame artifact measure** (`tools/same_s_framecheck.py`, on inspect WAVs): depth = std of the output's band energy (above 2 kHz) vs position in the patch, in dB over the original's (its finite-average floor). At P=64: SAME-S 5.9, papermse_3k 19.3, adv_3k_night 22.4, plain_3k 25.0. That matches the listening order (papermse better than plain, all audible, SAME-S clean). Synthetic patch-edge gain pulses on SAME-S's output (`--inject`): depths 0.1, 0.25, 0.5, 1, 2 measure 8.9, 14.3, 19.5, 24.4, 28.4 dB (`runs/P64S2_papermse_inspect3k/inject_*`). Audibility threshold not yet set by listening.

**Loss application checked** (`/tmp/snaill_probe/losscheck.py`): output aligned with input (best lag 0) for SAME-S and P64; the loss gradient reaches the whole clip (last eighth gets about 2x) and every patch position (0.72 to 1.54 of the mean); the training forward and validation give SAME-S identical loss parts. Against the real audio the loss charges: 1 sample shift 1.29, patch-rate HF pulse 1.95, HF removed 4.28, silence 9.45, polarity flip 0.60.

**L1 (only SAME-S's linear output head relearned, 500 steps, lr 1e-4) with different losses** (val, HF ratio, depth at P=256; SAME-S 1.91, 1.00, 5.6): paper 2.05, 0.40, 8.8; paper + log-STFT (DAC-style, fixed floor, FFT 16 to 2048) 2.30, 0.35, 9.4; log-STFT alone 8.34, 0.32, 7.8 (magnitude only, so the phase is wrong); paper + 7 paper discriminators 2.63, 0.45, 11.0. The target is exactly linear in the head's input (the released head), yet no loss gets the high band back in 500 steps. Hypothesis, untested: low energy directions converge slowly (optimisation, not loss choice).

**L1 with waveform MSE to the cached SAME-S output, 2000 steps** (`L1_mse_long`; NMSE, SI-SDR, HF ratio, depth at 500/1000/1500/2000): NMSE -8.3, -9.3, -9.5, -9.6 dB (SAME-S -9.3), depth 8.5, 6.1, 4.9, 4.9 (SAME-S 5.6), HF ratio 0.28, 0.24, 0.26, 0.26. So the frame artifact goes away with enough steps at this level (convergence), but the high band doesn't come back. Not the training noise: without bottleneck and mask noise, identical at 1000 steps (HF 0.25, depth 6.1). **Cause found:** the cached target has whole-track context and SAME-S on a 0.5 s clip doesn't. On 8 train clips, cache vs live-on-clip NMSE is -3.7 dB (cache vs original -4.1, live vs original -4.0; HF ratio cache 0.89, live 0.995). The part of the target that depends on audio outside the clip, mostly high band fine phase, is unpredictable from the clip, and MSE's optimum for it is zero. The same holds for MSE to the original: no codec at our scale predicts high band phase (SAME-S itself is at -4 dB NMSE on these clips with a full high band). So MSE dulls the high band, while the SAME terms avoid MSE but trap training. Next: MSE on the low band only (`wave_lowpass_hz`) plus a scale-sensitive magnitude loss for the high band.

**MDCT synthesis head** (`mdct` config key, `MDCTPretransform` in `same_s.py`): each token's 2P outputs are P MDCT coefficients per channel of a 2P-sample sine-windowed frame centred on its patch, overlap-added at hop P (perfect reconstruction, error 1e-6). Same decoder size as the patched head. Receptive field + P/2 each way, analytic matches the perturbation measurement exactly on 3 configs (671, 735, 287).

**Stride budget scaling for the search** (2026-12-01, `runs/scaling/`, P64 C2 shift conv w256 d4 32x, cleaned up task: paper loss + waveform MSE 10, lr 1e-4; val, depth at each 1000 steps). S2: 6.25, 5.80 at 1000, 2000 (depth 15.9, 14.1). S8: 8.22, 7.43, 7.06, 6.58, 5.83, 4.95, 4.52, 4.26 at 1000 to 8000 (depth 16 to 17 throughout). S8 matches S2's 2000-step score at about 5000 steps, 2.5x, so steps = base x (stride / 2)^0.66 (`budget_stride_exponent`). Linear would favour S8 (8000 steps: 4.26 vs 5.80) and square root would penalise it (4000 steps: 6.58). One architecture and one matching point, so a heuristic. Step times on MPS: S2 0.27 to 0.34 s, S4 0.25 to 0.31, S8 0.22 to 0.26 (w256, d4 to d6). Stride barely changes the frame artifact (S2 14 to 16, S8 16 to 17 on the validation clips, where released SAME-S is 3.3).

**Longer training doesn't remove the artifact from scratch** (P64 S2 w256 d4, paper loss + waveform MSE 10, continued from 3000 steps, optimizer restarted; val, HF ratio, depth at 3000/4500/6000/7500 total): val 2.26, 2.22, 2.14, 2.14; HF 0.03, 0.05, 0.04, 0.05; depth 19.3, 20.0, 20.1, 20.3. Unlike L1 (depth 8.5 to 4.9 in 1500 steps on SAME-S's features), depth stays flat. Stopped at 7500.

**MDCT head A/B** (P64 S2 w256 d4, paper loss + waveform MSE 10, 3000 steps; val, HF ratio, depth): MDCT 3.02, 0.04, 19.2 vs waveform head 2.26, 0.03, 19.3 (1000 steps: 19.4 vs 20.8). Smooth frame joins don't reduce the artifact. Dropped.

**Released SAME-S weights at other strides** (output level vs input, NMSE): stride 16: 0.1, -8.8 dB; 8: +19.7, +19.8; 4: +18.4, +18.5; 2: +21.6, +21.7. The output is about 20 dB too loud and unrelated to the input, so inheriting the weights gives no head start. Fine-tuning the whole model at stride 2 (paper loss + MSE 10 to SAME-S run live on the same clip, `live_teacher`): lr 3e-5 and 1e-5 both still +16 to +17 dB NMSE at 250 steps. Stopped.

**P64 S2 from scratch, 3000 steps** (val, NMSE, SI-SDR, HF ratio, depth): paper loss + waveform MSE (weight 10) 2.26, -8.7, 8.0, 0.03, 19.3 (best reconstruction so far, still audible artifacts, dull); the same plus Cautious AdamW, inverse sqrt, EMA 0.999, 7 discriminators: val 8.53 at 3000 steps (worse; too many changes at once, EMA and the lr decay confound it).

**Refuted today:** new token init std 1 on the frozen encoder decoder (10.0 at 1000 steps vs 9.85), the full paper Stage 1 recipe on the SAME-S architecture (silent at -30 dB through 1000 steps), the same plus a waveform MSE to the input (silent at 250 steps).

**Frozen SAME-S encoder, width 256 depth 4 decoder from scratch** (reconstruction + SAME-S output distillation, lr 1e-4, `frozenenc_d256x4`): val 9.95, 9.85, 9.73, 9.71, 9.83, 10.12 at 500 to 3000 steps. A P256 decoder stays stuck even with good latents and no encoder saddle, so the saddle isn't the main cause of the large patch plateau.

**Depth pruning the released SAME-S** (`tools/prune_same_s.py`): removing one block from each side gives val 17 to 18 untrained (released 2.89). Removing a single block from one side: encoder 4.4 to 17.6 (block 2 cheapest), decoder 7.1 to 18.3 (block 4 cheapest). Depth 3 fine-tuned for 1500 steps at lr 3e-5 with distillation: 10.6 to 14.0. Not a usable route, and it would keep SAME-S's 4096-sample frames and latency anyway.

## Open

- **`kl_weight`:** at 0.01 the regularizer barely acts. Revisit if latents drift (watch `train_kl`).
- **Paper review** (arXiv 2605.18613, read from the HTML text on 2026-11-30, not a paraphrase):
  - **Loss:** `same_loss.py` matches Section 3.1 term by term (Eqs. 2 to 7): spectral contrast, adaptive log magnitude with detached sigma, IF and GD as unit phasor cosine distances with a detached, mean-normalized geometric-mean magnitude weight, and `L_cd` normalized by the detached std of `|X-Y|^2`. Also K-weighting, and L/R plus mid/side. 7 FFT sizes (32 to 2048) at 75% overlap. Unweighted sum.
  - **Bottleneck:** stable-audio-3's `SoftNormBottleneck` matches Eq. 1 (0.4 on the channel axis term) and the noise (5e-2 in training, 1e-3 at inference). The paper gives no weight for `L_kl`.
  - **SAME-S was not trained from scratch.** Stage 1 distills it from a frozen SAME-L: `L1(z_S, z_T)` on the latents, plus MRSTFT and adversarial losses on cross-decoded outputs `D_T(z_S)`, `D_S(z_T)` and `D_S(z_S)` vs `D_T(z_T)`, each weighted 0.25. Plus semantic regression losses.
  - **Adversarial from the start** (Stage 1): relativistic paired GAN with softplus (Eqs. 8, 9), feature matching (weight `lambda_fm` not given). 7 discriminators: Encodec MS-STFT at 5 sizes (128 to 2048), PQMF subband, chroma. Stages 2 and 3 fine-tune the decoder only (encoder frozen), 100k steps each, the last with a transformer discriminator and synthetic chirps.
  - **Optimizer:** Cautious AdamW, betas (0.9, 0.95), weight decay 1e-4 (discriminator betas (0.8, 0.99)), inverse square root schedule, EMA. **No learning rate given.** 500k + 100k + 100k steps at batch 1024 on 0.56 s clips, 19,500 h of data.
  - **TRB output tokens** are "perturbed with Gaussian noise" in both encoder and decoder. The released config has noise only in the decoder (0.01) and `variable_stride` true (one shared output token).
- **Fine-tuning the released SAME-S (test 1,** `tools/same_s_audit.py`, paper loss settings, batch 4, 500 steps, `runs/same_s_audit.jsonl`). Val score from 2.89 at step 0: lr 1e-5 improves it (2.62 at 100 to 500 steps), so the loss is consistent with how SAME-S was trained. lr 1e-4 collapses by step 200 (17.6), and 1e-3 by step 100 (20.3). With the paper's betas (0.9, 0.95) and weight decay 1e-4, lr 1e-4 still collapses, at step 300. Traced: the gradient at the output waveform stays normal, but the network's Jacobian blows up (gradient at the latents up to 10,000x, then more in the encoder) and the output level jumps, so it's an instability inside the transformer, not in the loss. The released model's q/k DyT norms have alpha up to 12 and gamma up to 27 and are nearly fully saturated, so attention logits can reach thousands (close to hard argmax), and those parameters don't move during the collapse. Reading: the released weights only tolerate a small lr, as expected at the end of an inverse square root schedule. Not established: whether the same sharp attention causes the plateau when training from scratch (test 2).
- **Overfitting one clip (test 2,** `tools/same_s_audit.py --clips 1`, paper loss settings, 2000 steps from scratch, val on the same clip, `runs/same_s_audit.jsonl`). Val score at 2000 steps (min along the way):

  | Model | lr 1e-3 | lr 1e-4 |
  |---|---|---|
  | SAME-S architecture (P256 S16 w768 d6) | 4.48, unstable throughout (15 to 18 for 1000 steps) | **0.73**, smooth |
  | P256 S4 w256 d4 (stuck on real data) | 1.53 (flat after 400 steps) | **1.13**, still falling |
  | P64 S2 w256 d4 (learns on real data) | 1.07 (0.44 at 1400, then a spike to 4.85) | **0.48**, smooth |

  Every architecture can fit a clip, including the ones stuck on real data, so the plateau isn't an inability to optimize at all. lr 1e-3, our default, is unstable for the SAME-S architecture and spiky for P64 S2. lr 1e-4 is smooth for all three. The lr sweep only covered 3e-4 to 3e-3. Not yet tested: the stuck configs and the SAME-S architecture on real data at lr 1e-4.
- **Overfit clips don't buzz, real-data models do, on the same clip** (`runs/same_s_audit_overfit/`). All six overfit models are within about 3 dB of the original's patch-rate modulation, with a full high band. Run A at 3000 steps on real data, on that same clip: +22.5 dB (50% overlap) and +12.4 dB (75% overlap). So memorizing a clip avoids the buzz, but that says nothing about training on real data.
- **Real data at lr 1e-4 with the paper loss** (P64 S2 C2 shift conv d4 w256 32x, 3000 steps, `runs/ckpt_audit/realdata_P64S2_lr1e-4_paperloss.pt`, audio in `runs/same_s_inspect_lr1e-4/`). Paper loss val 9.27, 6.70, 5.93, 5.66, 5.40, 3.97 at 500 to 3000 steps (SAME-S: 2.89), still falling. On the fast loss settings, as in the earlier tables: 2.65 (lr 1e-3: 2.45 to 2.52). Buzz +11.8 dB (lr 1e-3: 16.8 at 75% overlap, 21.1 at 50%; SAME-S 1.5), edge jump 1.31, high band 22% of the original's energy. Smoother training and a lower buzz, but not fixed, and slower to learn in 3000 steps.
- **Night of 2026-11-30, P64 S2 C2 shift conv d4 w256 32x, lr 1e-4, paper loss** (`runs/same_s_night.jsonl`, `runs/ckpt_night/`, audio in `runs/night_inspect_*`). Buzz is `same_s_inspect.py`'s `buzz_db` on 4 test clips of 6 s (SAME-S: 3.4 on this measure), HF ratio is energy above 2 kHz relative to the original (SAME-S: 1.00):

  | Run | Steps | Val score (fast settings) | Buzz dB | HF ratio |
  |---|---|---|---|---|
  | Plain | 3000 | 2.69 | 14.9 | 0.33 |
  | Plain | 6000 | 2.64 | 16.9 | 0.47 |
  | Distillation from SAME-S (cached teacher output as a second target, weight 1) | 3000 | 2.53 | 10.3 | 0.15 |

  | Postfilter, 32 channels | 3000 | 2.50 | 17.1 | 0.30 |
  | Adversarial from scratch (rpgan, MS-STFT discriminator, weights 0.1 / 5.0, paper discriminator betas) | 3000 | 3.77 | **7.2** | 0.29 |

  The adversarial run has the lowest buzz but worse reconstruction (SI-SDR 4.2 vs 6.5 dB), its discriminator wins (D loss 0.21, G adversarial loss rising to 6.7), it costs about 4x per step, and its spectrogram shows steady tones (horizontal lines) in the high band. **Every model trained on real data loses the mid-band harmonics** (mel bins 30 to 60, about 700 Hz to 2.5 kHz, -15 to -20 dB) and reconstructs below that well, see `runs/night_inspect_adv/clip1_spectrograms.png`. **Not the explanation:** a fixed per-patch waveform. 13% of the high band of the plain and postfilter models is one waveform repeated every patch (SAME-S 0.2%), and they output -40 dBFS on silence (SAME-S -93 dBFS), but subtracting that template (estimated on val clips) leaves the buzz measure unchanged. **Hypothesis:** a 128-sample latent window can't resolve tonal content at 32x (8 numbers per 256 stereo samples), while SAME-S's 4096-sample window can. Testing at 8x.
  | 8x compression (z32), otherwise plain | 3000 | 2.34 | 17.8 | 0.23 |

  8x reconstructs better but buzzes just as much, so the latent capacity hypothesis is wrong.
- **The SAME-S architecture doesn't train from scratch with our recipe** (released config, lr 1e-4, paper loss, `runs/ckpt_audit/realdata_SAMES_arch_lr1e-4_paper.pt`): paper loss val 10.7, 10.1, 11.1, 10.4, 10.2, 10.2 at 500 to 3000 steps (released weights: 2.89, P64 S2 at 3000 steps: 3.97). The plateau isn't specific to our small large-patch configs. The paper never trained SAME-S on reconstruction alone (latent distillation from SAME-L, semantic regression). Random branch init (`branch_init_std` 0.02) on P256 S4 was still stuck at 1000 steps (val 7.34), so the zero-init saddle isn't the whole story.
- **Our reconstruction loss alone dulls the high band, even from a good model.** The released SAME-S fine-tuned with it (lr 1e-5, 500 steps, `runs/night_inspect_sames_ft/`): val 1.91 to 1.70, SI-SDR 8.9 to 9.7 dB, buzz 3.4 to 2.1 dB, but HF ratio 1.00 to 0.70, mel L1 4.0 to 5.3 dB, LSD 7.0 to 7.7 dB. The paper's adversarial losses are what counteract this.
- **What the reconstruction loss sees (measured, paper settings, 4 test clips of 6 s).** Changing the original's high band (above 2 kHz): removed 2.15, replaced by noise of the same power **4.60**. Bands: removing 0 to 500 Hz 5.46, 500 Hz to 2 kHz 2.16, 2 to 8 kHz 2.15, 8 to 22 kHz 0.54. Flattening a model's high band energy across patch positions (buzz 15.0 to 8.5 dB on plain_3k, 7.1 to 4.8 on adv01_3k) changes the loss by under 0.01. So (1) high band with the wrong fine structure costs twice as much as no high band, which pushes a model that can't predict it toward a dull output (all our models: 15 to 47% of the original's high band energy; even SAME-S fine-tuned with it drops to 70%), and (2) how the remaining high band energy is spread across a patch is free, so the buzz is unconstrained. This is the usual reason neural codecs need adversarial training, and the paper uses it from step 0. An extra log envelope loss (`HFEnvelopeLoss` in `same_loss.py`, per band, 8-sample hop) didn't help: it also doesn't see the flattening (1.188 vs 1.192) and charges more for plausible noise than for removal (3.0 vs 1.45). Not used.
- **Released SAME-S weights at other strides** (`override_stride`, chunk 2): val about 11 at strides 8, 4, 2 without fine-tuning (16: 1.88). Bounds with patch 256: stride 4 chunk 2 is 122 ms (8x), stride 2 chunk 2 is 64 ms (4x). Fine-tuning at stride 2 from the released weights at lr 1e-5 (the highest lr test 1 found stable): paper loss val 17.99 to 16.30 in 1000 steps, too slow to be useful.
- **Adversarial from scratch, continued** (weight 0.1, rpgan, discriminator restarted at 3000 steps, `adv_scratch_cont`): val 3.77, 3.16, 2.87, 2.79 and buzz 7.2, 8.7, 10.9, 14.3 dB at 3000, 4000, 6000, 9000 total steps (audio at 9000 in `runs/night_inspect_adv9k/`). The buzz rises again as reconstruction improves, so this discriminator setup doesn't hold it down. **Two-stage** (6000 reconstruction steps, then the same adversarial setup, `twostage_6k_adv`): buzz 16.9, 15.0, 11.9, 13.3 dB at 0, 500, 1000, 2000 adversarial steps, other metrics unchanged.
- **Adversarial weight 1.0 from scratch** (rpgan, STFT discriminators): worse than 0.1 at 3000 steps (val 5.41 vs 3.77 on fast settings, buzz 11.9 vs 7.2 dB).
  Longer training doesn't remove the buzz, at lr 1e-4 or 1e-3. Distillation lowers it a little but doesn't fix it. The plain run came out polarity inverted (NMSE +6 dB on every clip, SI-SDR normal): the loss can't tell `x` from `-x`, because magnitudes and phase differences are both unchanged. Harmless for listening, but NMSE needs a sign check.
  New code: `tools/make_teacher.py` (caches SAME-S output for whole tracks, windowed with context, identical to a whole-track pass), `ClipDataset(teacher=...)` and `sample_with_teacher`, task options `teacher`, `distill_weight`, `recon_weight`, `adv_loss` ("rpgan" is the paper's), `disc_betas`, and the config key `postfilter` (channels; stable-audio-3's own postfilter crashes, so `PostFilter` in `same_s.py` reimplements it as a residual that starts as the identity; adds 45 samples each way to `receptive_field`, checked by perturbation).
- **Training starts at a saddle point (measured).** stable-audio-3 zero initialises every transformer branch output (attention `to_out`, the feed-forward output layer). Then the decoder's outputs, the learned output tokens, don't depend on the latents, so at step 0 the output is exactly the same for any input and the encoder's gradient is exactly 0 (checked for P64 S2 and P256 S4). Training has to escape this saddle from reconstruction alone. SAME-S never had to: Stage 1 has a latent distillation loss against SAME-L and semantic regression from the latents, which give the encoder a gradient directly. **Hypothesis, being tested:** this is the large patch plateau (stuck models' outputs are unrelated to the input, SI-SDR -35 to -47 dB). It would also mean test 2 (overfitting one clip) wasn't a test of the encoder, since a decoder can memorize one clip while ignoring its input. Task option `branch_init_std` (default 0) gives those weights a small random init instead.
- **P256 S4 C2 shift conv d4 w256 32x at lr 1e-4, paper loss, default init: still stuck** (val 7.43 at 1000, 7.06 at 3000 on fast settings, SI-SDR -35 dB), so lr alone doesn't fix the plateau.
- **Builder check (test 3):** `same_config(BASELINE_CONFIG)` with `variable_stride` true and `dec_mask_noise` 0.01 (now optional config keys) loads the released weights with all keys matching and gives bit-identical output. Our search configs differ from the release in those two options only.
- **Training setup:** plain AdamW, constant lr, batch 4, clipping 1.0. The paper uses Cautious AdamW, an inverse square root schedule, EMA and batch 1024. The constant lr keeps `train_eval_multi` equal to separate runs.
- **Validation is small:** 16 clips from 3 albums. The seed agreement result will show whether that's enough.
- **Real-time compute is not checked.** MACs are a rough estimate. Benchmark the Pareto candidates with the C++ engine.
- **Not in the search space yet:** attention masks inside a chunk, encoder conv, head size.
- **Large patches plateau** (`tools/same_s_lr_sweep.py`, `runs/same_s_lr_sweep.jsonl`, 32x configs, 100 step warmup). Patch 128 and 256 stay at a score of about 6 to 7 after 3000 steps at every lr. Patch 64 escapes, even at stride 8 with the same latent rate as patch 128 stride 4. The stuck models get the magnitude right (logmag about 0.4) but not the phase (IF about 3.3, GD about 1.2). lr 3e-3 is worse everywhere, and 1e-3 is a little better than 3e-4 on the configs that escape. With short budgets the search would rule out large patches, which is a bias, not a result. The proxy check was run before the compression fix and needs a rerun once the budget and lr are picked.
- **Large patch plateau, ruled out** (`runs/same_s_patch_diag.jsonl`): not width or the patch map (width 512 and 768 stay stuck, 768 diverges by 3000 steps), not a train/eval mismatch (the training loss is stuck too), not the phase terms (still stuck with them ramped in over 1000 steps or off for all 3000), and not clipping (both learning and stuck configs are clipped every step and look the same for 400 steps). Cleanest contrast: P64 S8 learns and P128 S4 doesn't, with the same latent shape and chunking. Only the output patches per latent differ (8 of 64 samples vs 4 of 128). Not compression either: P128 and P256 at stride 4 stay stuck at 8x and 16x.
- **Adversarial loss** (`snaill/tasks/same_adv.py`, task options `adv_weight`, `fm_weight`, `adv_start`, `disc_lr`, script `tools/same_s_adv.py`). Encodec style multi-scale complex STFT discriminator (FFT 128 to 2048), hinge loss, feature matching, weights 0.1 and 5.0 from Stable Audio's Oobleck configs. Fine-tuning run A's 12000 step checkpoint for 500 steps cut the residual's patch-rate tone from +11.0 to +2.4 dB, but that metric missed the audible buzz. The buzz is the high band's energy pulsing at the patch rate (`modulation_db` in `same_s_artifacts.py`, relative to the original): +20.6 dB at 12000 steps, +14.5 after 1000 adversarial steps, SAME-S +1.5. Period discriminators (HiFi-GAN style, including one at the patch size) and adversarial weight 1.0 made little difference within 500 steps. The adversarial loss costs about 4x per step (0.7 s vs 0.18 s).
- **The buzz came from the 50% loss overlap.** At 50% overlap, squared Hann windows don't sum to a constant, so the loss weights energy at frame centres more. `torch.stft` centres frames at multiples of the hop, and every clip starts on a patch edge, so the centres always land on positions 0 and 32 of a 64-sample patch. The models put their high band there: about 3.5x the average at the edge, 2x at the middle, 0.2x in between. At 75% overlap (the paper's setting) squared Hann windows do sum to a constant, and training from scratch at 3000 steps gave edge jump 1.11 (50% overlap: 2.68, SAME-S: 0.91) with no peaks at 0 and 32. What's left: the high band still varies with position in the patch, not tied to the edges (modulation +16.8 dB), and holds only 24% of the original's energy (SAME-S: 96%). Audio in `runs/same_s_inspect_overlap/` (1000 steps) and `runs/same_s_inspect_overlap3k/` (3000 steps).
- **Before the overnight run:** (1) set `loss_overlap` to 0.75. Every result above at 50% overlap, including the rankings, should be rerun. Decide whether the adversarial loss is needed for the remaining high band gap, and how to fit its cost into a candidate's budget. (2) The 3000 step budget flips the ranking across strides (see "For the report"), so the budget or the search setup has to change.
- **The all zero output scores 4.81**, better than the stuck models. The phase terms are weighted by magnitude, so silence pays almost nothing for phase.
- **Measured latency can exceed the bound** for undertrained candidates (8.1 ms vs a 7.2 ms bound in the `snaill.run` smoke test). The bound assumes the output responds by the onset, and a barely trained model responds later. This is not a lookahead violation.
- **numpy upgraded to 2.5.5** (1.26 doesn't support Python 3.14). The `np.square` fix in `data.py` stays as a guard. SAME-S validation is unchanged (1.88).
- **Untested:** CUDA.
- **WaveNet:** 7 of 8 candidates in one check run measured 0 ms. Not investigated.
