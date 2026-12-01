"""SAME-S task

Reference model: stabilityai/SAME-S, code in the stable-audio-3 repo
(stable_audio_3/models/autoencoders.py: TransformerResamplingBlock, SAMEEncoder, SAMEDecoder)
Install: see README (stable-audio-3 is installed with --no-deps)

Baseline structure (BASELINE_CONFIG):
 - 44.1 kHz stereo, patched into 256 sample patches
 - Encoder and decoder each have one resampling block, stride 16 (1 latent = 4096 samples)
 - 6 non causal transformer layers, attention within chunks of 2 latents,
   last 3 layers shifted by 1 latent (chunk_midpoint_shift)
 - Decoder mapping is a kernel 3 conv over patches (conv_mapping)

Search space: patch size (64 by default), stride, chunk size (in latents), midpoint shift,
decoder conv, depth, width, compression (8x, 16x or 32x, SAME-S is 32x). The latent size follows from
the compression. The latency bound comes from receptive_field(), which follows
the chunk structure exactly (see its docstring).

Training: the SAME reconstruction loss (same_loss.py, with fewer STFT resolutions than the
paper by default, for speed) plus the softnorm KL-like latent regularizer, on random clips
from a dataset built by tools/make_dataset.py (data_root).
Without data_root it falls back to synthetic noise and sines, for quick tests.
"""

from __future__ import annotations

import contextlib
import math
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..analysis import StaticInfo, count_params
from ..data import ClipDataset
from ..space import Choice, Config, SearchSpace
from ..task import Task
from .same_loss import SameReconLoss

# MPS FFTs warn about resizing their output on every call. Harmless
warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

# The released SAME-S, in this task's config terms (load the weights with load_pretrained)
BASELINE_CONFIG: Config = {
    "patch_size": 256,
    "stride": 16,
    "chunk_latents": 2,
    "shift": True,
    "dec_conv": True,
    "depth": 6,
    "width": 768,
    "latent_dim": 256,
}

# Input values per latent value. SAME-S: 2 channels x 4096 samples into 256 values
COMPRESSION = 32


def latent_dim(config: Config) -> int:
    """Latent size from the config's compression ratio (COMPRESSION if it has none), unless
    the config sets the size directly (the baseline and old configs do)"""
    if "latent_dim" in config:
        return config["latent_dim"]
    return 2 * config["patch_size"] * config["stride"] // config.get("compression", COMPRESSION)


# Fast loss settings for the search. The paper uses FFT 32 to 2048 with 75% overlap
FAST_FFT_SIZES = (64, 256, 1024, 2048)
FAST_OVERLAP = 0.5


def same_config(config: Config) -> dict:
    """snaill config to a stable-audio-3 autoencoder config (the "model" part)"""
    P, S = config["patch_size"], config["stride"]
    Z = latent_dim(config)
    common = {
        "channels": config["width"],
        "c_mults": [1],
        "strides": [S],
        "latent_dim": Z,
        "transformer_depths": [config["depth"]],
        "differential": True,
        "dyt": True,
        "dim_heads": 64,
        # Released SAME-S: variable_stride True (one shared output token) and decoder
        # mask_noise 0.01. Optional config keys, so existing configs keep their keys
        "variable_stride": config.get("variable_stride", False),
        "chunk_size": config["chunk_latents"] * S,  # In patches
        "chunk_midpoint_shift": config["shift"],
        "mask_noise": 0.0,
    }
    return {
        "pretransform": {"type": "patched", "config": {"patch_size": P, "channels": 2}},
        "encoder": {"type": "same", "config": {"in_channels": 2 * P, **common}},
        "decoder": {
            "type": "same",
            # dec_width and dec_depth (optional) size the decoder on its own, e.g. for a small
            # decoder on a frozen SAME-S encoder (SameSTask(frozen_encoder=...))
            "config": {"out_channels": 2 * P, "sinusoidal_blocks": [0], "conv_mapping": config["dec_conv"],
                       **common, "mask_noise": config.get("dec_mask_noise", 0.0),
                       "channels": config.get("dec_width", config["width"]),
                       "transformer_depths": [config.get("dec_depth", config["depth"])]},
        },
        "bottleneck": {
            "type": "softnorm",
            "config": {"dim": Z, "noise_augment_dim": 0, "noise_regularize": True,
                       "auto_scale": True, "freeze": False},
        },
        "latent_dim": Z,
        "downsampling_ratio": P * S,
        "io_channels": 2,
    }


def val_score(parts: dict[str, float]) -> float:
    """Validation score: the reconstruction loss without the complex distance term (cd).
    cd is normalized by its own spread, so its value barely depends on the error size
    (about 4 at both 40 dB and 0 dB SNR). It stays in the training loss. No KL term either"""
    return sum(v for k, v in parts.items() if k != "cd")


def has_dec_conv(config: Config) -> bool:
    """stable-audio-3 replaces the decoder mapping with nn.Identity when its input and output
    channels match (width == 2 * patch_size, stereo), so then there is no conv"""
    return config["dec_conv"] and config["width"] != 2 * config["patch_size"]


def _block_deps(i: int, C: int, shift: bool, depth: int) -> tuple[int, int]:
    """Latents [lo, hi] that latent i of one resampling block (encoder or decoder) depends on

    Attention only mixes tokens within a chunk of C latents. Without the shift every layer
    uses chunks aligned at multiples of C. With the shift, the first depth // 2 layers use the
    aligned chunks and the rest use chunks offset by C / 2 latents"""
    def aligned(lo: int, hi: int) -> tuple[int, int]:
        return C * (lo // C), C * (hi // C) + C - 1

    if not shift:
        return aligned(i, i)
    h = C // 2
    m = (i + h) // C  # Shifted chunk m covers latents [C m - h, C m - h + C - 1]
    lo, hi = C * m - h, C * m - h + C - 1
    if depth // 2 == 0:
        return lo, hi
    return aligned(lo, hi)


class MDCTPretransform(nn.Module):
    """Patching on the encoder side, and an MDCT synthesis head on the decoder side

    Encode is stable-audio-3's PatchedPretransform (raw patches of P samples). Decode reads each
    token's 2P outputs as P MDCT coefficients per channel of a 2P-sample frame centred on its
    patch (sine window, hop P), and overlap-adds the frames. MDCT with this window is a
    perfect reconstruction lapped transform (time domain aliasing cancellation), so every output
    sample is a blend of two frames and there are no hard edges at patch boundaries. Same
    number of decoder outputs as the patched head. Cost: each output patch also depends on the
    next and previous token (receptive_field adds one patch each way)"""

    def __init__(self, patch_size: int, channels: int = 2) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.channels = channels
        self.downsampling_ratio = patch_size
        self.io_channels = channels
        self.encoded_channels = channels * patch_size
        self.enable_grad = True
        N = patch_size
        n = torch.arange(2 * N, dtype=torch.float64)[:, None]
        k = torch.arange(N, dtype=torch.float64)[None, :]
        win = torch.sin(math.pi * (n + 0.5) / (2 * N))
        basis = math.sqrt(2 / N) * win * torch.cos(math.pi / N * (n + 0.5 + N / 2) * (k + 0.5))  # [2N, N]
        self.register_buffer("basis", basis.float(), persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        P = self.patch_size
        x = F.pad(x, (0, (-x.shape[-1]) % P))
        B, C, T = x.shape
        return x.reshape(B, C, T // P, P).permute(0, 1, 3, 2).reshape(B, C * P, T // P)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        N = self.patch_size
        B, _, L = z.shape
        coef = z.reshape(B * self.channels, N, L)
        frames = torch.einsum("nk,bkl->bnl", self.basis, coef)  # [B C, 2N, L]
        y = F.fold(frames, output_size=(1, (L + 1) * N), kernel_size=(1, 2 * N), stride=(1, N))
        # Frame l starts at l N - N / 2, so it is centred on patch l
        y = y.reshape(B, self.channels, -1)[..., N // 2 : N // 2 + L * N]
        return y


class PostFilter(nn.Module):
    """Waveform postfilter after unpatching (optional config key "postfilter": channels).
    Same structure as stable-audio-3's PatchedPretransform postfilter (whose ResidualUnit call
    is broken in this version): a kernel 7 conv, residual units at dilations 1, 3, 9, a kernel
    7 conv. Residual around the input, with the last conv zero initialised, so it starts as
    the identity. Non-causal, reaching POSTFILTER_REACH samples each way"""

    def __init__(self, channels: int, io_channels: int = 2) -> None:
        super().__init__()
        from stable_audio_3.models.blocks import ResidualUnit, WNConv1d

        self.net = nn.Sequential(
            WNConv1d(io_channels, channels, kernel_size=7, padding=3),
            *[ResidualUnit(channels, channels, dilation=d) for d in (1, 3, 9)],
            nn.ELU(),
            nn.Conv1d(channels, io_channels, kernel_size=7, padding=3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


POSTFILTER_REACH = 3 + 3 * (1 + 3 + 9) + 3  # Kernel 7 convs and the dilated residual units


def receptive_field(config: Config) -> tuple[int, int]:
    """(past, future) in samples, exact for the chunked SAME blocks

    For every output patch: the decoder conv (kernel 3 if dec_conv) reaches the neighbouring
    patches, those patches' latents depend on decoder latents through the decoder chunks, and
    each latent depends on input latents through the encoder chunks. Everything else
    (patching, linear maps, bottleneck) is pointwise per patch or per latent.
    future = last input sample an output sample needs, minus that output sample (max over all)
    past = output sample minus the first input sample it needs (max over all)
    Computed over one period (C latents) far from the sequence start"""
    P, S, C = config["patch_size"], config["stride"], config["chunk_latents"]
    shift, depth = config["shift"], config["depth"]
    R = P * S
    k = 1 if has_dec_conv(config) else 0
    base = 8 * C  # Latent index far from the start
    past = future = 0
    for q in range(base * S, (base + C) * S):  # Output patches in one period
        frames = {(q + d) // S for d in range(-k, k + 1)}
        dec = [_block_deps(f, C, shift, depth) for f in frames]
        lat_lo, lat_hi = min(d[0] for d in dec), max(d[1] for d in dec)
        enc = [_block_deps(j, C, shift, depth) for j in range(lat_lo, lat_hi + 1)]
        in_first = min(e[0] for e in enc) * R
        in_last = (max(e[1] for e in enc) + 1) * R - 1
        future = max(future, in_last - q * P)
        past = max(past, q * P + P - 1 - in_first)
    if config.get("mdct", False):
        # MDCTPretransform: frames are centred on their patches, so an output sample also
        # sees the neighbouring token's frame up to half a patch away (measured exactly)
        past, future = past + P // 2, future + P // 2
    if config.get("postfilter", 0):
        # Each output sample sees pre-filter samples up to REACH away, and the max over
        # samples shifts by exactly that
        past, future = past + POSTFILTER_REACH, future + POSTFILTER_REACH
    return past, future


@contextlib.contextmanager
def no_noise(model: nn.Module):
    """Turn off the bottleneck noise and the resampling blocks' mask noise (restored after)
    Needed for measure_latency, which subtracts the response to silence"""
    from stable_audio_3.models.autoencoders import TransformerResamplingBlock

    blocks = [m for m in model.modules() if isinstance(m, TransformerResamplingBlock)]
    saved = (model.bottleneck.noise_regularize, [b.mask_noise for b in blocks])
    model.bottleneck.noise_regularize = False
    for b in blocks:
        b.mask_noise = 0.0
    try:
        yield
    finally:
        model.bottleneck.noise_regularize = saved[0]
        for b, v in zip(blocks, saved[1]):
            b.mask_noise = v


class SameSTask(Task):
    name = "same_s"
    sample_rate = 44100

    def __init__(
        self,
        data_root: str | None = None,
        checkpoint: str = "same-s",  # stable-audio-3 model id (or a dir with model_config.json + model.safetensors)
        clip_len: int = 24576,  # SAME-S training segment (0.56 s)
        batch_size: int = 4,
        lr: float = 1e-3,  # Best of 3e-4, 1e-3, 3e-3 in tools/same_s_lr_sweep.py
        adam_betas: tuple[float, float] = (0.9, 0.999),  # Paper: (0.9, 0.95)
        weight_decay: float = 0.01,  # AdamW default. Paper: 1e-4
        warmup: int = 100,  # Linear lr warmup steps, then constant
        phase_ramp: int = 0,  # Ramp the IF and GD loss terms from 0 to 1 over this many steps
        val_clips: int = 16,
        kl_weight: float = 0.01,  # Not given in the paper
        loss_fft_sizes: tuple[int, ...] = FAST_FFT_SIZES,
        loss_overlap: float = FAST_OVERLAP,
        compile: bool = False,  # torch.compile the training forward pass (helps on MPS)
        compressions: tuple[int, ...] = (8, 16, 32),  # Pin one to search a single level
        # Patch 128 and 256 don't train within a short budget at stride 4 or more (NOTES.md)
        patch_sizes: tuple[int, ...] = (64,),
        strides: tuple[int, ...] = (2, 4, 8),  # Patch 64 at stride 16 doesn't train in 3000 steps either
        widths: tuple[int, ...] = (128, 256, 512),  # 512 costs 2 to 3x more per step
        # Adversarial training (same_adv.py), off when adv_weight and fm_weight are 0.
        # Defaults from Stable Audio's Oobleck autoencoder configs
        adv_weight: float = 0.0,
        fm_weight: float = 0.0,
        adv_start: int = 0,  # Step at which the discriminator starts
        disc_lr: float = 1e-4,
        adv_loss: str = "hinge",  # "hinge" or "rpgan" (the paper's relativistic softplus)
        disc_betas: tuple[float, float] = (0.5, 0.9),  # Paper: (0.8, 0.99)
        # Period discriminators (waveform folded into rows of this many samples). The value
        # "patch" means the candidate's patch size
        disc_periods: tuple[int | str, ...] = (),
        paper_discs: bool = False,  # Add the PQMF and chroma discriminators (the paper's Stage 1 set)
        # Use this released model's encoder and bottleneck, frozen, and train the decoder only
        # (like the paper's Stages 2 and 3). The config must match its encoder
        frozen_encoder: str | None = None,
        # Distillation target: the cached output of a teacher (tools/make_teacher.py). The
        # loss is recon_weight * L(y, x) + distill_weight * L(y, teacher(x))
        teacher: str | None = None,
        distill_weight: float = 0.0,
        recon_weight: float = 1.0,
        # Std of a random init for the transformer branch outputs (attention to_out and the
        # feed-forward output layer), which stable-audio-3 zero initialises. 0 keeps its init.
        # With every branch at zero the output ignores the input and the encoder gets no
        # gradient, so training starts at a saddle point (NOTES.md)
        branch_init_std: float = 0.0,
        # The paper's training setup (all off by default so earlier results stay comparable)
        optimizer: str = "adamw",  # "adamw" or "cautious" (Cautious AdamW, also for the discriminator)
        schedule: str = "constant",  # "constant" or "inv_sqrt" (both after the linear warmup)
        ema_decay: float = 0.0,  # Validate (and return) EMA weights. Decay not given in the paper
        semantic_weight: float = 0.0,  # Chroma and ILD regression from the latents (same_semantic.py)
        # 1 or 2: the paper's Stage 1 and 2 set of 7 discriminators, 3: its Stage 3 set of 10
        # (conv versions). 0: the set given by disc_periods and paper_discs
        disc_stage: int = 0,
        decoder_only: bool = False,  # Freeze the encoder and bottleneck (the paper's Stages 2 and 3)
        chirps: int = 0,  # Synthetic linear chirps appended to each batch (the paper's Stage 3)
        # Latent distillation (the paper's SAME-S Stage 1, Sec. 4.1.3). Needs teacher latents
        # (make_teacher.py --latents) with the candidate's latent shape. Adds
        # latent_weight * |z - z_T|_1 + cross_weight * (L(D(z_T), x) + adversarial on D(z_T)).
        # The paper's D_S(z_S) vs D_T(z_T) term is distill_weight with teacher = the same model.
        # Its D_T(z_S) term is left out: it needs the 426M teacher decoder in every step
        latent_weight: float = 0.0,
        cross_weight: float = 0.25,
        # Not in the paper: a normalised waveform MSE, |y - x|^2 / |x|^2, at this weight,
        # ramped linearly to 0 over wave_steps steps (0: kept for the whole run). The paper's
        # losses leave large patch models in a near-silent minimum (NOTES.md), and this rewards
        # matching the waveform's phase directly
        wave_weight: float = 0.0,
        wave_steps: int = 0,
        # Std of the resampling blocks' learned new tokens. stable-audio-3 uses 1e-5, which
        # DyT norms (unlike RMSNorm) keep near zero, so every new token in a chunk starts with
        # the same near-zero query and gets the same update (0: keep stable-audio-3's init)
        new_token_std: float = 0.0,
        # Train only parameters whose names start with one of these (empty: all)
        train_only: tuple[str, ...] = (),
        wave_teacher: bool = False,  # The waveform MSE targets the teacher's output instead of x
        loss_terms: tuple[float, ...] | None = None,  # Weights of the loss parts (same_loss.PARTS order)
        logstft_weight: float = 0.0,  # same_loss.LogSTFTLoss (scale sensitive, fine time resolution)
        # False: train without the bottleneck noise and the decoder mask noise. With noisy
        # inputs an MSE-like fit shrinks low SNR directions (the high band) toward zero
        train_noise: bool = True,
        # If set, the waveform MSE only compares the band below this frequency (a raised
        # cosine over one octave above it). The high band's fine phase isn't predictable,
        # so MSE there pulls it toward zero (NOTES.md)
        wave_lowpass_hz: float = 0.0,
        # Released model to run (frozen, no noise) on each training clip as the teacher
        # target, instead of the cached whole-track output. Its output is a function of the
        # clip alone, so a student seeing the same clip can match it exactly
        live_teacher: str | None = None,
    ) -> None:
        self.live_teacher = live_teacher
        self.wave_lowpass_hz = wave_lowpass_hz
        self.train_noise = train_noise
        self.logstft_weight = logstft_weight
        self.wave_teacher = wave_teacher
        self.train_only = tuple(train_only)
        self.new_token_std = new_token_std
        self.wave_weight = wave_weight
        self.wave_steps = wave_steps
        self.optimizer = optimizer
        self.schedule = schedule
        self.ema_decay = ema_decay
        self.semantic_weight = semantic_weight
        self.disc_stage = disc_stage
        self.decoder_only = decoder_only
        self.chirps = chirps
        self.latent_weight = latent_weight
        self.cross_weight = cross_weight
        self.data_root = data_root
        self.checkpoint = checkpoint
        self.clip_len = clip_len
        self.batch_size = batch_size
        self.lr = lr
        self.adam_betas = tuple(adam_betas)
        self.weight_decay = weight_decay
        self.warmup = warmup
        self.phase_ramp = phase_ramp
        self.val_clips = val_clips
        self.kl_weight = kl_weight
        self.compile = compile
        self.adv_weight = adv_weight
        self.fm_weight = fm_weight
        self.adv_start = adv_start
        self.disc_lr = disc_lr
        self.adv_loss = adv_loss
        self.disc_betas = tuple(disc_betas)
        self.disc_periods = tuple(disc_periods)
        self.paper_discs = paper_discs
        self.frozen_encoder = frozen_encoder
        self.teacher = teacher
        self.distill_weight = distill_weight
        self.recon_weight = recon_weight
        self.branch_init_std = branch_init_std
        self.recon_loss = SameReconLoss(self.sample_rate, fft_sizes=loss_fft_sizes, overlap=loss_overlap)
        if loss_terms is not None:
            self.recon_loss.term_weights = tuple(loss_terms)
        self.train_data = self.val_data = None
        if data_root is not None:
            # Teacher latents exist only for the SAME latent shape (one latent per 4096 samples)
            self.train_data = ClipDataset(data_root, "train", clip_len, teacher=teacher,
                                          latent_hop=4096 if latent_weight > 0 else 0)
            self.val_data = ClipDataset(data_root, "val", clip_len)
        self._val_batch: torch.Tensor | None = None
        self.space = SearchSpace(
            [
                Choice("patch_size", tuple(patch_sizes)),
                Choice("stride", tuple(strides)),
                Choice("chunk_latents", (1, 2, 4)),
                Choice("shift", (False, True)),
                Choice("dec_conv", (False, True)),
                Choice("depth", (2, 4, 6)),
                Choice("width", tuple(widths)),
                # Input values per latent value. latent_dim follows from this, patch_size and
                # stride. Lower always reconstructs better, so compare results per level
                Choice("compression", tuple(compressions)),
            ]
        )

    def is_valid(self, config: Config) -> bool:
        C = config["chunk_latents"]
        # stable-audio-3 shifts by half a chunk, which only lines up with whole latents for even C
        if config["shift"] and C % 2:
            return False
        # No conv exists in this case (see has_dec_conv), so it would duplicate dec_conv=False
        if config["dec_conv"] and not has_dec_conv(config):
            return False
        # The clip has to hold whole chunks
        return self.clip_len % (C * config["patch_size"] * config["stride"]) == 0

    def build(self, config: Config) -> nn.Module:
        from stable_audio_3.factory import create_autoencoder_from_config
        model = create_autoencoder_from_config(same_config(config), self.sample_rate)
        model.pretransform.enable_grad = True
        if config.get("mdct", False):
            model.pretransform = MDCTPretransform(config["patch_size"])
        if config.get("postfilter", 0):
            # PatchedPretransform.decode applies self.postfilter after unpatching
            model.pretransform.postfilter = PostFilter(config["postfilter"])
        if self.branch_init_std > 0:
            from stable_audio_3.models.transformer import TransformerBlock

            for block in model.modules():
                if isinstance(block, TransformerBlock):
                    nn.init.normal_(block.self_attn.to_out.weight, std=self.branch_init_std)
                    nn.init.normal_(block.ff.ff[-2].weight if isinstance(block.ff.ff[-1], nn.Identity) else block.ff.ff[-1].weight,
                                    std=self.branch_init_std)
        if self.new_token_std > 0:
            for name, p in model.named_parameters():
                if name.endswith("new_tokens") and not (self.frozen_encoder and name.startswith("encoder")):
                    nn.init.normal_(p, std=self.new_token_std)
        if self.frozen_encoder is not None:
            ref = SameSTask(checkpoint=self.frozen_encoder).load_pretrained("cpu")
            for name in ("encoder", "bottleneck"):
                getattr(model, name).load_state_dict(getattr(ref, name).state_dict())  # Strict
                getattr(model, name).requires_grad_(False)
        return model

    def load_pretrained(self, device: str = "cpu") -> nn.Module:
        """The released weights (self.checkpoint), built from the released config.
        Matches BASELINE_CONFIG, except that it uses variable_stride (one shared new token)"""
        from pathlib import Path

        from stable_audio_3.loading_utils import load_autoencoder

        ckpt = Path(self.checkpoint).expanduser()
        if ckpt.is_dir():
            files = (str(ckpt / "model_config.json"), str(ckpt / "model.safetensors"))
        else:
            from huggingface_hub import hf_hub_download
            from stable_audio_3.model_configs import all_models

            m = all_models[self.checkpoint]
            files = (hf_hub_download(m.ae_repo_id, m.ae_config_path), hf_hub_download(m.ae_repo_id, m.ae_ckpt_path))
        return load_autoencoder(*files, device=device).eval()

    def static_info(self, config: Config) -> StaticInfo:
        P, S, C = config["patch_size"], config["stride"], config["chunk_latents"]
        R = P * S
        past, future = receptive_field(config)
        model = self.build(config)
        params = count_params(model)
        pf = count_params(model.pretransform.postfilter) if hasattr(model.pretransform, "postfilter") else 0
        # Rough: every parameter used once per token, tokens per sample = (S + 1) / R
        # per direction. Ignores attention scores. The postfilter runs once per sample
        macs = (params - pf) * (S + 1) / R + pf
        return StaticInfo(
            sample_rate=self.sample_rate,
            past_samples=past,
            future_samples=future,
            params=params,
            macs_per_sample=macs,
            downsample=C * R,  # Period of the latency pattern
            # Assumes the autoencoder reconstructs an onset near where it happened, so the
            # delay is the lookahead alone. Not weight independent like past + future
            latency_bound_samples=future,
        )

    def _train_batch(self, gen: torch.Generator) -> torch.Tensor:
        if self.train_data is None:
            return self._synthetic(self.batch_size, gen)
        return self.train_data.sample(self.batch_size, gen)

    def _val(self) -> torch.Tensor:
        """Fixed validation clips, the same for every candidate"""
        if self._val_batch is None:
            gen = torch.Generator().manual_seed(12345)
            if self.val_data is None:
                self._val_batch = self._synthetic(self.val_clips, gen)
            else:
                self._val_batch = self.val_data.sample(self.val_clips, gen)
        return self._val_batch

    # Synthetic fallback data: gated noise and sines, stereo

    def _synthetic(self, n: int, gen: torch.Generator) -> torch.Tensor:
        T = self.clip_len
        seg = 2048
        n_seg = T // seg + 1

        def gate() -> torch.Tensor:
            g = (torch.rand(n, 1, n_seg, generator=gen) > 0.5).float()
            return g.repeat_interleave(seg, dim=-1)[..., :T]

        t = torch.arange(T) / self.sample_rate
        freq = 100.0 + 2000.0 * torch.rand(n, 2, 1, generator=gen)
        sine = 0.5 * torch.sin(2 * math.pi * freq * t)
        noise = 0.2 * torch.randn(n, 2, T, generator=gen)
        return gate() * noise + gate() * sine

    @torch.no_grad()
    def validate(self, model: nn.Module, device: str) -> dict[str, float]:
        """Metrics on the fixed validation clips (eval mode, no noise)"""
        was_training = model.training
        model.eval()
        loss_fn = self.recon_loss.to(device)
        x = self._val().to(device)
        y = self._stereo_apply(model, x)
        _, parts = loss_fn(y, x, return_parts=True)
        nmse = float(F.mse_loss(y, x) / x.pow(2).mean())
        model.train(was_training)
        return {
            "loss": val_score(parts),
            "nmse_db": 10 * math.log10(max(nmse, 1e-12)),
            **{f"val_{k}": v for k, v in parts.items()},
        }

    def train_eval_multi(
        self, model: nn.Module, config: Config, budgets: list[int], seed: int, device: str,
        on_budget=None,
    ) -> list[dict[str, float]]:
        """Train to max(budgets), validating after each budget in budgets
        Same as separate train_eval runs with the same seed, at the cost of the longest one
        on_budget(step, model), if given, is called after each validation (e.g. to save)"""
        gen = torch.Generator().manual_seed(seed)
        from snaill.optim import EMA, CautiousAdamW, inverse_sqrt

        Opt = CautiousAdamW if self.optimizer == "cautious" else torch.optim.AdamW
        if self.decoder_only:
            for name in ("encoder", "bottleneck"):
                getattr(model, name).requires_grad_(False)
        if self.train_only:
            for name, p in model.named_parameters():
                if not name.startswith(self.train_only):
                    p.requires_grad_(False)
        heads = None
        if self.semantic_weight > 0:
            from snaill.tasks.same_semantic import SemanticHeads
            heads = SemanticHeads(latent_dim(config), config["patch_size"] * config["stride"], self.sample_rate).to(device)
        params = [p for p in model.parameters() if p.requires_grad] + (list(heads.parameters()) if heads else [])
        opt = Opt(params, lr=self.lr, betas=self.adam_betas, weight_decay=self.weight_decay)
        # Depends only on the step, not the total budget, so train_eval_multi still matches
        # separate runs
        warm = lambda s: min(1.0, (s + 1) / max(self.warmup, 1))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, inverse_sqrt(self.warmup) if self.schedule == "inv_sqrt" else warm)
        ema = EMA(model, self.ema_decay) if self.ema_decay > 0 else None
        loss_fn = self.recon_loss.to(device)
        if self.logstft_weight > 0:
            from snaill.tasks.same_loss import LogSTFTLoss
            logstft = LogSTFTLoss().to(device)
        disc = None
        if self.adv_weight > 0 or self.fm_weight > 0:
            from snaill.tasks.same_adv import MultiScaleSTFTDiscriminator, d_loss, g_losses, paper_discriminator
            if self.disc_stage:
                disc = paper_discriminator(self.disc_stage, self.sample_rate)
            else:
                periods = tuple(config["patch_size"] if p == "patch" else int(p) for p in self.disc_periods)
                disc = MultiScaleSTFTDiscriminator(periods=periods, pqmf=self.paper_discs, chroma=self.paper_discs)
            disc = disc.to(device).train()
            OptD = CautiousAdamW if self.optimizer == "cautious" else torch.optim.AdamW
            # Paper: discriminator weight decay not given, so AdamW's (Cautious: same as the autoencoder)
            opt_d = OptD(disc.parameters(), lr=self.disc_lr, betas=self.disc_betas,
                         **({"weight_decay": self.weight_decay} if self.optimizer == "cautious" else {}))
            sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, inverse_sqrt(self.warmup) if self.schedule == "inv_sqrt" else warm)
        adv = fm = d_l = sem = lat = torch.zeros(())

        def forward(x: torch.Tensor):
            z, info = model.encode(x, return_info=True)
            return model.decode(z)[..., : x.shape[-1]], info["softnorm_loss"], z

        fwd = torch.compile(forward) if self.compile else forward
        teacher_model = None
        if self.live_teacher is not None:
            teacher_model = SameSTask(checkpoint=self.live_teacher).load_pretrained(device).eval().requires_grad_(False)
        targets = sorted(set(budgets))
        out = []
        model.train()
        quiet = contextlib.ExitStack()
        if not self.train_noise:
            quiet.enter_context(no_noise(model))
        loss = recon = kl = torch.tensor(math.inf)
        step = 0
        train_seconds = 0.0
        for target in targets:
            t0 = time.time()
            while step < target:
                x_t = z_t = None
                if self.latent_weight > 0:
                    x, x_t, z_t = (v.to(device) for v in self.train_data.sample_with_teacher(self.batch_size, gen))
                elif self.distill_weight > 0 or (self.wave_teacher and self.live_teacher is None):
                    x, x_t = (v.to(device) for v in self.train_data.sample_with_teacher(self.batch_size, gen))
                else:
                    x = self._train_batch(gen).to(device)
                if teacher_model is not None:
                    with torch.no_grad():
                        x_t = self._stereo_apply(teacher_model, x)
                B = x.shape[0]
                if self.chirps:
                    x = torch.cat([x, self._chirps(self.chirps, gen).to(device)])
                y, kl, z = fwd(x)
                if self.phase_ramp > 0:
                    loss_fn.phase_weight = min(1.0, step / self.phase_ramp)
                recon, _ = loss_fn(y, x)
                loss = self.recon_weight * recon + self.kl_weight * kl
                if self.logstft_weight > 0:
                    tgt = x_t if (self.wave_teacher and x_t is not None) else x
                    loss = loss + self.logstft_weight * logstft(y[: tgt.shape[0]], tgt)
                if self.wave_weight > 0:
                    w = self.wave_weight * (max(0.0, 1 - step / self.wave_steps) if self.wave_steps else 1.0)
                    tgt = x_t if self.wave_teacher else x
                    err, ref = y[: tgt.shape[0]] - tgt, tgt
                    if self.wave_lowpass_hz > 0:
                        err, ref = self._lowpass(err), self._lowpass(ref)
                    loss = loss + w * err.pow(2).mean() / ref.pow(2).mean().clamp(min=1e-8)
                if x_t is not None and self.distill_weight > 0:
                    loss = loss + self.distill_weight * loss_fn(y[:B], x_t)[0]
                if heads is not None:
                    sem = heads(z, x)
                    loss = loss + self.semantic_weight * sem
                y_c = None
                if z_t is not None:
                    lat = (z[:B] - z_t).abs().mean()
                    y_c = model.decode(z_t)[..., : x.shape[-1]]  # D_S(z_T)
                    loss = loss + self.latent_weight * lat + self.cross_weight * loss_fn(y_c, x[:B])[0]
                if disc is not None and step >= self.adv_start:
                    opt_d.zero_grad()
                    d_l = d_loss(disc, y, x, self.adv_loss)
                    d_l.backward()
                    opt_d.step()
                    sched_d.step()
                    adv, fm = g_losses(disc, y, x, self.adv_loss)
                    loss = loss + self.adv_weight * adv + self.fm_weight * fm
                    if y_c is not None:
                        adv_c, fm_c = g_losses(disc, y_c, x[:B], self.adv_loss)
                        loss = loss + self.cross_weight * (self.adv_weight * adv_c + self.fm_weight * fm_c)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
                step += 1
            # Last step's values, only synced here, not every step
            train_loss, train_recon, train_kl = (float(v.detach()) for v in (loss, recon, kl))
            train_seconds += time.time() - t0  # Includes the compile time, if compiling
            # train_recon is weighted by phase_weight during the ramp. validate() reports
            # unweighted parts, so val scores are comparable across ramps
            metrics = self.validate(ema.model if ema is not None else model, device)
            metrics["train_loss"] = train_loss
            metrics["train_recon"] = train_recon
            metrics["train_kl"] = train_kl  # Unweighted. Compare kl_weight * train_kl with train_recon
            if disc is not None:
                metrics["train_adv"], metrics["train_fm"], metrics["train_d"] = (float(v.detach()) for v in (adv, fm, d_l))
            if heads is not None:
                metrics["train_sem"] = float(sem.detach())
            if z_t is not None:
                metrics["train_latent"] = float(lat.detach())
            metrics["budget"] = target
            metrics["train_seconds"] = train_seconds
            out.append(metrics)
            if on_budget is not None:
                on_budget(target, ema.model if ema is not None else model)
        quiet.close()
        if ema is not None:
            # The caller keeps `model`, so hand back the EMA weights in it
            model.load_state_dict(ema.model.state_dict())
        loss_fn.phase_weight = 1.0
        model.eval()
        return out

    def _lowpass(self, a: torch.Tensor) -> torch.Tensor:
        """Zero phase low pass along the last axis: 1 below wave_lowpass_hz, raised cosine to 0
        an octave above"""
        T = a.shape[-1]
        f = torch.fft.rfftfreq(T, 1 / self.sample_rate, device=a.device)
        fc = self.wave_lowpass_hz
        g = torch.clamp(torch.log2(f.clamp(min=1e-3) / fc), 0, 1)
        g = 0.5 + 0.5 * torch.cos(math.pi * g)
        return torch.fft.irfft(torch.fft.rfft(a) * g, n=T)

    def _chirps(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """Paper Stage 3: linear chirps, start frequency log uniform in [100 Hz, 22 kHz],
        spanning 2 to 6.5 octaves (kept inside that range, up or down at random), amplitude
        uniform in [-24, -6] dBFS, the same in both channels. [n, 2, clip_len]"""
        T, sr = self.clip_len, self.sample_rate
        lo, hi = math.log2(100.0), math.log2(22000.0)
        out = torch.empty(n, 2, T)
        t = torch.arange(T, dtype=torch.float64) / sr
        for k in range(n):
            r = torch.rand(4, generator=gen, dtype=torch.float64)
            span = min(2 + 4.5 * float(r[0]), hi - lo)
            a = lo + float(r[1]) * (hi - lo - span)
            f0, f1 = 2**a, 2 ** (a + span)
            if r[2] < 0.5:
                f0, f1 = f1, f0
            amp = 10 ** ((-24 + 18 * float(r[3])) / 20)
            phase = 2 * math.pi * (f0 * t + (f1 - f0) * t**2 / (2 * T / sr))
            out[k] = (amp * torch.sin(phase)).float()
        return out

    def train_eval(self, model, config, budget, seed, device):
        return self.train_eval_multi(model, config, [budget], seed, device)[-1]

    @staticmethod
    def _stereo_apply(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """[B, 2, T] to [B, 2, T], padded to whole chunks then trimmed, without noise"""
        T = x.shape[-1]
        enc = model.encoder.layers[0]  # The resampling block
        chunk = enc.chunk_size * model.pretransform.patch_size  # In samples
        x = F.pad(x, (0, (-T) % chunk))
        with no_noise(model):
            y = model.decode(model.encode(x))
        return y[..., :T]

    def apply(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Mono [B, 1, T] in both channels, output is the channel mean"""
        return self._stereo_apply(model, x.repeat(1, 2, 1)).mean(dim=1, keepdim=True)
