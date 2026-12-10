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

Search space: patch size, stride, chunk size (in latents), midpoint shift, decoder conv,
depth, width, compression (latent size follows from it, SAME-S is 32x)
The latency bound comes from receptive_field(), which follows the chunk structure exactly

Training: SAME reconstruction loss (same_loss.py) + normalised waveform MSE on pre-emphasised
signals + softnorm regulariser, then optionally a decoder-only stage with the Stage 1 adversarial
loss (same_adv.py). tools/train_same.py runs both stages
Not the released structure: a strided linear shortcut in the encoder (enc_shortcut) and no latent
noise in training (latent_noise)
Data: random clips from tools/make_dataset.py (data_root), or synthetic noise and sines without one
Validation also reports frame_depth_db (see frame_depth())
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
from .same_loss import FFT_SIZES, SameReconLoss

# MPS FFTs warn about resizing their output on every call. Harmless
warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

# The released SAME-S (weights from load_pretrained). For an exact match, also set the optional
# keys {"variable_stride": True, "dec_mask_noise": 0.01}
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
    """config["latent_dim"] if set (the baseline does), otherwise from the compression ratio"""
    if "latent_dim" in config:
        return config["latent_dim"]
    return 2 * config["patch_size"] * config["stride"] // config.get("compression", COMPRESSION)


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
        "variable_stride": config.get("variable_stride", False),
        "chunk_size": config["chunk_latents"] * S,  # In patches
        "chunk_midpoint_shift": config["shift"],
    }
    return {
        "pretransform": {"type": "patched", "config": {"patch_size": P, "channels": 2}},
        "encoder": {"type": "same", "config": {"in_channels": 2 * P, **common, "mask_noise": 0.0}},
        "decoder": {
            "type": "same",
            "config": {"out_channels": 2 * P, "sinusoidal_blocks": [0], "conv_mapping": config["dec_conv"],
                       **common, "mask_noise": config.get("dec_mask_noise", 0.0)},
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
    """Reconstruction loss without KL or the complex distance term (cd)
    cd barely depends on the error size (about 4 at both 40 dB and 0 dB SNR), but is still used for training"""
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
    return past, future


def add_enc_shortcut(model: nn.Module) -> None:
    """Strided linear map (kernel S, stride S) from each encoder block's input patches to its output latents

    Without it, larger strides don't train from scratch (stuck at 0 dB NMSE at S = 16): at init every
    latent is an input-independent constant (the query token is about 1e-5 and the transformer branches
    start at zero), and the first updates make it a near-uniform sum of its S patches, which can't tell
    their order apart. Pointwise per latent, so no change in latency"""
    from stable_audio_3.models.autoencoders import TransformerResamplingBlock

    for block in model.encoder.modules():
        if not isinstance(block, TransformerResamplingBlock):
            continue
        S = block.stride
        block.shortcut = nn.Conv1d(block.in_channels, block.out_channels, kernel_size=S, stride=S)

        def hook(m: nn.Module, args: tuple, y: torch.Tensor, S: int = S) -> torch.Tensor:
            x = args[0]
            s = m.shortcut(F.pad(x, (0, (-x.shape[-1]) % S)))
            L = y.shape[-1]
            return y + (s[..., :L] if s.shape[-1] >= L else F.pad(s, (0, L - s.shape[-1])))

        block.register_forward_hook(hook)


def make_chirps(n: int, T: int, gen: torch.Generator, sr: int) -> torch.Tensor:
    """[n, 2, T] linear chirps (SAME paper Stage 3, SAME-L's num_synthetic_chirps), same in both channels
    100 Hz to 22 kHz, 2 to 6.5 octaves over the clip, up or down, -24 to -6 dBFS peak"""
    t = torch.arange(T) / sr
    octs = torch.empty(n).uniform_(2.0, 6.5, generator=gen)
    l100 = math.log(100.0)
    lo = torch.exp(l100 + torch.rand(n, generator=gen) * (torch.log(22000.0 / 2**octs) - l100))
    hi = lo * 2**octs
    up = torch.rand(n, generator=gen) < 0.5
    f0, f1 = torch.where(up, lo, hi), torch.where(up, hi, lo)
    ph0 = torch.rand(n, generator=gen) * 2 * math.pi
    amp = 10 ** (torch.empty(n).uniform_(-24.0, -6.0, generator=gen) / 20)
    phase = 2 * math.pi * (f0[:, None] * t + (f1 - f0)[:, None] * t**2 / (2 * T / sr)) + ph0[:, None]
    return (amp[:, None] * torch.sin(phase))[:, None].repeat(1, 2, 1)


def logmag_loss(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """L1 between log STFT magnitudes of L, R, mid and side, at the paper's FFT sizes (hop n / 4)"""
    def lr_ms(a: torch.Tensor) -> torch.Tensor:
        l, r = a[:, 0], a[:, 1]
        return torch.stack([l, r, (l + r) / 2, (l - r) / 2], 1).flatten(0, 1)

    y, x = lr_ms(y), lr_ms(x)
    total = y.new_zeros(())
    for n in FFT_SIZES:
        w = torch.hann_window(n, device=y.device)
        mag = lambda a: torch.stft(a, n, n // 4, window=w, return_complex=True).abs() + 2.5e-4 * n
        total = total + (mag(y).log() - mag(x).log()).abs().mean()
    return total


def preemph(x: torch.Tensor, a: float) -> torch.Tensor:
    """x[n] - a x[n-1] (a = 0: unchanged)"""
    return x[..., 1:] - a * x[..., :-1] if a > 0 else x


def _highpass(x: torch.Tensor, sr: int, hz: float) -> torch.Tensor:
    X = torch.fft.rfft(x)
    X[..., : int(hz * x.shape[-1] / sr)] = 0
    return torch.fft.irfft(X, n=x.shape[-1])


def frame_depth(y: torch.Tensor, x: torch.Tensor, patch_size: int, sr: int, hp_hz: float = 2000.0) -> float:
    """Frame artifact measure in dB, 0 means as flat as the original
    y, x: [B, 2, T], starting on a patch boundary

    Energy above hp_hz shouldn't depend on t mod P, so: per clip, average it at each position
    in the patch, normalise to mean 1, and take the std. Report the ratio to the original's std
    (its noise floor) in dB, averaged over clips. Normalised by the output's own band level, so a
    dull output with a pulsing high band still scores high
    Released SAME-S: ~5.6 to 5.9 dB, ours from scratch: 18 to 25 dB (NOTES.md)"""
    P = patch_size
    n = x.shape[-1] // P * P

    def profile_std(a: torch.Tensor) -> torch.Tensor:
        e = _highpass(a, sr, hp_hz)[..., :n].pow(2).sum(1)  # [B, n]
        p = e.reshape(e.shape[0], -1, P).mean(1)
        return (p / p.mean(-1, keepdim=True).clamp(min=1e-20)).std(-1)

    ratio = profile_std(y.double()) / profile_std(x.double()).clamp(min=1e-20)
    return float((20 * torch.log10(ratio.clamp(min=1e-10))).mean())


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
        lr: float = 1e-4,  # 1e-3 is unstable with the paper loss (NOTES.md)
        warmup: int = 100,  # Linear warmup steps, then constant
        val_clips: int = 16,
        kl_weight: float = 0.01,  # Not given in the paper
        loss_fft_sizes: tuple[int, ...] = FFT_SIZES,  # The paper's: 32 to 2048
        loss_overlap: float = 0.75,  # The paper's. 50% weights frame centres more (patch edge buzz)
        # |y - x|^2 / |x|^2, not in the paper. Without it training gets stuck near silence (NOTES.md)
        wave_weight: float = 30.0,
        # On y[n] - a y[n-1] (0: plain). Plain MSE is mostly low band, so the latents keep almost no
        # high band. 0.95 at weight 30 gets it in (10 and 3 much less)
        wave_preemph: float = 0.95,
        enc_shortcut: bool = True,  # add_enc_shortcut()
        # The released SAME-S trains with bottleneck noise (for its generative model). We only compress
        latent_noise: bool = False,
        compile: bool = False,  # torch.compile the training forward pass (helps on MPS)
        compressions: tuple[int, ...] = (8, 16, 32),  # Pass one value to search a single level
        patch_sizes: tuple[int, ...] = (64, 128, 256),
        strides: tuple[int, ...] = (2, 4, 8, 16, 32),  # 16 and up need enc_shortcut
        widths: tuple[int, ...] = (128, 256, 512),  # 512 is 2 to 3x slower per step
        # Adversarial loss (same_adv.py), off if both weights are 0
        # Paper: adv weight 1, betas (0.8, 0.99), no fm weight or lr given
        adv_weight: float = 0.0,
        fm_weight: float = 0.0,
        disc_lr: float = 1e-4,
        disc_betas: tuple[float, float] = (0.8, 0.99),
        # Decoder-only stage (tools/train_same.py): the encoder and bottleneck don't train
        freeze_encoder: bool = False,
        logmag_weight: float = 0.0,  # logmag_loss()
        chirps: int = 0,  # Synthetic chirps added to every batch (make_chirps())
        # train_eval steps = budget * (stride / 2) ** exponent. Larger strides learn slower per
        # step, so a flat budget (0) favours small strides (NOTES.md)
        budget_stride_exponent: float = 0.0,
        # "search", or "auto" to shrink the space: dec_conv on whenever a conv exists (no
        # difference in our runs), shift on whenever the chunk is even (as in SAME-S)
        dec_conv_mode: str = "search",
        shift_mode: str = "search",
    ) -> None:
        self.dec_conv_mode = dec_conv_mode
        self.shift_mode = shift_mode
        self.budget_stride_exponent = budget_stride_exponent
        self.data_root = data_root
        self.checkpoint = checkpoint
        self.clip_len = clip_len
        self.batch_size = batch_size
        self.lr = lr
        self.warmup = warmup
        self.val_clips = val_clips
        self.kl_weight = kl_weight
        self.wave_weight = wave_weight
        self.wave_preemph = wave_preemph
        self.enc_shortcut = enc_shortcut
        self.latent_noise = latent_noise
        self.freeze_encoder = freeze_encoder
        self.logmag_weight = logmag_weight
        self.chirps = chirps
        self.compile = compile
        self.adv_weight = adv_weight
        self.fm_weight = fm_weight
        self.disc_lr = disc_lr
        self.disc_betas = tuple(disc_betas)
        self.recon_loss = SameReconLoss(self.sample_rate, fft_sizes=loss_fft_sizes, overlap=loss_overlap)
        self.train_data = self.val_data = None
        if data_root is not None:
            self.train_data = ClipDataset(data_root, "train", clip_len)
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
        if self.shift_mode == "auto" and config["shift"] != (C % 2 == 0):
            return False
        if self.dec_conv_mode == "auto" and config["dec_conv"] != (config["width"] != 2 * config["patch_size"]):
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
        model.bottleneck.noise_regularize = self.latent_noise
        if self.enc_shortcut:
            add_enc_shortcut(model)
        return model

    def load_pretrained(self, device: str = "cpu") -> nn.Module:
        """The released weights (self.checkpoint), built from the released config"""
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
        params = count_params(self.build(config))
        return StaticInfo(
            sample_rate=self.sample_rate,
            past_samples=past,
            future_samples=future,
            params=params,
            # Rough: every parameter used once per token, tokens per sample = (S + 1) / R
            # per direction. Ignores attention scores
            macs_per_sample=params * (S + 1) / R,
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

    def _synthetic(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """Synthetic fallback data: gated noise and sines, stereo"""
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
        hf_energy = lambda a: _highpass(a, self.sample_rate, 2000.0).pow(2).mean()
        hf = float(hf_energy(y) / hf_energy(x))
        model.train(was_training)
        return {
            "loss": val_score(parts),
            "nmse_db": 10 * math.log10(max(nmse, 1e-12)),
            "frame_depth_db": frame_depth(y.cpu(), x.cpu(), model.pretransform.patch_size, self.sample_rate),
            "hf_ratio": hf,  # Output energy above 2 kHz over the original's
            **{f"val_{k}": v for k, v in parts.items()},
        }

    def train_eval_multi(
        self, model: nn.Module, config: Config, budgets: list[int], seed: int, device: str,
        on_budget=None,
    ) -> list[dict[str, float]]:
        """Train to max(budgets), validating after each budget in budgets
        Same as separate train_eval runs with the same seed, at the cost of the longest one
        on_budget(step, model) is called after each validation, e.g. to save a checkpoint"""
        gen = torch.Generator().manual_seed(seed)
        if self.freeze_encoder:
            for n, p in model.named_parameters():
                p.requires_grad_(n.startswith("decoder."))
            # Its running_std (latent scale) would keep updating in training mode. Cancels out
            # between encode and decode, but the latents' scale should stay as in stage 1
            model.bottleneck.freeze = True
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr)
        # Only depends on the step (not the budget), so this still matches separate runs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(self.warmup, 1)))
        loss_fn = self.recon_loss.to(device)
        disc = None
        if self.adv_weight > 0 or self.fm_weight > 0:
            from .same_adv import PaperDiscriminator, d_loss, g_losses
            disc = PaperDiscriminator(self.sample_rate).to(device).train()
            opt_d = torch.optim.AdamW(disc.parameters(), lr=self.disc_lr, betas=self.disc_betas)
        adv = fm = d_l = torch.zeros(())

        def forward(x: torch.Tensor):
            with torch.set_grad_enabled(not self.freeze_encoder):
                z, info = model.encode(x, return_info=True)
            return model.decode(z)[..., : x.shape[-1]], info["softnorm_loss"]

        fwd = torch.compile(forward) if self.compile else forward
        out = []
        model.train()
        loss = recon = kl = torch.tensor(math.inf)
        step = 0
        train_seconds = 0.0
        for target in sorted(set(budgets)):
            t0 = time.time()
            while step < target:
                x = self._train_batch(gen)
                if self.chirps > 0:
                    x = torch.cat([x, make_chirps(self.chirps, x.shape[-1], gen, self.sample_rate)])
                x = x.to(device)
                y, kl = fwd(x)
                recon, _ = loss_fn(y, x)
                loss = recon + self.kl_weight * kl
                if self.wave_weight > 0:
                    yp, xp = preemph(y, self.wave_preemph), preemph(x, self.wave_preemph)
                    loss = loss + self.wave_weight * (yp - xp).pow(2).mean() / xp.pow(2).mean().clamp(min=1e-8)
                if self.logmag_weight > 0:
                    loss = loss + self.logmag_weight * logmag_loss(y, x)
                if disc is not None:
                    opt_d.zero_grad()
                    d_l = d_loss(disc, y, x)
                    d_l.backward()
                    opt_d.step()
                    adv, fm = g_losses(disc, y, x)
                    loss = loss + self.adv_weight * adv + self.fm_weight * fm
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                step += 1
            # Last step's values (only synced here, not every step)
            train_loss, train_recon, train_kl = (float(v.detach()) for v in (loss, recon, kl))
            train_seconds += time.time() - t0  # Includes the compile time, if compiling
            metrics = self.validate(model, device)
            metrics["train_loss"] = train_loss
            metrics["train_recon"] = train_recon
            metrics["train_kl"] = train_kl  # Unweighted (scale by kl_weight to compare with train_recon)
            if disc is not None:
                metrics["train_adv"], metrics["train_fm"], metrics["train_d"] = (float(v.detach()) for v in (adv, fm, d_l))
            metrics["budget"] = target
            metrics["train_seconds"] = train_seconds
            out.append(metrics)
            if on_budget is not None:
                on_budget(target, model)
        model.eval()
        return out

    def train_eval(self, model, config, budget, seed, device):
        steps = round(budget * (config["stride"] / 2) ** self.budget_stride_exponent)
        return self.train_eval_multi(model, config, [steps], seed, device)[-1]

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
