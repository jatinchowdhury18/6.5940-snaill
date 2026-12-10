"""BRAVE task

Reference model: BRAVE (Caspe et al. 2025, arXiv 2503.11562), code in brave_model.py
(a port of the acids-rave 2.3 modules that BRAVE/configs/*.gin configure)

Baseline structure (BASELINE_CONFIGS["brave"]):
 - 44.1 kHz mono, 16 band causal PQMF (40 dB attenuation)
 - Causal conv encoder and decoder, capacity 32, ratios [2, 2, 2, 1]
   (1 latent frame = 16 * 8 = 128 samples), 128 dim variational latent
 - Decoder residual layers with dilations [3, 9, 27, 36] (each followed by a dilation 1 conv)
The other configs of the paper (c2048_r10 ... c128_r05_p40) are in BASELINE_CONFIGS too.

Search space: the axes the paper varies (capacity, compression ratio through n_band and the ratios,
dilations, PQMF attenuation) plus the latent size. "stride" is the encoder's total downsampling
after the PQMF, mapped to 4 ratios as in the paper's configs (STRIDE_RATIOS).

Latency: receptive_field() follows every conv, strided conv, transposed conv and PQMF filter.
The lookahead (future) it gives matches the model's gradients exactly. The causal model still looks
ahead: a latent frame needs a whole hop of input, and the transposed convs reach ratio // 2 frames
ahead (the PQMF analysis filter's delay takes part of that back).
The static bound is the lookahead plus the PQMF round trip delay (analysis then synthesis, a near
pure delay of about half the two filters' lengths, 68 to 528 samples). It assumes the encoder and
decoder reconstruct an onset where the PQMF puts it. The trained weights can add delay on top of
that (or start the output early, at large hops), which the measured latency picks up.

Training: RAVE's two phases.
 - Phase 1: multiband + fullband spectral distance (AudioDistanceV1) + 0.1 * KL, Adam 1e-3 (0.5, 0.9)
 - Phase 2 (after phase_1_steps): the encoder is frozen and a multiscale discriminator trains
   against the decoder (hinge loss + feature matching), alternating steps
The paper uses 1M steps of phase 1 then 0.5M of phase 2. Search budgets are far shorter, so by
default (phase_1_steps=None) the whole budget is phase 1.
Validation loss: fullband spectral distance on fixed clips, resynthesized from the latent mean.
Data: random clips from data_root (a dataset built by tools/make_dataset.py, or a folder of WAV
files in data_root/train), mixed to mono. run.py defaults data_root to the BRAVE paper's drumset
(BRAVE/evaluation/dataset/drumset). Without data_root it falls back to synthetic noise and sines.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..analysis import StaticInfo
from ..data import ClipDataset
from ..space import Choice, Config, SearchSpace
from ..task import Task
from .brave_export import TrainState, export
from .brave_model import (
    AudioDistanceV1,
    BraveConfig,
    BraveModel,
    CausalPQMF,
    Encoder,
    Generator,
    LossWeights,
    MultiScaleDiscriminator,
    adversarial_terms,
    reconstruction_losses,
)

# Encoder downsampling after the PQMF, as 4 ratios (the BRAVE configs use these for 8 to 128)
STRIDE_RATIOS: dict[int, tuple[int, ...]] = {
    2: (2, 1, 1, 1),
    4: (2, 2, 1, 1),
    8: (2, 2, 2, 1),
    16: (2, 2, 2, 2),
    32: (4, 2, 2, 2),
    64: (4, 4, 2, 2),
    128: (4, 4, 4, 2),
}

# Decoder residual dilations (the BRAVE configs use all of these)
DILATIONS: dict[str, tuple[int, ...]] = {
    "1,3,5": (1, 3, 5),
    "3,9,27": (3, 9, 27),
    "3,9,18,36": (3, 9, 18, 36),
    "3,9,27,36": (3, 9, 27, 36),
    "3,9,27,45,63": (3, 9, 27, 45, 63),
}


def _paper(capacity: int, stride: int, dilations: str, attenuation: int) -> Config:
    return {"capacity": capacity, "stride": stride, "dilations": dilations, "n_band": 16,
            "pqmf_attenuation": attenuation, "latent_size": 128}


# The models of the paper (BRAVE/configs/*.gin) in this task's config terms
BASELINE_CONFIGS: dict[str, Config] = {
    "c2048_r10": _paper(64, 128, "1,3,5", 100),
    "c1024_r10": _paper(64, 64, "3,9,27", 100),
    "c512_r10": _paper(64, 32, "3,9,18,36", 100),
    "c256_r10": _paper(64, 16, "3,9,27,36", 100),
    "c128_r10": _paper(64, 8, "3,9,27,45,63", 100),
    "c128_r10_p70": _paper(64, 8, "3,9,27,45,63", 70),
    "c128_r10_p40": _paper(64, 8, "3,9,27,45,63", 40),
    "c128_r05_p40": _paper(64, 8, "3,9,27,36", 40),
    "brave": _paper(32, 8, "3,9,27,36", 40),
}


def brave_config(config: Config, sample_rate: int = 44100) -> BraveConfig:
    """snaill config to a BraveConfig"""
    return BraveConfig(
        capacity=config["capacity"],
        ratios=STRIDE_RATIOS[config["stride"]],
        dilations=DILATIONS[config["dilations"]],
        n_band=config["n_band"],
        pqmf_attenuation=config["pqmf_attenuation"],
        latent_size=config["latent_size"],
        sample_rate=sample_rate,
    )


@dataclass(frozen=True)
class PQMFSupport:
    """Filter lengths of CausalPQMF and where their nonzero taps are. The filter banks are zero
    padded (to a power of 2, then to an odd length), and those taps add no dependency"""
    analysis_taps: int
    synthesis_taps: int
    analysis_nonzero: tuple[int, int]  # First and last nonzero tap, over all bands
    synthesis_nonzero: tuple[tuple[int, int], ...]  # Per output phase m (sample n = M f + m)
    delay: int  # Samples from an input impulse to the peak of inverse(forward(impulse)), worst phase


@lru_cache(maxsize=None)
def pqmf_support(attenuation: float, n_band: int) -> PQMFSupport:
    pqmf = CausalPQMF(attenuation, n_band)

    def span(w: torch.Tensor) -> tuple[int, int]:
        nz = w.reshape(-1, w.shape[-1]).abs().sum(0).nonzero().flatten()
        return int(nz[0]), int(nz[-1])

    # The inverse flips the band axis, so output phase m comes from synthesis filter M - 1 - m
    syn = tuple(span(pqmf.hki[n_band - 1 - m]) for m in range(n_band))
    return PQMFSupport(pqmf.analysis_taps, pqmf.synthesis_taps, span(pqmf.hkf), syn, pqmf_delay(pqmf))


@torch.no_grad()
def pqmf_delay(pqmf: CausalPQMF) -> int:
    """Delay of the PQMF round trip: impulses at every phase of a band frame, through analysis
    then synthesis, and the largest distance from impulse to output peak.
    The round trip is near perfect reconstruction, so its output is the input delayed by this much
    (the filters are symmetric, so the delay is about half their lengths, not their first tap)"""
    M = pqmf.n_band
    if M == 1:
        return 0
    base = pqmf.analysis_taps + M * pqmf.synthesis_taps  # Away from the start of the signal
    length = 3 * base + M
    x = torch.zeros(M, 1, length)
    x[torch.arange(M), 0, base + torch.arange(M)] = 1.0
    peaks = pqmf.inverse(pqmf(x))[:, 0, :].abs().argmax(dim=-1)
    return int((peaks - base - torch.arange(M)).max())


def receptive_field_at(cfg: BraveConfig, n: int) -> tuple[int, int]:
    """Input samples [lo, hi] that output sample n depends on (far from the sequence start)

    Walks back one layer at a time with index intervals (every conv kernel is dense, and the
    PQMF filters' zero taps are skipped). Pointwise layers (activations, BatchNorm in eval, the
    reparametrization, the loudness product) don't widen the interval.
    hi (the lookahead) is exact. lo can be a few samples too early for some n, since the PQMF
    bands' filters have slightly different supports and this uses their union"""
    M = cfg.n_band
    pq = pqmf_support(cfg.pqmf_attenuation, M)
    # PQMF synthesis: sample n is phase n % M of frame n // M, a causal conv over the band frames
    f = n // M
    t0, t1 = pq.synthesis_nonzero[n % M]
    a, b = f - (pq.synthesis_taps - 1) + t0, f - (pq.synthesis_taps - 1) + t1
    # Decoder: wave_gen (kernel 7) and loud_gen (kernel 3) read the same features
    a -= 6
    for r in reversed(cfg.ratios):
        for d in cfg.dilations:  # Residual layer: kernel 3 convs at dilation d, then 1
            a -= 2 * d + 2
        if r > 1:  # Transposed conv, kernel 2r, stride r, padding r // 2
            p = r // 2
            a = -((-(a + p - 2 * r + 1)) // r)  # ceil
            b = (b + p) // r
        else:  # Kernel 3 conv
            a -= 2
    a -= 6  # First decoder conv (kernel 7)
    # Encoder: last conv (kernel 5), strided convs (kernel 2r + 1, left pad 2r), first conv (kernel 7)
    a -= 4
    for r in reversed(cfg.ratios):
        a, b = a * r - 2 * r, b * r
    a -= 6
    # PQMF analysis: band frame j reads samples j M - (taps - 1) + [first, last nonzero tap]
    s0, s1 = pq.analysis_nonzero
    return a * M - (pq.analysis_taps - 1) + s0, b * M - (pq.analysis_taps - 1) + s1


def receptive_field(cfg: BraveConfig) -> tuple[int, int]:
    """(past, future) in samples, exact for the non streaming model: the maximum over one hop
    of output samples (the dependency pattern repeats every hop)"""
    past = future = 0
    n0 = 1000 * cfg.hop
    for n in range(n0, n0 + cfg.hop):
        lo, hi = receptive_field_at(cfg, n)
        past, future = max(past, n - lo), max(future, hi - n)
    return past, future


def cost(cfg: BraveConfig) -> tuple[int, float]:
    """(trainable parameters, MACs per audio sample), from shapes only (built on the meta device)"""
    with torch.device("meta"):
        encoder = Encoder(cfg.n_band, cfg.capacity, cfg.latent_size, cfg.ratios)
        decoder = Generator(cfg.latent_size, cfg.capacity, cfg.n_band, cfg.ratios, cfg.dilations_list)
    params = sum(p.numel() for m in (encoder, decoder) for p in m.parameters())
    macs = 0

    def hook(m: nn.Module, inp, out) -> None:
        nonlocal macs
        if isinstance(m, nn.ConvTranspose1d):
            macs += inp[0].numel() * m.out_channels // m.groups * m.kernel_size[0]
        elif isinstance(m, nn.Conv1d):
            macs += out.numel() * m.in_channels // m.groups * m.kernel_size[0]

    handles = [m.register_forward_hook(hook) for mod in (encoder, decoder) for m in mod.modules()
               if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))]
    frames = 8  # Latent frames
    with torch.no_grad():
        encoder(torch.zeros(1, cfg.n_band, frames * math.prod(cfg.ratios), device="meta"))
        decoder(torch.zeros(1, cfg.latent_size, frames, device="meta"))
    for h in handles:
        h.remove()
    pq = pqmf_support(cfg.pqmf_attenuation, cfg.n_band)
    # Analysis: one filter per band per M samples. Synthesis: M x M filters per M samples
    return params, macs / (frames * cfg.hop) + pq.analysis_taps + cfg.n_band * pq.synthesis_taps


class BraveTask(Task):
    name = "brave"
    sample_rate = 44100

    def __init__(
        self,
        data_root: str | None = None,
        clip_len: int = 32768,  # RAVE trains on 131072 sample clips. Shorter for search speed
        batch_size: int = 4,  # RAVE uses 8
        lr: float = 1e-3,
        val_clips: int = 8,
        phase_1_steps: int | None = None,  # None: the whole budget is phase 1 (no discriminator)
        compile: bool = False,  # torch.compile the phase 1 forward and loss
    ) -> None:
        self.data_root = data_root
        self.clip_len = clip_len
        self.batch_size = batch_size
        self.lr = lr
        self.val_clips = val_clips
        self.phase_1_steps = phase_1_steps
        self.compile = compile
        self.weights = LossWeights()
        self.distance = AudioDistanceV1()
        self.train_data = self.val_data = None
        if data_root is not None:
            self.train_data = ClipDataset(data_root, "train", clip_len)
            self.val_data = ClipDataset(data_root, "val", clip_len)
            if self.train_data.sample_rate != self.sample_rate:
                raise ValueError(f"dataset is {self.train_data.sample_rate} Hz, BRAVE runs at {self.sample_rate} Hz")
        self._val_batch: torch.Tensor | None = None
        self._train_state: TrainState | None = None  # Of the model train_eval trained last, for export
        self._static: dict[str, StaticInfo] = {}
        self.space = SearchSpace(
            [
                Choice("capacity", (8, 16, 32, 64)),
                Choice("stride", tuple(STRIDE_RATIOS)),
                Choice("dilations", tuple(DILATIONS)),
                Choice("n_band", (4, 8, 16)),
                Choice("pqmf_attenuation", (40, 70, 100)),
                Choice("latent_size", (32, 64, 128)),
            ]
        )

    def is_valid(self, config: Config) -> bool:
        cfg = brave_config(config)
        # The clip has to hold whole latent frames, and each band has to be longer than half the
        # largest STFT (reflect padding in the multiband distance)
        largest = max(self.distance.multiscale_stft.scales)
        return self.clip_len % cfg.hop == 0 and self.clip_len // cfg.n_band > largest // 2

    def build(self, config: Config) -> nn.Module:
        return BraveModel(brave_config(config, self.sample_rate))

    def static_info(self, config: Config) -> StaticInfo:
        # Cached: the static filter calls this for every config it considers
        key = SearchSpace.key(config)
        if key not in self._static:
            cfg = brave_config(config, self.sample_rate)
            past, future = receptive_field(cfg)
            params, macs = cost(cfg)
            self._static[key] = StaticInfo(
                sample_rate=self.sample_rate,
                past_samples=past,
                future_samples=future,
                params=params,
                macs_per_sample=macs,
                downsample=cfg.hop,  # Period of the latency pattern
                # Lookahead plus the PQMF delay. Assumes the encoder and decoder reconstruct an
                # onset where the PQMF puts it (see module docstring)
                latency_bound_samples=future + pqmf_support(cfg.pqmf_attenuation, cfg.n_band).delay,
            )
        return self._static[key]

    # Data

    def _mono(self, data: ClipDataset, n: int, gen: torch.Generator) -> torch.Tensor:
        return data.sample(n, gen).mean(dim=1, keepdim=True)

    def _train_batch(self, gen: torch.Generator) -> torch.Tensor:
        if self.train_data is None:
            return self._synthetic(self.batch_size, gen)
        return self._mono(self.train_data, self.batch_size, gen)

    def _val(self) -> torch.Tensor:
        """Fixed validation clips, the same for every candidate"""
        if self._val_batch is None:
            gen = torch.Generator().manual_seed(12345)
            if self.val_data is None:
                self._val_batch = self._synthetic(self.val_clips, gen)
            else:
                self._val_batch = self._mono(self.val_data, self.val_clips, gen)
        return self._val_batch

    def _synthetic(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """Gated noise and sines, mono [n, 1, clip_len]"""
        T = self.clip_len
        seg = 2048
        n_seg = T // seg + 1

        def gate() -> torch.Tensor:
            g = (torch.rand(n, 1, n_seg, generator=gen) > 0.5).float()
            return g.repeat_interleave(seg, dim=-1)[..., :T]

        t = torch.arange(T) / self.sample_rate
        freq = 100.0 + 2000.0 * torch.rand(n, 1, 1, generator=gen)
        sine = 0.5 * torch.sin(2 * math.pi * freq * t)
        noise = 0.2 * torch.randn(n, 1, T, generator=gen)
        return gate() * noise + gate() * sine

    # Training

    @torch.no_grad()
    def validate(self, model: BraveModel, device: str) -> dict[str, float]:
        """Spectral distances on the fixed validation clips (eval mode, latent mean)"""
        was_training = model.training
        model.eval()
        distance = self.distance.to(device)
        x = self._val().to(device)
        y = self.apply(model, x)
        metrics = {
            "loss": float(distance(x, y)),
            "multiband_distance": float(distance(model.pqmf(x), model.pqmf(y))),
        }
        model.train(was_training)
        return metrics

    def train_eval(self, model, config, budget, seed, device):
        self._train_state = None
        gen = torch.Generator().manual_seed(seed)
        w = self.weights
        distance = self.distance.to(device)
        gen_opt = torch.optim.Adam(
            [*model.encoder.parameters(), *model.decoder.parameters()], self.lr, betas=(0.5, 0.9)
        )
        phase_1 = budget if self.phase_1_steps is None else min(self.phase_1_steps, budget)
        disc = dis_opt = None
        if phase_1 < budget:
            disc = MultiScaleDiscriminator(model.cfg.capacity).to(device)
            dis_opt = torch.optim.Adam(disc.parameters(), 1e-4, betas=(0.5, 0.9))

        def phase_1_forward(x: torch.Tensor):
            losses = reconstruction_losses(model, x, distance, w)
            return losses.generator_loss(w), losses.y

        fwd = torch.compile(phase_1_forward) if self.compile else phase_1_forward
        model.train()
        loss = torch.tensor(math.inf)
        t0 = time.time()
        for step in range(budget):
            warmed_up = step >= phase_1
            model.encoder.warmed_up = warmed_up
            x = self._train_batch(gen).to(device)
            loss, y = fwd(x)
            if warmed_up:
                if step % 2 == 0:  # Discriminator step (RAVE: update_discriminator_every 2)
                    loss_dis, _, _ = adversarial_terms(disc, x, y.detach())
                    dis_opt.zero_grad()
                    loss_dis.backward()
                    dis_opt.step()
                    continue
                _, loss_adv, feature_matching = adversarial_terms(disc, x, y)
                # Weighted twice, as in RAVE.training_step (see LossWeights)
                loss = loss + w.feature_matching**2 * feature_matching + w.adversarial * loss_adv
            gen_opt.zero_grad()
            loss.backward()
            gen_opt.step()
            if not math.isfinite(float(loss.detach())):
                return {"loss": math.nan, "train_loss": math.nan}
        train_seconds = time.time() - t0
        self._train_state = TrainState(
            steps=budget, phase_1_steps=phase_1, gen_opt=gen_opt.state_dict(),
            discriminator=disc, dis_opt=None if dis_opt is None else dis_opt.state_dict(),
        )
        model.encoder.warmed_up = False
        metrics = self.validate(model, device)
        metrics.update(train_loss=float(loss.detach()), phase_1_steps=phase_1, train_seconds=train_seconds)
        model.eval()
        return metrics

    def export(self, model: BraveModel, config: Config, out_dir: Path) -> Path:
        """config.gin and best.ckpt for `rave train --ckpt` (see brave_export.py)
        The latent PCA comes from the validation clips"""
        if self._train_state is None:
            raise RuntimeError("export needs the model train_eval trained last")
        was_training = model.training
        try:
            return export(model, self._train_state, out_dir, latent_clips=self._val())
        finally:
            model.train(was_training)

    def apply(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] to [B, 1, T], padded to whole latent frames then trimmed, from the latent mean"""
        T = x.shape[-1]
        x = F.pad(x, (0, (-T) % model.cfg.hop))
        return model(x)[..., :T]
