"""Measure action-to-sound latency (see analysis.py for the latency model)

 - Feed onset probes (click, noise, sine) at several positions
 - Subtract the response to silence
 - Find the first output sample above tau * (peak of the response)
 - latency [samples] = first audible index + future_samples - onset index

Only needs a callable that maps audio [B, 1, T] to [B, 1, T]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable
import random
import math

import torch

from .analysis import StaticInfo

ApplyFn = Callable[[torch.Tensor], torch.Tensor]
KINDS = ("click", "noise", "sine")
# Responses with a peak below this count as dead. Also the floor for the "nonzero" threshold,
# so every live probe has at least one nonzero sample.
NOISE_FLOOR = 1e-6


@dataclass
class LatencyReport:
    mean_samples: float
    max_samples: float
    mean_ms: float
    max_ms: float
    dead_fraction: float  # Probes with no response
    lookahead_violation: bool  # Response earlier than the declared lookahead
    n_probes: int

    def to_dict(self) -> dict:
        return asdict(self)


def make_probes(
    kinds: list[str], onsets: list[int], length: int, sample_rate: int, seed: int
) -> torch.Tensor:
    """Probes [N, 1, length], silent before each onset"""
    gen = torch.Generator().manual_seed(seed)
    x = torch.zeros(len(onsets), 1, length)
    for i, (kind, o) in enumerate(zip(kinds, onsets)):
        if kind == "click":
            x[i, 0, o] = 0.5
        elif kind == "noise":
            burst = 0.3 * torch.randn(256, generator=gen)
            burst[0] = 0.3  # Start at full amplitude, so detection doesn't depend on the noise
            x[i, 0, o : o + 256] = burst
        elif kind == "sine":
            t = torch.arange(256) / sample_rate
            x[i, 0, o : o + 256] = 0.3 * torch.cos(2 * math.pi * 440.0 * t)
        else:
            raise ValueError(kind)
    return x


@torch.no_grad()
def measure_latency(
    apply_fn: ApplyFn,
    static: StaticInfo,
    n_probes: int = 24,
    tau: float = 0.1,
    seed: int = 0,
    device: str = "cpu",
) -> LatencyReport:
    rng = random.Random(seed)
    ds = max(1, static.downsample)
    base = static.future_samples + 16
    # Spread onsets over the downsampling phases, plus a random block offset
    onsets = [base + (i % ds) + ds * rng.randrange(8) for i in range(n_probes)]
    kinds = [KINDS[i % len(KINDS)] for i in range(n_probes)]
    length = max(onsets) + static.past_samples + 256 + 256
    x = make_probes(kinds, onsets, length, static.sample_rate, seed).to(device)

    y = apply_fn(x)
    y0 = apply_fn(torch.zeros_like(x))
    r = (y - y0).abs()[:, 0, :]
    peak = r.amax(dim=-1)
    dead = peak < NOISE_FLOOR

    first_audible = (r >= (tau * peak)[:, None]).float().argmax(dim=-1)
    first_nonzero = (r >= torch.clamp(1e-5 * peak, min=NOISE_FLOOR)[:, None]).float().argmax(dim=-1)
    onset_t = torch.tensor(onsets, device=device)

    lat = first_audible + static.future_samples - onset_t
    lat = torch.where(dead, torch.full_like(lat, static.max_latency_samples), lat).float()

    # Response can't start earlier than the declared lookahead
    violation = bool(((first_nonzero < onset_t - static.future_samples - 1) & ~dead).any())

    sr = static.sample_rate
    return LatencyReport(
        mean_samples=float(lat.mean()),
        max_samples=float(lat.max()),
        mean_ms=1000.0 * float(lat.mean()) / sr,
        max_ms=1000.0 * float(lat.max()) / sr,
        dead_fraction=float(dead.float().mean()),
        lookahead_violation=violation,
        n_probes=n_probes,
    )
