"""Minimal WaveNet style task, to check the NAS works before the real models

Toy problem: learn a non causal effect (centered smoothing filter, then a soft clip)
A causal net can't see the future samples the target depends on
so lookahead buys quality and costs latency
That gives the search a real tradeoff to find, in seconds per candidate
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..analysis import StaticInfo, conv1d_macs_per_sample, count_params
from ..space import Choice, Config, SearchSpace
from ..task import Task


class GatedBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, right: int) -> None:
        super().__init__()
        self.right = right
        self.left = (kernel - 1) * dilation - right
        self.conv = nn.Conv1d(channels, 2 * channels, kernel, dilation=dilation)
        self.res = nn.Conv1d(channels, channels, 1)
        self.skip = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor):
        h = self.conv(F.pad(x, (self.left, self.right)))
        a, b = h.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        return x + self.res(h), self.skip(h)


class TinyWaveNet(nn.Module):
    def __init__(
        self,
        n_layers: int,
        channels: int,
        kernel_size: int,
        dilation_growth: int,
        dilation_cycle: int,
        lookahead: str,
    ) -> None:
        super().__init__()
        dilations = [dilation_growth ** (i % dilation_cycle) for i in range(n_layers)]
        rights = [0 if lookahead == "causal" else ((kernel_size - 1) * d) // 2 for d in dilations]
        self.inp = nn.Conv1d(1, channels, 1)
        self.blocks = nn.ModuleList(
            GatedBlock(channels, kernel_size, d, r) for d, r in zip(dilations, rights)
        )
        self.out = nn.Sequential(
            nn.ReLU(), nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.Conv1d(channels, 1, 1)
        )
        self.past = sum(b.left for b in self.blocks)
        self.future = sum(b.right for b in self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        skips = 0
        for block in self.blocks:
            x, s = block(x)
            skips = skips + s
        return self.out(skips)


class WaveNetTask(Task):
    name = "wavenet"
    sample_rate = 16000

    def __init__(
        self,
        clip_len: int = 2048,
        batch_size: int = 16,
        lr: float = 3e-3,
        val_clips: int = 32,
        target_taps: int = 33,
    ) -> None:
        self.clip_len = clip_len
        self.batch_size = batch_size
        self.lr = lr
        self.val_clips = val_clips
        win = torch.hann_window(target_taps, periodic=False)
        self.target_kernel = (win / win.sum()).view(1, 1, -1)
        self.space = SearchSpace(
            [
                Choice("n_layers", (2, 3, 4, 5, 6, 8)),
                Choice("channels", (4, 8, 16, 32)),
                Choice("kernel_size", (2, 3, 5)),
                Choice("dilation_growth", (1, 2)),
                Choice("dilation_cycle", (2, 3, 4, 6)),
                Choice("lookahead", ("causal", "centered")),
            ]
        )

    def build(self, config: Config) -> nn.Module:
        return TinyWaveNet(**config)

    def static_info(self, config: Config) -> StaticInfo:
        model = self.build(config)
        return StaticInfo(
            sample_rate=self.sample_rate,
            past_samples=model.past,
            future_samples=model.future,
            params=count_params(model),
            macs_per_sample=conv1d_macs_per_sample(model),
        )

    # Synthetic data

    def _batch(self, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        seg = 256
        n_seg = self.clip_len // seg + 1
        shift = int(torch.randint(0, seg, (1,), generator=gen))

        def gate() -> torch.Tensor:
            g = (torch.rand(n, n_seg, generator=gen) > 0.5).float()
            return g.repeat_interleave(seg, dim=1)[:, shift : shift + self.clip_len]

        noise = 0.3 * torch.randn(n, self.clip_len, generator=gen)
        freq = 100.0 + 1500.0 * torch.rand(n, 1, generator=gen)
        t = torch.arange(self.clip_len)[None, :] / self.sample_rate
        sine = 0.5 * torch.sin(2 * math.pi * freq * t)
        x = (gate() * noise + gate() * sine).unsqueeze(1)
        pad = self.target_kernel.shape[-1] // 2
        y = torch.tanh(2.0 * F.conv1d(F.pad(x, (pad, pad)), self.target_kernel))
        return x, y

    def train_eval(self, model, config, budget, seed, device):
        gen = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        model.train()
        last = math.inf
        for _ in range(budget):
            x, y = self._batch(self.batch_size, gen)
            loss = F.mse_loss(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last = float(loss.detach())
        model.eval()
        with torch.no_grad():
            x, y = self._batch(self.val_clips, torch.Generator().manual_seed(12345))
            x, y = x.to(device), y.to(device)
            nmse = float(F.mse_loss(model(x), y) / y.pow(2).mean())
        return {"loss": nmse, "nmse_db": 10 * math.log10(max(nmse, 1e-12)), "train_loss": last}
