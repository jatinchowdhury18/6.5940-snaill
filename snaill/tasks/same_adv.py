"""Adversarial loss for SAME-S training: a multi-scale complex STFT discriminator

Like Encodec's MS-STFTD (also used by Stable Audio's Oobleck autoencoders). Each scale sees
the real and imaginary STFT of both channels as a 4 channel image and is a small stack of
2D convs dilated in time. Hinge loss, plus feature matching on every layer's output.

Optionally also HiFi-GAN style period discriminators, which fold the waveform into rows of
`period` samples. With the patch size as a period, every patch edge lands in the same column,
so edge artifacts are easy to see (the STFT discriminator alone barely reduced them). They
also get the first difference of the waveform, because their (k, 1) kernels never compare
neighbouring columns, and the step across an edge is what gives it away.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class STFTDiscriminator(nn.Module):
    def __init__(self, n_fft: int, channels: int = 32, in_channels: int = 4) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        c = channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(in_channels, c, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 2), padding=(1, 8))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 4), padding=(1, 16))),
            weight_norm(nn.Conv2d(c, c, (3, 3), padding=(1, 1))),
        ])
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """x [B, 2, T] to (logits, feature maps)"""
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), self.n_fft, self.n_fft // 4, window=self.window, return_complex=True)
        s = torch.view_as_real(s).reshape(B, C, *s.shape[-2:], 2)  # [B, C, F, frames, 2]
        h = s.permute(0, 1, 4, 2, 3).reshape(B, C * 2, s.shape[2], s.shape[3])  # [B, 2C, F, frames]
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            feats.append(h)
        return self.out(h), feats


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, channels: tuple[int, ...] = (32, 64, 128, 128), in_channels: int = 4) -> None:
        super().__init__()
        self.period = period
        chans = (in_channels,) + channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(a, b, (5, 1), stride=(3, 1), padding=(2, 0))) for a, b in zip(chans[:-1], chans[1:])
        ])
        self.out = weight_norm(nn.Conv2d(chans[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = torch.cat([x, x - F.pad(x, (1, 0))[..., :-1]], dim=1)  # Waveform and first difference
        B, C, T = x.shape
        x = F.pad(x, (0, (-T) % self.period), mode="reflect")
        h = x.reshape(B, C, -1, self.period)  # [B, C, rows, period]
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            feats.append(h)
        return self.out(h), feats


def pqmf_filters(bands: int, taps_per_band: int = 8, beta: float = 9.0) -> torch.Tensor:
    """Cosine-modulated pseudo-QMF analysis filters [bands, 1, L]. The paper gives no design,
    so this is the usual one (as in RAVE and HILCodec): a Kaiser window lowpass prototype with
    cutoff pi / (2 bands), modulated to each band"""
    L = bands * taps_per_band
    n = torch.arange(L, dtype=torch.float64) - (L - 1) / 2
    fc = 1.0 / (2 * bands)  # Cycles per sample over 2, i.e. normalised to Nyquist 1
    proto = fc * torch.sinc(fc * n) * torch.kaiser_window(L, periodic=False, beta=beta, dtype=torch.float64)
    k = torch.arange(bands, dtype=torch.float64)[:, None]
    phase = (-1.0) ** k * math.pi / 4
    h = 2 * proto * torch.cos((2 * k + 1) * math.pi / (2 * bands) * n + phase)
    return h.float()[:, None, :]


class PQMFDiscriminator(nn.Module):
    """Paper: PQMF subbands, weight-normed 2D convs over the (subband, time) plane. The band
    count and layers are not given. Here 16 bands and the STFT discriminator's conv stack"""

    def __init__(self, bands: int = 16, channels: int = 32) -> None:
        super().__init__()
        self.bands = bands
        self.register_buffer("h", pqmf_filters(bands), persistent=False)
        self.d = STFTDiscriminator(2, channels, in_channels=2)  # n_fft unused, only its convs

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        L = self.h.shape[-1]
        sub = F.conv1d(F.pad(x.reshape(B * C, 1, T), (L // 2, L // 2 - 1)), self.h, stride=self.bands)
        h = sub.reshape(B, C, self.bands, -1)  # [B, 2, bands, T / bands]
        feats = []
        for conv in self.d.convs:
            h = F.leaky_relu(conv(h), 0.2)
            feats.append(h)
        return self.d.out(h), feats


class ChromaDiscriminator(nn.Module):
    """Paper: a 48-bin chromagram (4 bins per semitone), discriminating on pitch class
    distributions. How it is computed is not given. Here: STFT magnitude mapped to pitch class
    bins with a Gaussian weight in log frequency (bins above 40 Hz), log compressed, and a 2D
    conv stack with circular padding along the pitch class axis"""

    def __init__(self, sample_rate: int = 48000, n_fft: int = 4096, bins: int = 48, channels: int = 32,
                 octave: float | None = None) -> None:
        """octave: if given, weight frequencies by a Gaussian (std 1 octave) around octave
        `octave` (centred at 16.35 * 2^octave Hz), for the paper's Stage 3 octave-centred set"""
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        f = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
        pc = bins * torch.log2(f.clamp(min=1e-3) / 440.0)  # In chroma bins
        d = (pc[None, :] - torch.arange(bins)[:, None]) % bins
        d = torch.minimum(d, bins - d)
        w = torch.exp(-0.5 * d**2) * (f >= 40.0)
        if octave is not None:
            w = w * torch.exp(-0.5 * (torch.log2(f.clamp(min=1e-3) / 16.35) - octave) ** 2)[None, :]
        self.register_buffer("fb", w / w.sum(1, keepdim=True).clamp(min=1e-8), persistent=False)
        c = channels
        chans = [(2, c, 1), (c, c, 2), (c, c, 1), (c, c, 1)]
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(a, b, (3, 5), stride=(s, 1), padding=0)) for a, b, s in chans])
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3), padding=0))

    @staticmethod
    def _pad(h: torch.Tensor, kt: int) -> torch.Tensor:
        h = F.pad(h, (0, 0, 1, 1), mode="circular")  # Pitch class wraps around
        return F.pad(h, (kt // 2, kt // 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), self.n_fft, self.n_fft // 8, window=self.window, return_complex=True)
        chroma = torch.log1p(100 * torch.einsum("pf,nft->npt", self.fb, s.abs()))
        h = chroma.reshape(B, C, *chroma.shape[-2:])  # [B, 2, bins, frames]
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(self._pad(h, 5)), 0.2)
            feats.append(h)
        return self.out(self._pad(h, 3)), feats


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(self, fft_sizes: tuple[int, ...] = (2048, 1024, 512, 256, 128), channels: int = 32,
                 periods: tuple[int, ...] = (), pqmf: bool = False, chroma: bool = False) -> None:
        super().__init__()
        # pqmf and chroma give the paper's Stage 1 set of 7 discriminators
        self.discs = nn.ModuleList([STFTDiscriminator(n, channels) for n in fft_sizes]
                                   + [PeriodDiscriminator(p) for p in periods]
                                   + ([PQMFDiscriminator(channels=channels)] if pqmf else [])
                                   + ([ChromaDiscriminator(channels=channels)] if chroma else []))

    def forward(self, x: torch.Tensor):
        return [d(x) for d in self.discs]


def paper_discriminator(stage: int, sample_rate: int = 48000, channels: int = 32) -> MultiScaleSTFTDiscriminator:
    """The paper's discriminator set. Stages 1 and 2 (Sec. 3.2.1): MS-STFT at FFT 128 to 2048,
    PQMF, chroma (7). Stage 3 (Sec. 3.2.2): STFT at FFT 128, 1024, 4096, chroma at octave
    centres 1, 5, 9, patched waveform at prime sizes 29, 443, 953, and the PQMF one (10). The
    paper's Stage 3 STFT, chroma and patched ones are transformer based. These are the conv
    versions above (the patched waveform ones are PeriodDiscriminator, which folds the waveform
    into non-overlapping patches of that size)"""
    if stage < 3:
        return MultiScaleSTFTDiscriminator((2048, 1024, 512, 256, 128), channels, pqmf=True, chroma=True)
    d = MultiScaleSTFTDiscriminator((4096, 1024, 128), channels, periods=(29, 443, 953), pqmf=True)
    d.discs.extend(ChromaDiscriminator(sample_rate, channels=channels, octave=o) for o in (1, 5, 9))
    return d


def d_loss(disc: MultiScaleSTFTDiscriminator, y: torch.Tensor, x: torch.Tensor, kind: str = "hinge") -> torch.Tensor:
    """Discriminator loss (y is detached). "hinge", or "rpgan": the paper's relativistic
    paired softplus loss (Eq. 8), log(1 + exp(-(D(x) - D(y))))"""
    loss = 0.0
    for (lr, _), (lf, _) in zip(disc(x), disc(y.detach())):
        if kind == "rpgan":
            loss = loss + F.softplus(-(lr - lf)).mean()
        else:
            loss = loss + F.relu(1 - lr).mean() + F.relu(1 + lf).mean()
    return loss / len(disc.discs)


def g_losses(disc: MultiScaleSTFTDiscriminator, y: torch.Tensor, x: torch.Tensor,
             kind: str = "hinge") -> tuple[torch.Tensor, torch.Tensor]:
    """(adversarial, feature matching) losses for the generator. "rpgan" is Eq. 9,
    log(1 + exp(D(x) - D(y))), with D(x) detached"""
    adv = fm = 0.0
    n_feats = 0
    with torch.no_grad():
        real = disc(x)
    for (lr, fr), (lf, ff) in zip(real, disc(y)):
        adv = adv + (F.softplus(lr - lf).mean() if kind == "rpgan" else F.relu(1 - lf).mean())
        for a, b in zip(fr, ff):
            fm = fm + (a - b).abs().mean() / (a.abs().mean() + 1e-8)
            n_feats += 1
    return adv / len(disc.discs), fm / n_feats
