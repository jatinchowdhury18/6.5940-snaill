"""Adversarial loss for SAME-S training: the SAME paper's Stage 1 discriminator set

Paper (Sec. 3.2.1): the Encodec multi-scale STFT discriminator at FFT 128 to 2048, plus a
PQMF subband view and a chroma view, 7 discriminators. Relativistic paired softplus loss
(Eqs. 8, 9) and feature matching (Eq. 10). The paper gives no PQMF band count or filter, no
chroma computation, and no layer sizes, so those are chosen here (see each class).

Not used by the search: in our runs the adversarial terms didn't reduce the frame artifacts
(NOTES.md). Kept for work on a demo model.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class _ConvStack(nn.Module):
    """Weight-normed 2D convs, dilated in time, with leaky ReLU. Returns (logits, features)"""

    def __init__(self, in_channels: int, channels: int = 32) -> None:
        super().__init__()
        c = channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(in_channels, c, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 1), padding=(1, 4))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 2), padding=(1, 8))),
            weight_norm(nn.Conv2d(c, c, (3, 9), stride=(2, 1), dilation=(1, 4), padding=(1, 16))),
            weight_norm(nn.Conv2d(c, c, (3, 3), padding=(1, 1))),
        ])
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3), padding=(1, 1)))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.2)
            feats.append(h)
        return self.out(h), feats


class STFTDiscriminator(nn.Module):
    """Encodec style: real and imaginary STFT of both channels as a 4 channel image"""

    def __init__(self, n_fft: int, channels: int = 32) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.net = _ConvStack(4, channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), self.n_fft, self.n_fft // 4, window=self.window, return_complex=True)
        s = torch.view_as_real(s).reshape(B, C, *s.shape[-2:], 2)  # [B, C, F, frames, 2]
        return self.net(s.permute(0, 1, 4, 2, 3).reshape(B, C * 2, s.shape[2], s.shape[3]))


def pqmf_filters(bands: int, taps_per_band: int = 8, beta: float = 9.0) -> torch.Tensor:
    """Cosine-modulated pseudo-QMF analysis filters [bands, 1, L], the usual design (as in RAVE
    and HILCodec): a Kaiser window lowpass prototype with cutoff pi / (2 bands), modulated to
    each band"""
    L = bands * taps_per_band
    n = torch.arange(L, dtype=torch.float64) - (L - 1) / 2
    fc = 1.0 / (2 * bands)
    proto = fc * torch.sinc(fc * n) * torch.kaiser_window(L, periodic=False, beta=beta, dtype=torch.float64)
    k = torch.arange(bands, dtype=torch.float64)[:, None]
    h = 2 * proto * torch.cos((2 * k + 1) * math.pi / (2 * bands) * n + (-1.0) ** k * math.pi / 4)
    return h.float()[:, None, :]


class PQMFDiscriminator(nn.Module):
    """2D convs over the (subband, time) plane of a 16 band PQMF analysis"""

    def __init__(self, bands: int = 16, channels: int = 32) -> None:
        super().__init__()
        self.bands = bands
        self.register_buffer("h", pqmf_filters(bands), persistent=False)
        self.net = _ConvStack(2, channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        L = self.h.shape[-1]
        sub = F.conv1d(F.pad(x.reshape(B * C, 1, T), (L // 2, L // 2 - 1)), self.h, stride=self.bands)
        return self.net(sub.reshape(B, C, self.bands, -1))


class ChromaDiscriminator(nn.Module):
    """48-bin chromagram (4 bins per semitone): STFT magnitude mapped to pitch class bins with a
    Gaussian weight in pitch (bins above 40 Hz), log compressed, then 2D convs with circular
    padding along the pitch class axis"""

    def __init__(self, sample_rate: int, n_fft: int = 4096, bins: int = 48, channels: int = 32) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        f = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
        d = (bins * torch.log2(f.clamp(min=1e-3) / 440.0)[None, :] - torch.arange(bins)[:, None]) % bins
        d = torch.minimum(d, bins - d)
        w = torch.exp(-0.5 * d**2) * (f >= 40.0)
        self.register_buffer("fb", w / w.sum(1, keepdim=True).clamp(min=1e-8), persistent=False)
        c = channels
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(a, b, (3, 5), stride=(s, 1)))
                                    for a, b, s in [(2, c, 1), (c, c, 2), (c, c, 1), (c, c, 1)]])
        self.out = weight_norm(nn.Conv2d(c, 1, (3, 3)))

    @staticmethod
    def _pad(h: torch.Tensor, kt: int) -> torch.Tensor:
        return F.pad(F.pad(h, (0, 0, 1, 1), mode="circular"), (kt // 2, kt // 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), self.n_fft, self.n_fft // 8, window=self.window, return_complex=True)
        h = torch.log1p(100 * torch.einsum("pf,nft->npt", self.fb, s.abs()))
        h = h.reshape(B, C, *h.shape[-2:])  # [B, 2, bins, frames]
        feats = []
        for conv in self.convs:
            h = F.leaky_relu(conv(self._pad(h, 5)), 0.2)
            feats.append(h)
        return self.out(self._pad(h, 3)), feats


class PaperDiscriminator(nn.Module):
    """The paper's Stage 1 set: STFT at FFT 2048 to 128, PQMF, chroma (7 discriminators)"""

    def __init__(self, sample_rate: int, channels: int = 32) -> None:
        super().__init__()
        self.discs = nn.ModuleList([STFTDiscriminator(n, channels) for n in (2048, 1024, 512, 256, 128)]
                                   + [PQMFDiscriminator(channels=channels), ChromaDiscriminator(sample_rate, channels=channels)])

    def forward(self, x: torch.Tensor):
        return [d(x) for d in self.discs]


def d_loss(disc: PaperDiscriminator, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Discriminator loss (Eq. 8), log(1 + exp(-(D(x) - D(y)))), with y detached"""
    loss = sum(F.softplus(-(lr - lf)).mean() for (lr, _), (lf, _) in zip(disc(x), disc(y.detach())))
    return loss / len(disc.discs)


def g_losses(disc: PaperDiscriminator, y: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(adversarial, feature matching) for the generator. Adversarial is Eq. 9,
    log(1 + exp(D(x) - D(y))), with D(x) detached. Feature matching is Eq. 10, with each layer's
    L1 normalised by the mean size of its real features"""
    with torch.no_grad():
        real = disc(x)
    adv = fm = 0.0
    n_feats = 0
    for (lr, fr), (lf, ff) in zip(real, disc(y)):
        adv = adv + F.softplus(lr - lf).mean()
        for a, b in zip(fr, ff):
            fm = fm + (a - b).abs().mean() / (a.abs().mean() + 1e-8)
            n_feats += 1
    return adv / len(disc.discs), fm / n_feats
