"""BRAVE model (Caspe et al. 2025, "Designing Neural Synthesizers for Low-Latency Interaction")

The BRAVE repo (https://github.com/fcaspe/BRAVE) has no model code of its own. It trains the
RAVE v1 modules of acids-rave 2.3 (https://github.com/acids-ircam/RAVE) with gin configs
(BRAVE/configs/*.gin) that make them causal, drop the noise generator, shrink the compression
ratio, widen the dilations, lower the PQMF attenuation and halve the capacity.

This file ports the modules those configs use, as they run during training (cached_conv off,
padding mode "causal"), to plain torch + numpy, so the task needs neither gin, lightning,
cached_conv, torchaudio nor scipy:
 - rave/pqmf.py: CachedPQMF and its prototype filter design (scipy kaiserord, firwin and fmin
   are ported below, and give the same filters)
 - rave/blocks.py: Encoder, VariationalEncoder, Generator, UpsampleLayer, ResidualStack,
   ResidualBlock, ResidualLayer
 - rave/core.py: MultiScaleSTFT (magnitude), AudioDistanceV1, mean_difference, hinge_gan, mod_sigmoid
 - rave/discriminator.py: ConvNet, MultiScaleDiscriminator
 - rave/model.py: RAVE.encode / decode / forward and the losses of RAVE.training_step (BraveModel)

Settings every BRAVE config shares are fixed here rather than exposed: causal padding, conv bias off,
weight norm in the decoder, BatchNorm in the encoder, repeat_layers 1, loud_stride 1, no noise
generator, residual kernel size 3, discriminator kernel 15 / stride 4 / 4 layers / 3 scales.

RAVE and BRAVE are released under CC BY-NC 4.0, and so is this port of their code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

# Scipy ports (only what rave/pqmf.py calls)


def _kaiser_beta(a: float) -> float:
    """scipy.signal.kaiser_beta"""
    if a > 50:
        return 0.1102 * (a - 8.7)
    if a > 21:
        return 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21)
    return 0.0


def _kaiserord(ripple: float, width: float) -> tuple[int, float]:
    """scipy.signal.kaiserord (width as a fraction of Nyquist)"""
    a = abs(ripple)
    if a < 8:
        raise ValueError("requested maximum ripple attenuation is too small for the Kaiser formula")
    numtaps = (a - 7.95) / 2.285 / (np.pi * width) + 1
    return int(math.ceil(numtaps)), _kaiser_beta(a)


def _firwin_lowpass(numtaps: int, cutoff: float, beta: float, nyq: float) -> np.ndarray:
    """scipy.signal.firwin(numtaps, cutoff, window=("kaiser", beta), scale=False, nyq=nyq)"""
    c = cutoff / nyq
    m = np.arange(numtaps) - 0.5 * (numtaps - 1)
    return c * np.sinc(c * m) * np.kaiser(numtaps, beta)


def _fmin_1d(func, x0: float, xtol: float = 1e-4, ftol: float = 1e-4) -> float:
    """scipy.optimize.fmin (Nelder-Mead, default settings) for one variable"""
    rho, chi, psi, sigma = 1.0, 2.0, 0.5, 0.5
    maxiter = maxfun = 200
    sim = np.array([x0, (1 + 0.05) * x0 if x0 != 0 else 0.00025], dtype=float)
    fcalls = 0

    def f(x: float) -> float:
        nonlocal fcalls
        fcalls += 1
        return float(func(x))

    fsim = np.array([f(x) for x in sim])
    order = np.argsort(fsim)
    sim, fsim = sim[order], fsim[order]
    iterations = 1
    while fcalls < maxfun and iterations < maxiter:
        if abs(sim[1] - sim[0]) <= xtol and abs(fsim[0] - fsim[1]) <= ftol:
            break
        xbar = sim[0]  # Centroid of all points but the worst (one point in 1D)
        xr = (1 + rho) * xbar - rho * sim[-1]
        fxr = f(xr)
        shrink = False
        if fxr < fsim[0]:
            xe = (1 + rho * chi) * xbar - rho * chi * sim[-1]
            fxe = f(xe)
            sim[-1], fsim[-1] = (xe, fxe) if fxe < fxr else (xr, fxr)
        elif fxr < fsim[-2]:
            sim[-1], fsim[-1] = xr, fxr
        else:
            if fxr < fsim[-1]:
                xc = (1 + psi * rho) * xbar - psi * rho * sim[-1]
                fxc = f(xc)
                if fxc <= fxr:
                    sim[-1], fsim[-1] = xc, fxc
                else:
                    shrink = True
            else:
                xcc = (1 - psi) * xbar + psi * sim[-1]
                fxcc = f(xcc)
                if fxcc < fsim[-1]:
                    sim[-1], fsim[-1] = xcc, fxcc
                else:
                    shrink = True
            if shrink:
                sim[1] = sim[0] + sigma * (sim[1] - sim[0])
                fsim[1] = f(sim[1])
        iterations += 1
        order = np.argsort(fsim)
        sim, fsim = sim[order], fsim[order]
    return float(sim[0])


# PQMF (rave/pqmf.py)


def kaiser_filter(wc: float, atten: float, N: int | None = None) -> np.ndarray:
    """acids-rave 2.3 (which BRAVE pins) passes nyq=pi to firwin. Later RAVE versions pass fs=pi,
    which doubles the normalized cutoff and so designs different filters"""
    N_, beta = _kaiserord(atten, wc / np.pi)
    N_ = 2 * (N_ // 2) + 1
    N = N if N is not None else N_
    return _firwin_lowpass(N, wc, beta, nyq=np.pi)


def loss_wc(wc: float, atten: float, M: int, N: int | None) -> float:
    """Objective from https://ieeexplore.ieee.org/document/681427"""
    h = kaiser_filter(wc, atten, N)
    g = np.convolve(h, h[::-1], "full")
    g = abs(g[g.shape[-1] // 2 :: 2 * M][1:])
    return np.max(g)


def get_prototype(atten: float, M: int, N: int | None = None) -> np.ndarray:
    """Lowpass prototype filter for an M band PQMF with the given stopband attenuation (dB)"""
    wc = _fmin_1d(lambda w: loss_wc(w, atten, M, N), 1 / M)
    return kaiser_filter(wc, atten, N)


def get_qmf_bank(h: torch.Tensor, n_band: int) -> torch.Tensor:
    """Cosine modulate the prototype into n_band filters"""
    k = torch.arange(n_band).reshape(-1, 1)
    N = h.shape[-1]
    t = torch.arange(-(N // 2), N // 2 + 1)
    p = (-1) ** k * math.pi / 4
    mod = torch.cos((2 * k + 1) * math.pi / (2 * n_band) * t + p)
    return 2 * h * mod


def _center_pad_next_pow_2(x: torch.Tensor) -> torch.Tensor:
    next_2 = 2 ** math.ceil(math.log2(x.shape[-1]))
    pad = next_2 - x.shape[-1]
    return F.pad(x, (pad // 2, pad // 2 + int(pad % 2)))


def _make_odd(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x, (0, 1)) if not x.shape[-1] % 2 else x


def _reverse_half(x: torch.Tensor) -> torch.Tensor:
    mask = torch.ones_like(x)
    mask[..., 1::2, ::2] = -1
    return x * mask


class CausalPQMF(nn.Module):
    """rave.pqmf.CachedPQMF with causal padding, as BRAVE trains it
    forward: [B, 1, T] to [B, n_band, T / n_band], inverse: back. The filters are fixed buffers"""

    def __init__(self, attenuation: float, n_band: int) -> None:
        super().__init__()
        if n_band & (n_band - 1):
            raise ValueError("n_band must be a power of 2")
        self.n_band = n_band
        self.attenuation = attenuation
        h = torch.from_numpy(get_prototype(attenuation, n_band)).float()
        hk = _center_pad_next_pow_2(get_qmf_bank(h, n_band))
        hkf = _make_odd(hk).unsqueeze(1)  # [M, 1, K]
        # "c (t m) -> m c t"
        hki = hk.flip(-1)
        hki = hki.reshape(hki.shape[0], -1, n_band).permute(2, 0, 1)
        hki = _make_odd(hki)  # [M, M, K_inv]
        self.register_buffer("hkf", hkf.contiguous())
        self.register_buffer("hki", hki.contiguous())

    @property
    def analysis_taps(self) -> int:
        return self.hkf.shape[-1]

    @property
    def synthesis_taps(self) -> int:
        return self.hki.shape[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_band == 1:
            return x
        x = F.conv1d(F.pad(x, (self.analysis_taps - 1, 0)), self.hkf, stride=self.n_band)
        return _reverse_half(x)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_band == 1:
            return x
        m = self.n_band
        x = _reverse_half(x)
        x = F.conv1d(F.pad(x, (self.synthesis_taps - 1, 0)), self.hki) * m
        x = x.flip(1)
        x = x.permute(0, 2, 1)
        x = x.reshape(x.shape[0], x.shape[1], -1, m).permute(0, 2, 1, 3)
        return x.reshape(x.shape[0], x.shape[1], -1)


# Convolutions (cached_conv with use_cached_conv(False) and get_padding mode "causal")


class CausalConv1d(nn.Conv1d):
    """cc.Conv1d(..., padding=cc.get_padding(kernel_size, dilation=dilation)) in causal mode
    All the padding goes on the left. cached_conv ignores the stride when padding (so do we)"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
                 dilation: int = 1, groups: int = 1, bias: bool = False) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation,
                         groups=groups, bias=bias)
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left_pad, 0)))


def mod_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 2 * torch.sigmoid(x) ** 2.3 + 1e-7


# Encoder (rave/blocks.py: Encoder, VariationalEncoder)


class Encoder(nn.Module):
    """RAVE v1 encoder (sample_norm False, repeat_layers 1, n_out 2 for the variational encoder)"""

    def __init__(self, data_size: int, capacity: int, latent_size: int, ratios: Sequence[int], n_out: int = 2) -> None:
        super().__init__()
        net: list[nn.Module] = [CausalConv1d(data_size, capacity, 7)]
        out_dim = capacity
        for i, r in enumerate(ratios):
            in_dim, out_dim = 2**i * capacity, 2 ** (i + 1) * capacity
            net += [nn.BatchNorm1d(in_dim), nn.LeakyReLU(0.2), CausalConv1d(in_dim, out_dim, 2 * r + 1, stride=r)]
        net += [nn.LeakyReLU(0.2), CausalConv1d(out_dim, latent_size * n_out, 5, groups=n_out)]
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VariationalEncoder(nn.Module):
    def __init__(self, encoder: Encoder, beta: float = 1.0) -> None:
        super().__init__()
        self.encoder = encoder
        self.beta = beta
        self.warmed_up = False  # Phase 2: the encoder is frozen (its output detached)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return z.detach() if self.warmed_up else z

    def reparametrize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, scale = z.chunk(2, 1)
        std = F.softplus(scale) + 1e-4
        var = std * std
        logvar = torch.log(var)
        z = torch.randn_like(mean) * std + mean
        kl = (mean * mean + var - logvar - 1).sum(1).mean()
        return z, self.beta * kl

    @staticmethod
    def mean(z: torch.Tensor) -> torch.Tensor:
        return z.chunk(2, 1)[0]


# Decoder (rave/blocks.py: Generator and its parts)


class ResidualLayer(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dilations: Sequence[int]) -> None:
        super().__init__()
        net: list[nn.Module] = []
        for d in dilations:
            net += [nn.LeakyReLU(0.2), weight_norm(CausalConv1d(dim, dim, kernel_size, dilation=d))]
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + x


class ResidualStack(nn.Module):
    """One ResidualBlock (a chain of ResidualLayers) per kernel size, summed"""

    def __init__(self, dim: int, kernel_sizes: Sequence[int], dilations_list: Sequence[Sequence[int]]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(*[ResidualLayer(dim, k, dilations) for dilations in dilations_list]) for k in kernel_sizes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([b(x) for b in self.blocks], 0).sum(0)


class UpsampleLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, ratio: int) -> None:
        super().__init__()
        self.ratio = ratio
        if ratio > 1:
            # cc.ConvTranspose1d does not cache when use_cached_conv is off: a plain transposed conv
            conv = nn.ConvTranspose1d(in_dim, out_dim, 2 * ratio, stride=ratio, padding=ratio // 2, bias=False)
        else:
            conv = CausalConv1d(in_dim, out_dim, 3)
        self.net = nn.Sequential(nn.LeakyReLU(0.2), weight_norm(conv))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Generator(nn.Module):
    """RAVE v1 decoder without the noise generator (use_noise False, loud_stride 1)"""

    def __init__(self, latent_size: int, capacity: int, data_size: int, ratios: Sequence[int],
                 dilations_list: Sequence[Sequence[int]], kernel_sizes: Sequence[int] = (3,)) -> None:
        super().__init__()
        n = len(ratios)
        net: list[nn.Module] = [weight_norm(CausalConv1d(latent_size, 2**n * capacity, 7))]
        out_dim = 2**n * capacity
        for i, r in enumerate(ratios):
            in_dim, out_dim = 2 ** (n - i) * capacity, 2 ** (n - i - 1) * capacity
            net.append(UpsampleLayer(in_dim, out_dim, r))
            net.append(ResidualStack(out_dim, kernel_sizes, dilations_list))
        self.net = nn.Sequential(*net)
        self.wave_gen = weight_norm(CausalConv1d(out_dim, data_size, 7))
        self.loud_gen = weight_norm(CausalConv1d(out_dim, 1, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        waveform, loudness = self.wave_gen(x), self.loud_gen(x)
        loudness = loudness.reshape(x.shape[0], 1, -1)
        return torch.tanh(waveform) * mod_sigmoid(loudness)


# The model (rave/model.py: RAVE, mono, pqmf input and output modes)


@dataclass(frozen=True)
class BraveConfig:
    """The BRAVE gin config values that differ between the paper's models"""
    capacity: int = 32
    ratios: tuple[int, ...] = (2, 2, 2, 1)
    dilations: tuple[int, ...] = (3, 9, 27, 36)  # Each becomes a residual layer with dilations [d, 1]
    n_band: int = 16
    pqmf_attenuation: float = 40
    latent_size: int = 128
    sample_rate: int = 44100

    @property
    def dilations_list(self) -> list[list[int]]:
        return [[d, 1] for d in self.dilations]

    @property
    def hop(self) -> int:
        """Audio samples per latent frame (the compression ratio Cr of the BRAVE paper)"""
        return self.n_band * math.prod(self.ratios)


class BraveModel(nn.Module):
    def __init__(self, cfg: BraveConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pqmf = CausalPQMF(cfg.pqmf_attenuation, cfg.n_band)
        self.encoder = VariationalEncoder(Encoder(cfg.n_band, cfg.capacity, cfg.latent_size, cfg.ratios))
        self.decoder = Generator(cfg.latent_size, cfg.capacity, cfg.n_band, cfg.ratios, cfg.dilations_list)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Audio [B, 1, T] to (encoder output [B, 2 * latent, T / hop], multiband input [B, n_band, T / n_band])"""
        x_multiband = self.pqmf(x)
        return self.encoder(x_multiband), x_multiband

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.pqmf.inverse(self.decoder(z))

    def forward(self, x: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Resynthesis. RAVE samples the latent. sample=False uses its mean (deterministic)"""
        z, _ = self.encode(x)
        z = self.encoder.reparametrize(z)[0] if sample else VariationalEncoder.mean(z)
        return self.decode(z)[..., : x.shape[-1]]


# Losses (rave/core.py) and discriminator (rave/discriminator.py)


def mean_difference(target: torch.Tensor, value: torch.Tensor, norm: str = "L1", relative: bool = False) -> torch.Tensor:
    diff = target - value
    if norm == "L1":
        diff = diff.abs().mean()
        return diff / target.abs().mean() if relative else diff
    if norm == "L2":
        diff = (diff * diff).mean()
        return diff / (target * target).mean() if relative else diff
    raise ValueError(f"norm must be L1 or L2, got {norm}")


class MultiScaleSTFT(nn.Module):
    """Magnitude STFTs (torchaudio Spectrogram defaults: periodic Hann, hop n / 4, centered, reflect padding)"""

    def __init__(self, scales: Sequence[int] = (2048, 1024, 512, 256, 128)) -> None:
        super().__init__()
        self.scales = tuple(scales)
        for s in self.scales:
            self.register_buffer(f"win_{s}", torch.hann_window(s), persistent=False)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = x.reshape(-1, x.shape[-1])
        return [
            torch.stft(x, s, s // 4, s, getattr(self, f"win_{s}"), center=True, pad_mode="reflect",
                       return_complex=True).abs()
            for s in self.scales
        ]


class AudioDistanceV1(nn.Module):
    """Spectral distance: relative L2 on magnitudes plus L1 on log magnitudes, summed over scales"""

    def __init__(self, scales: Sequence[int] = (2048, 1024, 512, 256, 128), log_epsilon: float = 1e-7) -> None:
        super().__init__()
        self.multiscale_stft = MultiScaleSTFT(scales)
        self.log_epsilon = log_epsilon

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        distance = x.new_zeros(())
        for sx, sy in zip(self.multiscale_stft(x), self.multiscale_stft(y)):
            lin = mean_difference(sx, sy, norm="L2", relative=True)
            log = mean_difference(torch.log(sx + self.log_epsilon), torch.log(sy + self.log_epsilon), norm="L1")
            distance = distance + lin + log
        return distance


def hinge_gan(score_real: torch.Tensor, score_fake: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    loss_dis = (torch.relu(1 - score_real) + torch.relu(1 + score_fake)).mean()
    return loss_dis, -score_fake.mean()


class ConvNet(nn.Module):
    def __init__(self, capacity: int, n_layers: int = 4, kernel_size: int = 15, stride: int = 4) -> None:
        super().__init__()
        channels = [1] + [capacity * 2**i for i in range(n_layers)]
        pad = (kernel_size - 1) // 2  # cc.get_padding(kernel_size, stride, mode="centered")[0]
        net: list[nn.Module] = []
        for i in range(n_layers):
            net.append(weight_norm(nn.Conv1d(channels[i], channels[i + 1], kernel_size, stride=stride, padding=pad)))
            net.append(nn.LeakyReLU(0.2))
        net.append(nn.Conv1d(channels[-1], 1, 1))
        self.net = nn.Sequential(*net)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for layer in self.net:
            x = layer(x)
            if isinstance(layer, nn.Conv1d):
                features.append(x)
        return features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, capacity: int, n_discriminators: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList(ConvNet(capacity) for _ in range(n_discriminators))

    def forward(self, x: torch.Tensor) -> list[list[torch.Tensor]]:
        features = []
        for layer in self.layers:
            features.append(layer(x))
            x = F.avg_pool1d(x, 2)
        return features


@dataclass
class LossWeights:
    """rave.model._default_loss_weights updated with the BRAVE configs' weights
    RAVE.training_step multiplies the feature matching term by its weight twice (once when it builds
    the term, once when it sums the terms), so feature matching is effectively weighted 10 * 10"""
    audio_distance: float = 1.0
    multiband_audio_distance: float = 1.0
    adversarial: float = 1.0
    feature_matching: float = 10.0
    beta: float = 0.1  # BetaWarmupCallback: initial and target value 0.1, so constant


@dataclass
class BraveLosses:
    """Terms of RAVE.training_step for one batch"""
    multiband: torch.Tensor
    fullband: torch.Tensor
    regularization: torch.Tensor
    y: torch.Tensor  # Resynthesized audio [B, 1, T]
    extra: dict = field(default_factory=dict)

    def generator_loss(self, w: LossWeights) -> torch.Tensor:
        return w.multiband_audio_distance * self.multiband + w.audio_distance * self.fullband + self.regularization


def reconstruction_losses(model: BraveModel, x: torch.Tensor, distance: AudioDistanceV1, w: LossWeights) -> BraveLosses:
    """Phase 1 terms: multiband and fullband spectral distances, plus the KL term"""
    z, x_multiband = model.encode(x)
    z, kl = model.encoder.reparametrize(z)
    y_multiband = model.decoder(z)
    y = model.pqmf.inverse(y_multiband)[..., : x.shape[-1]]
    y_multiband = y_multiband[..., : x_multiband.shape[-1]]
    return BraveLosses(
        multiband=distance(x_multiband, y_multiband),
        fullband=distance(x, y),
        regularization=w.beta * kl,
        y=y,
    )


def adversarial_terms(discriminator: MultiScaleDiscriminator, x: torch.Tensor, y: torch.Tensor):
    """(discriminator loss, generator adversarial loss, feature matching distance), as in RAVE.training_step"""
    features = discriminator(torch.cat([x, y], 0))
    loss_dis = loss_adv = feature_matching = x.new_zeros(())
    for scale in features:
        real = [f[: x.shape[0]] for f in scale]
        fake = [f[x.shape[0] :] for f in scale]
        feature_matching = feature_matching + sum(mean_difference(r, f, norm="L1") for r, f in zip(real, fake)) / len(real)
        _dis, _adv = hinge_gan(real[-1], fake[-1])
        loss_dis = loss_dis + _dis
        loss_adv = loss_adv + _adv
    return loss_dis, loss_adv, feature_matching / len(features)
