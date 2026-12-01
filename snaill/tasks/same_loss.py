"""SAME reconstruction loss (Parker et al. 2026, arXiv 2605.18613, Section 3.1)

Per STFT resolution (Eq. 2, unweighted sum over 7 resolutions):
 - spectral contrast (Eq. 3)
 - adaptive log magnitude L1 (Eq. 4)
 - phase aware loss: instantaneous frequency + group delay + complex distance (Eqs. 5 to 7)
K-weighting pre-emphasis before the STFT, and the loss is computed on both left/right and mid/side

The defaults follow the paper (7 resolutions, 75% overlap), and the SAME-S task uses them.
Every term is invariant to the overall size of the error (contrast and log magnitude are
normalised by the signal, IF and GD compare neighbouring phase differences, cd is normalised
by the residual's own spread), so on its own this loss traps training from scratch. The
SAME-S task adds a waveform MSE for that reason (NOTES.md, decoder bisection).

The phase terms use Re(U_X conj(U_Y)) = Re(Q_cur conj(Q_prev)) with Q = (X / |X|) conj(Y / |Y|),
which matches Eqs. 5 and 6 up to where the epsilon goes, and needs one complex product.

Not in the paper, so chosen here: Hann window, the epsilon values, and the exact K-weighting implementation (BS.1770 filters, applied as a
truncated FIR with FFT convolution so it runs the same on every device).
Also not included: the adversarial, distillation, semantic, and contrastive losses
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

FFT_SIZES = (32, 64, 128, 256, 512, 1024, 2048)


def _biquad_high_shelf(fs: float, fc: float, gain_db: float, q: float) -> tuple[list, list]:
    """Shelf parameterization from B. De Man's derivation of the BS.1770 filters"""
    vh = 10 ** (gain_db / 20)
    vb = vh**0.4996667741545416
    K = math.tan(math.pi * fc / fs)
    b = [vh + vb * K / q + K * K, 2 * (K * K - vh), vh - vb * K / q + K * K]
    a = [1 + K / q + K * K, 2 * (K * K - 1), 1 - K / q + K * K]
    return b, a


def _biquad_high_pass(fs: float, fc: float, q: float) -> tuple[list, list]:
    w0 = 2 * math.pi * fc / fs
    cw, alpha = math.cos(w0), math.sin(w0) / (2 * q)
    b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
    a = [1 + alpha, -2 * cw, 1 - alpha]
    return b, a


def k_weighting_biquads(fs: float) -> list[tuple[list, list]]:
    """ITU-R BS.1770 K-weighting (shelf, then high pass) at any sample rate, normalized so a[0] = 1
    Parameters from B. De Man's fit to the BS.1770 48 kHz coefficients"""
    stages = [
        _biquad_high_shelf(fs, 1681.974450955533, 3.999843853973347, 0.7071752369554196),
        _biquad_high_pass(fs, 38.13547087602444, 0.5003270373238773),
    ]
    return [([bi / a[0] for bi in b], [ai / a[0] for ai in a]) for b, a in stages]


def k_weighting_ir(fs: float, n_taps: int) -> torch.Tensor:
    """Impulse response of the K-weighting filter, truncated to n_taps"""
    h = [1.0] + [0.0] * (n_taps - 1)
    for b, a in k_weighting_biquads(fs):
        out, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
        for x0 in h:
            y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
            out.append(y0)
            x2, x1, y2, y1 = x1, x0, y1, y0
        h = out
    return torch.tensor(h, dtype=torch.float32)


def _fft_filter(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Causal FIR filter along the last axis, same length as x"""
    T = x.shape[-1]
    n = 1 << (T + h.shape[-1] - 1).bit_length()
    return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)[..., :T]


def _std(x: torch.Tensor) -> torch.Tensor:
    """Std over (freq, time) per spectrogram, shape [N, 1, 1]"""
    return x.flatten(1).std(dim=1)[:, None, None]


PARTS = ("contrast", "logmag", "if", "gd", "cd")


class SameReconLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        fft_sizes: tuple[int, ...] = FFT_SIZES,
        overlap: float = 0.75,
        k_weighting: bool = True,
        k_taps: int = 4096,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.hops = tuple(max(1, round(n * (1 - overlap))) for n in self.fft_sizes)
        self.eps = eps
        if k_weighting:
            self.register_buffer("k_ir", k_weighting_ir(sample_rate, k_taps), persistent=False)
        else:
            self.k_ir = None
        for n in self.fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def _spec(self, x: torch.Tensor, n: int, hop: int) -> torch.Tensor:
        return torch.stft(x, n, hop, window=getattr(self, f"win_{n}"), return_complex=True)

    def _phase(self, Q: torch.Tensor, A: torch.Tensor, dim: int) -> torch.Tensor:
        """L_IF (dim=-1, across frames) or L_GD (dim=-2, across bins)
        Q = unit phasor of X times conj(unit phasor of Y), A = |X| |Y| (detached).
        Re(U_X conj(U_Y)) = Re(Q_cur conj(Q_prev)), so one product serves both phasor pairs"""
        n = Q.shape[dim]
        qc, qp = Q.narrow(dim, 1, n - 1), Q.narrow(dim, 0, n - 1)
        re = qc.real * qp.real + qc.imag * qp.imag
        with torch.no_grad():
            # Geometric mean of the four magnitudes (squared), normalized to mean 1
            w = (A.narrow(dim, 1, n - 1) * A.narrow(dim, 0, n - 1)).sqrt()
            w = w / (w.flatten(1).mean(dim=1)[:, None, None] + self.eps)
        return (w * (1 - re)).mean()

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, return_parts: bool = False
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        """pred, target: stereo [B, 2, T]. Returns the loss and, if asked, its parts
        (summed over resolutions). Everything on the target side runs without autograd"""
        target = target.detach()
        if self.k_ir is not None:
            pred = _fft_filter(pred, self.k_ir)
            with torch.no_grad():
                target = _fft_filter(target, self.k_ir)

        def lr_ms(x: torch.Tensor) -> torch.Tensor:
            l, r = x[:, 0], x[:, 1]
            return torch.stack([l, r, (l + r) / 2, (l - r) / 2], dim=1).flatten(0, 1)

        p, t = lr_ms(pred), lr_ms(target)
        sums = [pred.new_zeros(()) for _ in PARTS]
        for n, hop in zip(self.fft_sizes, self.hops):
            X = self._spec(p, n, hop)  # X predicted, Y reference (paper notation)
            mx = X.abs()
            with torch.no_grad():
                Y = self._spec(t, n, hop)
                my = Y.abs()
                uy = Y / (my + self.eps)
                sigma = (_std(mx) ** 2 + _std(my) ** 2).sqrt() + self.eps
                A = mx.detach() * my

            contrast = ((my - mx).flatten(1).norm(dim=1) / ((mx + my).flatten(1).norm(dim=1) + self.eps)).mean()
            logmag = (torch.log1p(mx / sigma) - torch.log1p(my / sigma)).abs().mean()

            Q = (X / (mx + self.eps)) * uy.conj()
            l_if = self._phase(Q, A, -1)
            l_gd = self._phase(Q, A, -2)

            d2 = torch.view_as_real(X - Y).pow(2).sum(-1)
            with torch.no_grad():
                sigma_d = _std(d2) + self.eps
            l_cd = torch.log1p(d2 / sigma_d).mean()

            for i, v in enumerate((contrast, logmag, l_if, l_gd, l_cd)):
                sums[i] = sums[i] + v
        total = torch.stack(sums).sum()
        if not return_parts:
            return total, None
        values = torch.stack(sums).detach().tolist()  # One device sync
        return total, dict(zip(PARTS, values))
