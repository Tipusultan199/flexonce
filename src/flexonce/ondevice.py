"""The same computation as in ``signals``, ``wear`` and ``metric``, written as PyTorch layers: for graphics cards, phones and watches.

Everything that belongs to the wearer (position of the band, usual level, taught signs) is an input, not a weight. So teaching a sign or
putting the band on again never needs training, and nothing personal is stored in the model file.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .signals import BANDS, ELECTRODES, HOP, KINDS, N_FFT, NEIGHBOURS, QUIET, RANGES, WINDOW, _bands, _f, _taper

SAMPLES = (WINDOW - 1) * HOP + N_FFT  # raw samples behind one window
LOG10 = float(np.log(10))


class SignalNumbers(nn.Module):
    """Raw EMG in microvolts (windows x samples x 16, 1 kHz) -> windows x time steps x 16 x 24."""

    def __init__(self):
        super().__init__()
        used = np.flatnonzero((_f >= BANDS[0]) & (_f < BANDS[-1]))
        angle = 2 * np.pi * used[:, None] * np.arange(N_FFT)[None] / N_FFT
        wave = np.concatenate([np.cos(angle), -np.sin(angle)]) * _taper
        wave = wave - wave.mean(1, keepdims=True)  # the same as removing the average of every short piece first
        self.register_buffer("wave", torch.from_numpy(wave[:, None].astype(np.float32)))
        self.register_buffer("bands", torch.from_numpy(_bands[:, used]))
        self.parts = [(int(np.argmax(_f[used] >= a)), int((_f[used] < b).sum())) for a, b in RANGES]
        self.count = len(used)

    @staticmethod
    def _smooth(v: torch.Tensor) -> torch.Tensor:
        p = torch.cat([v[..., :1], v, v[..., -1:]], -1)
        return (p[..., :-2] + p[..., 1:-1] + p[..., 2:]) / 3

    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        n = emg.shape[0]
        y = F.conv1d(emg.transpose(1, 2).reshape(n * ELECTRODES, 1, -1), self.wave, stride=HOP)
        y = y.reshape(n, ELECTRODES, 2, self.count, -1)
        re, im = y[:, :, 0], y[:, :, 1]  # windows x 16 x frequencies x time steps
        power = re * re + im * im
        out = [torch.log(self.bands @ power + 1e-2) / LOG10]
        for a, b in self.parts:
            r, i = re[:, :, a:b], im[:, :, a:b]
            own = self._smooth(power[:, :, a:b].sum(2))
            for k in NEIGHBOURS:
                r2, i2, other = (torch.cat([v[:, -k:], v[:, :-k]], 1) for v in (r, i, own))
                size = 2 / torch.sqrt(own * other + QUIET)
                out.append((self._smooth((r * r2 + i * i2).sum(2)) * size)[:, :, None])
                out.append((self._smooth((i * r2 - r * i2).sum(2)) * size)[:, :, None])
        return torch.cat(out, 2).permute(0, 3, 1, 2)


class Recognizer(nn.Module):
    """Two seconds of raw EMG -> 120 numbers. The answer is the taught sign whose own 120 numbers give the largest product with them."""

    def __init__(self, weights: np.ndarray):
        super().__init__()
        self.numbers = SignalNumbers()
        self.register_buffer("weights", torch.from_numpy(np.array(weights, np.float32)))

    def forward(self, emg: torch.Tensor, matrix: torch.Tensor, usual: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """``emg`` windows x 2044 x 16 (microvolts, 1 kHz), ``matrix`` 24 x 16 x 16 (from ``Wear.matrix``), ``usual`` and ``scale`` 16 x 48."""
        x = self.numbers(emg)
        mean = x.mean(1, keepdim=True)
        spread = torch.sqrt(((x - mean) ** 2).mean(1) + 1e-12)
        both = [(m @ v.transpose(1, 2)[..., None])[..., 0].transpose(1, 2) for m, v in ((matrix, mean[:, 0]), (matrix.abs(), spread))]
        z = (torch.cat(both, 2) - usual) / scale
        y = z.reshape(-1, ELECTRODES * 2 * KINDS) @ self.weights
        return y / torch.sqrt((y * y).sum(1, keepdim=True) + 1e-12)
