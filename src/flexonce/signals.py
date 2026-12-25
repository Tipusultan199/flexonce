"""From raw EMG to numbers that describe what the muscles do: 50 times per second, for each of the 16 electrodes of the ring.

Everything comes from one short Fourier transform (64 ms). Six numbers are the signal strength in six frequency bands (logarithm of the
power). The others compare an electrode with the next one, two and three electrodes, in three frequency ranges: how similar are the two
signals (in step), and which of them is ahead (a quarter period apart)? The muscle fibres under the ring decide that. Electrodes without
contact are found and filled from their neighbours.
"""

from __future__ import annotations

import numpy as np

from .archive import EMG_UNIT, POSE_RATE, RATE

ELECTRODES = 16
BANDS = (23, 47, 78, 125, 187, 281, 460)  # Hz, for the signal strength
RANGES = ((23, 78), (78, 187), (187, 460))  # Hz, for the comparison with the neighbours
NEIGHBOURS = (1, 2, 3)
LAGS = tuple(k for _ in RANGES for k in NEIGHBOURS for _ in range(2))  # the neighbour behind each comparison
SIDES = (1, -1) * (len(LAGS) // 2)  # "which is ahead" changes its sign when the ring is mirrored, "how similar" does not
LEVELS = len(BANDS) - 1
KINDS = LEVELS + len(LAGS)  # numbers per electrode and time step
HOP = RATE // POSE_RATE  # samples between two time steps (20 ms)
N_FFT = 64  # samples
WINDOW = 100  # time steps: every decision looks at 2 seconds
QUIET = 0.1  # keeps the comparison near zero when both electrodes are silent

_f = np.fft.rfftfreq(N_FFT, 1 / RATE)
_bands = np.stack([(_f >= a) & (_f < b) for a, b in zip(BANDS[:-1], BANDS[1:])]).astype(np.float32)
_bands /= _bands.sum(1, keepdims=True) * N_FFT
_taper = np.hanning(N_FFT + 2)[1:-1].astype(np.float32)


def _smooth(v: np.ndarray) -> np.ndarray:
    """Average with the time steps before and after."""
    p = np.concatenate([v[:1], v, v[-1:]])
    return (p[:-2] + p[1:-1] + p[2:]) / 3


def features(emg: np.ndarray, unit: float = EMG_UNIT) -> np.ndarray:
    """samples x 16 (1 kHz) -> time steps x 16 x 24 (50 per second)."""
    steps = (len(emg) - N_FFT) // HOP + 1
    if steps < 1:
        return np.zeros((0, ELECTRODES, KINDS), np.float32)
    w = np.lib.stride_tricks.sliding_window_view(emg.astype(np.float32) * unit, N_FFT, axis=0)[::HOP][:steps]
    x = np.fft.rfft((w - w.mean(-1, keepdims=True)) * _taper, axis=-1).astype(np.complex64)
    out = [np.log10((x.real**2 + x.imag**2) @ _bands.T + 1e-2)]
    for low, high in RANGES:
        a = x[..., (_f >= low) & (_f < high)]
        own = _smooth((a.real**2 + a.imag**2).sum(-1))
        for k in NEIGHBOURS:
            b = np.roll(a, k, 1)
            size = np.sqrt(own * np.roll(own, k, 1) + QUIET) / 2
            out.append((_smooth((a.real * b.real + a.imag * b.imag).sum(-1)) / size)[..., None])  # in step
            out.append((_smooth((a.imag * b.real - a.real * b.imag).sum(-1)) / size)[..., None])  # a quarter period ahead
    return np.concatenate(out, -1).astype(np.float32)


def dead_electrodes(feat: np.ndarray, below: float = 1.8) -> np.ndarray:
    """Electrodes whose usual signal is about 8 times weaker (1.8 powers of ten in energy) than that of the typical electrode.

    In emg2pose this happens in a quarter of all wears, most often to electrodes 0 and 1 of the left band.
    """
    level = np.median(feat[..., :LEVELS].mean(-1), 0)
    return level < np.median(level) - below


def fill_matrix(bad: np.ndarray) -> np.ndarray:
    """16 x 16: every dead electrode becomes the average of the nearest working ones on both sides, the closer one counts more."""
    n = len(bad)
    good = np.flatnonzero(~bad)
    m = np.eye(n, dtype=np.float32)
    if len(good) == 0:
        return m
    for i in np.flatnonzero(bad):
        a = max((g for g in good if g < i), default=good[-1] - n)
        b = min((g for g in good if g > i), default=good[0] + n)
        w = (i - a) / (b - a)
        m[i] = 0
        m[i, a % n] += 1 - w
        m[i, b % n] += w
    return m


def fill(feat: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace the numbers of dead electrodes by those of the nearest working electrodes on both sides."""
    if not bad.any() or bad.all():
        return feat
    lags = [0] * LEVELS + list(LAGS)
    return np.stack([feat[..., i] @ fill_matrix(bad | np.roll(bad, k)).T for i, k in enumerate(lags)], -1)


def summary(feat: np.ndarray, starts: np.ndarray, length: int = WINDOW) -> np.ndarray:
    """Average and spread of all numbers in windows of 2 seconds -> windows x 16 x 48."""
    n = len(feat)
    flat = feat.reshape(n, -1).astype(np.float64)
    c1 = np.concatenate([np.zeros((1, flat.shape[1])), np.cumsum(flat, 0)])
    c2 = np.concatenate([np.zeros((1, flat.shape[1])), np.cumsum(flat * flat, 0)])
    s = np.asarray(starts, int)
    mean = (c1[s + length] - c1[s]) / length
    spread = np.sqrt(np.maximum((c2[s + length] - c2[s]) / length - mean**2, 0))
    shape = (len(s), feat.shape[1], feat.shape[2])
    return np.concatenate([mean.reshape(shape), spread.reshape(shape)], -1).astype(np.float32)
