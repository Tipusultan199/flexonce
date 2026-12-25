"""What the band learns by itself while it is worn, without any label: which electrodes work, how it sits, and what is usual.

Every time the band is put on it sits differently. But a wrist has a fingerprint: at some places around it the signal is usually strong,
at others weak. Sliding the fingerprint of this wear over the fingerprint of an earlier wear, all the way round and also mirrored (the
band worn the wrong way round), shows how it sits now. No gesture is needed, and no model has to be trained for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signals import ELECTRODES, KINDS, LAGS, LEVELS, SIDES, dead_electrodes, fill, fill_matrix

_B = LEVELS
_PARTS = (slice(0, _B), slice(_B, 2 * _B), slice(2 * _B, 3 * _B), slice(3 * _B, None))  # usual level, high level, spread, likeness
REACH = 8.0  # electrodes to each side: the full circle
STEP = 0.5
MARGIN = 0.05  # "worn the wrong way round" must fit this much better, because it is rare


@dataclass
class Wear:
    """One period with the band on the wrist."""

    dead: np.ndarray  # 16 yes/no values
    fingerprint: np.ndarray  # 16 x 36
    turn: float = 0.0  # electrodes; turns this wear to the reference wear of the same wrist
    mirrored: bool = False  # worn the wrong way round, compared with the reference wear

    def matrix(self, fill_dead: bool = True) -> np.ndarray:
        """24 x 16 x 16: fills dead electrodes from their neighbours and turns the ring back, for each of the 24 numbers."""
        return straightener(self.dead if fill_dead else np.zeros(ELECTRODES, bool), self.turn, self.mirrored)


def turn_ring(v: np.ndarray, by: float, axis: int = 0) -> np.ndarray:
    """Turn the ring by a number of electrodes, also by fractions (then two neighbours are mixed)."""
    k = int(np.floor(by))
    part = by - k
    a = np.roll(v, k, axis)
    return a if part < 1e-6 else ((1 - part) * a + part * np.roll(v, k + 1, axis)).astype(v.dtype)


def _mirror_order(lag: int) -> np.ndarray:
    """Which old electrode stands at each place of the mirrored ring. A similarity belongs to a pair (e, e - lag), so it moves along."""
    return (ELECTRODES - 1 - np.arange(ELECTRODES) + lag) % ELECTRODES


def mirror(v: np.ndarray, axis: int = -2) -> np.ndarray:
    """What the band would have measured if it had been worn the wrong way round.

    ... x 16 x 24 (time steps), x 48 (averages and spreads of windows) or x 36 (fingerprint: three times six levels, then comparisons).
    """
    v = np.moveaxis(v, axis, -2)
    level, compare, spread = [(0, 1)] * _B, list(zip(LAGS, SIDES)), [(k, 1) for k in LAGS]
    kinds = {KINDS: level + compare, 2 * KINDS: level + compare + level + spread, 3 * _B + len(LAGS): level * 3 + compare}[v.shape[-1]]
    return np.moveaxis(np.stack([sign * v[..., _mirror_order(k), i] for i, (k, sign) in enumerate(kinds)], -1), -2, axis)


def straightener(dead: np.ndarray, turn: float, mirrored: bool = False) -> np.ndarray:
    """The matrices behind ``Wear.matrix``. The comparison with a dead neighbour is as useless as a dead electrode itself."""
    out = []
    for lag, sign in [(0, 1)] * _B + list(zip(LAGS, SIDES)):
        m = fill_matrix(dead | np.roll(dead, lag))
        out.append(turn_ring(sign * m[_mirror_order(lag)] if mirrored else m, turn))
    return np.stack(out)


def straighten(v: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply the matrices to numbers per electrode: ... x 16 x 24 (time steps) or ... x 16 x 48 (averages and spreads of windows)."""
    m = matrix if v.shape[-1] == KINDS else np.concatenate([matrix, np.abs(matrix)])  # a spread has no sign
    return np.einsum("koe,...ek->...ok", m, v, optimize=True).astype(np.float32)


def fingerprint(feat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fingerprint of the wrist from ordinary movement (time steps x 16 x 24), and the dead electrodes."""
    bad = dead_electrodes(feat)
    f = fill(feat, bad)
    usual = np.median(f, 0)
    high = np.percentile(f[..., :_B], 90, axis=0)
    return np.concatenate([usual[:, :_B], high, f[..., :_B].std(0), usual[:, _B:]], 1).astype(np.float32), bad


def likeness(a: np.ndarray, b: np.ndarray, dead_a: np.ndarray, dead_b: np.ndarray) -> float:
    """Correlation of two fingerprints around the ring, only over electrodes that work in both (four parts count the same)."""
    ok = ~(dead_a | dead_b)
    if ok.sum() < 6:
        return -1.0
    u, v = a[ok] - a[ok].mean(0), b[ok] - b[ok].mean(0)
    uv, uu, vv = (u * v).sum(0), (u * u).sum(0), (v * v).sum(0)
    return float(np.mean([uv[p].sum() / np.sqrt(uu[p].sum() * vv[p].sum() + 1e-9) for p in _PARTS]))


def find_turn(new: Wear, reference: Wear, reach: float = REACH, step: float = STEP) -> tuple[float, float]:
    """By how many electrodes must the new wear be turned to fit the reference wear? Returns (turn, likeness)."""
    best = (0.0, -2.0)
    for by in sorted(np.arange(-reach, reach + 1e-6, step), key=abs):  # the smallest turn wins a tie
        s = likeness(turn_ring(new.fingerprint, by), reference.fingerprint, turn_ring(new.dead.astype(np.float32), by) > 0, reference.dead)
        if s > best[1] + 1e-9:
            best = (float(by), s)
    return best


def register(new: Wear, reference: Wear, reach: float = REACH) -> tuple[Wear, float]:
    """How does the band sit now, compared with the reference wear? Returns the wear with its position, and the likeness (1 = the same)."""
    turn, fit = find_turn(new, reference, reach)
    turn2, fit2 = find_turn(Wear(new.dead[::-1].copy(), mirror(new.fingerprint)), reference, reach)
    if fit2 > fit + MARGIN:
        return Wear(new.dead, new.fingerprint, turn2, True), fit2
    return Wear(new.dead, new.fingerprint, turn, False), fit
