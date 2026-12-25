"""Learns from other people which differences between two signals matter, and which must be ignored.

Training people did the same exercises several times, with the band taken off in between. Hand tracking tells when their hand made the
same movement twice, in the same wear or in two different ones. The differences between such matched moments are what a comparison must
ignore; all other differences are what it must keep. The best linear comparison follows in closed form (no training loop), as in speaker
verification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .archive import POSE_RATE, POSE_UNIT
from .signals import WINDOW

NEAR = 0.04  # largest squared difference of two poses (rad², average over the 20 joints and 3 kinds) that counts as the same movement
SEEN = 0.6  # share of the window in which the hand must have been tracked


def describe_pose(pose: np.ndarray, starts: np.ndarray, length: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Movement of the hand in windows of 2 s: average, spread and speed of the 20 joint angles, and the share of tracked frames."""
    p = pose.astype(np.float64) * POSE_UNIT
    seen = (np.abs(pose).sum(1) > 0).astype(np.float64)[:, None]
    move = np.abs(np.diff(p, axis=0, prepend=p[:1])) * seen * np.concatenate([seen[:1], seen[:-1]])

    def total(v: np.ndarray) -> np.ndarray:
        c = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
        return c[starts + length] - c[starts]

    n = np.maximum(total(seen), 1)
    mean = total(p * seen) / n
    spread = np.sqrt(np.maximum(total(p * p * seen) / n - mean**2, 0))
    speed = total(move) / n * POSE_RATE / 10  # radians per 0.1 s
    return np.concatenate([mean, 1.5 * spread, 1.5 * speed], 1).astype(np.float32), (total(seen)[:, 0] / length).astype(np.float32)


@dataclass
class Metric:
    """A window becomes ``dims`` numbers; the angle between two such vectors tells how different two movements are."""

    weights: np.ndarray  # numbers per window x dims

    def __call__(self, z: np.ndarray) -> np.ndarray:
        y = z.reshape(len(z), -1) @ self.weights
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)


class Scatter:
    """Collects the two kinds of differences, hand by hand, so that nothing large must stay in memory."""

    def __init__(self, size: int):
        self.same = np.zeros((size, size))  # matched moments
        self.all = np.zeros((size, size))  # all moments of one hand
        self.n_same = self.n_all = 0

    def __iadd__(self, other: Scatter) -> Scatter:
        self.same += other.same
        self.all += other.all
        self.n_same += other.n_same
        self.n_all += other.n_all
        return self

    def _matched(self, difference: np.ndarray) -> None:
        d = difference.astype(np.float64)
        self.same += d.T @ d
        self.n_same += 2 * len(d)  # a difference of two moments has twice the variance of one

    def add_hand(self, z: np.ndarray, pose: np.ndarray, seen: np.ndarray, wear: np.ndarray, stage: np.ndarray, when: np.ndarray, across: bool = True) -> Scatter:
        """All windows of one hand. ``across``: also match moments of different wears (otherwise, for comparison, only of the same wear)."""
        if len(z) == 0:
            return self
        z, pose = z.reshape(len(z), -1), pose.astype(np.float32)
        square = (pose**2).sum(1)
        wears = list(dict.fromkeys(wear))
        for i, a in enumerate(wears):
            for b in wears[: i + 1] if across else [a]:
                for s in np.intersect1d(stage[wear == a], stage[wear == b]):
                    u, v = (np.flatnonzero((wear == w) & (stage == s) & (seen > SEEN)) for w in (a, b))
                    if len(u) < 5 or len(v) < 5:
                        continue
                    d = (square[u][:, None] + square[v][None] - 2 * pose[u] @ pose[v].T) / 20
                    if a == b:  # never a moment with itself or its neighbours
                        d[np.abs(when[u][:, None] - when[v][None]) < 2 * WINDOW] = 9
                    k, m = d.argmin(1), d.argmin(0)
                    ok, ok2 = d[np.arange(len(u)), k] < NEAR, d[m, np.arange(len(v))] < NEAR
                    self._matched(np.concatenate([z[u[ok]] - z[v[k[ok]]], z[u[m[ok2]]] - z[v[ok2]]]))
        self._everything(z)
        return self

    def add_exercises(self, z: np.ndarray, exercise: np.ndarray) -> Scatter:
        """Without hand tracking: moments of the same part of the same exercise count as the same movement."""
        z = z.reshape(len(z), -1)
        for e in np.unique(exercise):
            d = (z[exercise == e] - z[exercise == e].mean(0)).astype(np.float64)
            self.same += d.T @ d
            self.n_same += len(d)
        self._everything(z)
        return self

    def _everything(self, z: np.ndarray) -> None:
        c = (z - z.mean(0)).astype(np.float64)
        self.all += c.T @ c
        self.n_all += len(c)

    def solve(self, dims: int = 120, shrink: float = 0.03) -> Metric:
        """The directions in which movements differ most, compared with how much the same movement differs."""
        same, every = self.same / max(self.n_same, 1), self.all / max(self.n_all, 1)
        n = len(same)
        noise = same + shrink * np.trace(same) / n * np.eye(n)
        gain, axes = eigh(every - same, noise, subset_by_index=[n - min(dims, n), n - 1])
        gain, axes = np.maximum(gain[::-1], 0), axes[:, ::-1]
        return Metric((axes * np.sqrt(gain / (1 + gain))).astype(np.float32))  # reliable directions count more
